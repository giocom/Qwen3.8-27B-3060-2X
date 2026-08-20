# Qwen3.8-27B — RTX 3060 12GB x2 서빙 설정

Qwen3.8-27B(27B 파라미터) 모델을 **RTX 3060 12GB 2장**에서 [vLLM](https://github.com/vllm-project/vllm)으로 서빙하는 설정입니다.
OpenAI 호환 API(`/v1/chat/completions`)를 제공합니다.

이 저장소는 [syv-ai/qwen38-27b-rtx3090](https://github.com/syv-ai/qwen38-27b-rtx3090)(RTX 3090 24GB 1장용)을
2x RTX 3060 12GB에서 돌아가도록 수정한 버전입니다. 핵심 변경:

- 기본 설정이 `TP=2`(`--tensor-parallel-size 2`) — 모델 가중치(~19.5GB)를 GPU당 ~9.75GB로 분할
- 컨텍스트 기본값 32k, 배치 동시성 16으로 축소 (12GB 카드당 여유 메모리 ~1.5GB)
- DFlash2 KV 풀/그래프 예산을 TP에 맞게 자동 축소
- `TP=1` + `NVIDIA_GPU_COUNT=1`로 설정하면 원래 3090 단일 카드 설정 그대로 동작

> RTX 3060은 RTX 3090과 같은 **sm86(Ampere)** 아키텍처이므로, 모든 CUDA 커널과 vLLM 패치를
> 재컴파일 없이 그대로 사용할 수 있습니다. 성능은 3090 대비 약 2~4배 낮습니다(아래 [성능](#성능-기대치) 참고).

---

## 준비물

| 항목 | 요구사항 |
|---|---|
| GPU | **RTX 3060 12GB x2** (또는 24GB 카드 1장: `TP=1`) |
| 드라이버 | 최신 NVIDIA 드라이버 (CUDA 12.x 지원) |
| Python | 3.12 |
| 디스크 | 약 40GB (모델 ~19.5GB + vLLM + 캐시) |
| RAM | 32GB 이상 권장 |
| (선택) | Docker + NVIDIA Container Toolkit |

---

## 빠른 시작 (Docker — 가장 쉬운 방법)

Docker 이미지가 빌드되고, 모델 다운로드·재양자화·서버 시작까지 전부 자동으로 처리합니다.

```bash
# 1. 클론
git clone https://github.com/giocom/Qwen3.8-27B-3060-2X.git
cd Qwen3.8-27B-3060-2X

# 2. API 키 생성 (.env 파일)
echo "VLLM_API_KEY=$(openssl rand -hex 24)" > .env

# 3. 서버 시작 (1~2명이 대화용 → single-user 모드)
docker compose --profile single up -d

#   (많은 동시 요청 처리용 → batch 모드)
# docker compose --profile batch up -d
```

- 첫 시작은 **모델 다운로드(~19.5GB) + 재양자화 + vLLM 패치 + 서버 시작**까지 수십 분 걸립니다.
- 준비 상태 확인: `docker compose ps`
- 로그 보기: `docker compose logs -f single`
- **테스트** (아래 [서버 테스트](#서버-테스트) 섹션의 curl 사용)
- 서버 중지: `docker compose down`

---

## 수동 설치 (venv — Docker 없이)

Docker를 못 쓰거나 커스터마이즈가 필요하면 이 방식으로 진행합니다.

### 1단계. 클론 및 가상환경

```bash
git clone https://github.com/giocom/Qwen3.8-27B-3060-2X.git ~/qwen-serving
cd ~/qwen-serving

python3 -m venv venv
venv/bin/pip install vllm huggingface_hub hf_transfer ninja
```

### 2단계. 모델 다운로드 (~19.5GB)

```bash
HF_HUB_ENABLE_HF_TRANSFER=1 venv/bin/hf download \
  dbirks/Qwen3.8-27B-W4A16-AutoRound \
  --local-dir models/Qwen3.8-27B-W4A16-AutoRound
```

### 3단계. 재양자화 (CPU만 사용, 몇 분 소요)

```bash
venv/bin/python quant_lm_head.py models/Qwen3.8-27B-W4A16-AutoRound
venv/bin/python quant_embed.py   models/Qwen3.8-27B-W4A16-AutoRound
venv/bin/python quant_mtp.py     models/Qwen3.8-27B-W4A16-AutoRound

# single-user 모드용 4만 토큰 드래프트 헤드 (제공된 id 목록 사용)
venv/bin/python build_draft_vocab.py models/Qwen3.8-27B-W4A16-AutoRound --ids draft_vocab_ids.json

# single-user "fast" 변형 (~1GB): int4-GPTQ lm_head + 드래프터 (권장)
venv/bin/python fetch_fast_variant.py

# (선택) DFlash2 블록 드래프터 1.2GB — SPEC=dflash2 사용 시에만 필요
venv/bin/python fetch_dflash2.py
```

### 4단계. vLLM 패치 적용

```bash
for p in patches/*.patch; do
  patch -p1 -d venv/lib/python3.12/site-packages/vllm < $p
done
```

### 5단계. API 키 생성

```bash
openssl rand -hex 24 > api_key.txt
```

### 6단계. 설치 검증

```bash
bash verify.sh --no-server
```

모든 항목이 `PASS`면 준비 완료입니다. `FAIL`이 나오면 해당 항목을 다시 확인하세요.

---

## 서버 시작하기

두 가지 모드가 있습니다. **어떤 모드든 기본값은 이미 2x RTX 3060에 맞춰져 있습니다.**

### single-user 모드 (1~2명이 채팅 — 저지연)

```bash
bash single-user/start_qwen.sh
```

- MTP 추측 디코딩(스펙큘레이션)으로 응답 속도 최적화
- 기본: `CTX=fast`(32k 컨텍스트), 8개 요청 슬롯

### batch 모드 (다수 동시 요청 — 처리량)

```bash
bash batch/start_qwen.sh
```

- 최대 16개 동시 요청 (TP=2 기본값), int8 활성화로 처리량 극대화

> **첫 시작은 몇 분 걸립니다.** torch.compile, CUDA 그래프 캡처, FlashInfer JIT 컴파일이
> 처음에 한 번씩 실행되기 때문입니다. 이후 재시작은 빠릅니다.

### 나만 사용한다면 (더 빠른 설정, 선택)

```bash
SPEC=dflash2 DFLASH_TOKENS=15 PREFIX_CACHE=1 bash single-user/start_qwen.sh
```

문서 재현/인용 작업에서 크게 빨라집니다. 단, 12GB 카드에서는 메모리가 빠듯하므로
시작 시 OOM이 나면 `KV_MEM=`(빈 값)으로 풀 자동 계산을 쓰거나 `SPEC=mtp`로 되돌리세요.

---

## 서버 테스트

서버가 뜨면(포트 18020) 아래 명령으로 확인합니다:

```bash
curl http://localhost:18020/v1/chat/completions \
  -H "Authorization: Bearer $(cat api_key.txt)" \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen3.8-27b",
       "messages": [{"role": "user", "content": "안녕! 한 문장으로 자기소개 해줘"}],
       "chat_template_kwargs": {"enable_thinking": false}}'
```

- OpenAI SDK로도 사용 가능: `base_url="http://localhost:18020/v1"`, `api_key=api_key.txt 내용`
- 권장 샘플링: `temperature 0.7, top_p 0.8` (thinking 비활성 시) / `1.0, 0.95` (thinking 활성 시)
- 상태 확인: `curl http://localhost:18020/health`

---

## 주요 설정값 (환경 변수)

`TP=1 ...`처럼 명령 앞에 붙이거나, Docker에서는 `.env` 파일에 넣습니다.

| 변수 | 기본값 (2x3060) | 설명 |
|---|---|---|
| `TP` | `2` | 텐서 병렬 크기. `1` = 24GB 카드 1장 (3090 원본 설정) |
| `PORT` | `18020` | API 포트 |
| `MAX_LEN` | `32768` | 최대 컨텍스트 길이 (TP=1이면 150000) |
| `MAX_SEQS` | batch `16` / single `8` | 동시 요청 슬롯 수 |
| `GPU_UTIL` | batch `0.95` / single `0.93` | GPU 메모리 사용률 (올리면 OOM 위험) |
| `KV` | `fp8` | KV 캐시 타입: `fp8`(기본) / `kvarn`(262k) / `int4pth` |
| `CTX` | `fast` | single-user 전용: `fast`(32k) / `long`(150k, TP=1) / `huge` |
| `SPEC` | `mtp` | 추측 디코딩: `mtp`(기본) / `dflash2` |
| `DRAFT_TOKENS` | `4` | 드래프트 토큰 수 |
| `PREFIX_CACHE` | `0` | `1` = 공유 프롬프트 KV 캐시 재사용 |
| `INT8_ACT` | `int8` | batch 전용 int8 활성화 (빈 값 = 순수 W4A16) |
| `NVIDIA_GPU_COUNT` | `2` | Docker에서 컨테이너에 노출할 GPU 수 |

---

## 성능 기대치

2x RTX 3060 12GB는 총 VRAM이 24GB로 3090과 같지만, **대역폭(360 vs 936 GB/s)과 SM 수(28 vs 82)** 가
절반 이하라 3090 수치 대비 **약 2~4배 느립니다.**

| | RTX 3090 (원본) | 2x RTX 3060 12GB (예상) |
|---|---|---|
| single-user MTP | ~114 tok/s | ~40-60 tok/s |
| batch 동시 처리 | ~1,000 tok/s | ~250-400 tok/s |
| 컨텍스트 | 150k | 32k (기본) |

실제 수치는 `bash bench/run_benchmarks.sh single`(또는 `batch`)로 측정할 수 있습니다.

---

## 문제 해결

- **시작 시 OOM (CUDA out of memory)**
  - `GPU_UTIL`을 낮추세요 (예: batch `0.93`, single `0.90`)
  - `MAX_LEN`을 줄이세요 (예: `16384`)
  - 이전 프로세스가 GPU 메모리를 아직 반납하지 않았을 수 있습니다: `nvidia-smi`로 확인 후 재시도
- **`verify.sh`가 FAIL**
  - 패치가 안 됐다면 4단계 재실행. 모델이 재양자화 안 됐다면 3단계 재실행
- **포트 충돌** — `PORT=18021 bash batch/start_qwen.sh`처럼 다른 포트 지정
- **WSL2에서 "device not ready" 에러** — `.env`에 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False` 추가
- **첫 응답이 매우 느림** — 정상입니다. torch.compile/CUDA 그래프 워밍업이 끝나면 빨라집니다
- **GPU 1장만 인식됨** — `nvidia-smi`로 2장 모두 보이는지 확인, Docker는 `NVIDIA_GPU_COUNT=2` 확인

---

## 추가 문서

| 문서 | 내용 |
|---|---|
| [batch/](batch/) | 처리량 모드 상세, 전체 환경변수, systemd 유닛 |
| [single-user/](single-user/) | 저지연 모드 상세, 환경변수 표 |
| [docs/gotchas.md](docs/gotchas.md) | 삽질했던 18가지 함정 (vLLM 버그처럼 보이는 문제 전에 읽기) |
| [docs/optimizations.md](docs/optimizations.md) | 각 최적화의 이유와 측정치 |
| [docs/quality.md](docs/quality.md) | 양자화 품질 (IFBench, perplexity, GSM8K) |
| [docs/docker.md](docs/docker.md) | Docker 이미지 상세 |

## 라이선스

Apache-2.0 (모델과 동일)