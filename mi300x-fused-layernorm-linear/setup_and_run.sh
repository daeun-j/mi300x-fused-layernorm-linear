#!/bin/bash
set -e

# ============================================================================
# RunPod MI300X — OPT-6.7B LayerNorm+Linear Fusion 전체 셋업 & 벤치마크
#
# 사용법 (RunPod 터미널에서):
#   cd /workspace/mi300x-fused-layernorm-linear
#   bash setup_and_run.sh
#
# RunPod 주의사항:
#   - /workspace 만 persistent (pod 재시작해도 유지)
#   - 나머지 (pip 패키지, JIT 캐시 등)는 pod 재시작 시 날아감
#   - HF 모델 캐시를 /workspace 아래로 설정해서 재다운로드 방지
#   - JIT 빌드 캐시도 /workspace 아래로 설정
# ============================================================================

WORKDIR="$(cd "$(dirname "$0")" && pwd)"
MODEL_NAME="facebook/opt-6.7b"

# === RunPod persistent paths (전부 /workspace 아래) ===
export HF_HOME="/workspace/.cache/huggingface"
export TORCH_EXTENSIONS_DIR="/workspace/.cache/torch_extensions"
MODEL_CACHE="$HF_HOME/hub"
FUSED_DIR="/workspace/models/opt-6.7b-fused"

mkdir -p "$HF_HOME" "$TORCH_EXTENSIONS_DIR" "$FUSED_DIR"

echo "============================================"
echo " RunPod MI300X — OPT-6.7B Fusion Setup"
echo "============================================"
echo "Working dir:  $WORKDIR"
echo "HF cache:     $HF_HOME"
echo "JIT cache:    $TORCH_EXTENSIONS_DIR"
echo ""

# ------------------------------------------------------------------
# Step 0: GPU & PyTorch 확인
# ------------------------------------------------------------------
echo "[Step 0] GPU & PyTorch 확인..."
python3 -c "
import torch
print(f'  PyTorch:  {torch.__version__}')
hip = getattr(torch.version, 'hip', None)
print(f'  ROCm/HIP: {hip}')
print(f'  CUDA available: {torch.cuda.is_available()}')
if not torch.cuda.is_available():
    print('  ERROR: No GPU detected!'); exit(1)
print(f'  GPU:    {torch.cuda.get_device_name(0)}')
props = torch.cuda.get_device_properties(0)
print(f'  Arch:   {props.gcnArchName}')
print(f'  VRAM:   {props.total_memory / 1e9:.1f} GB')
n = torch.cuda.device_count()
print(f'  GPUs:   {n}')
# quick sanity
a = torch.tensor([1.0, 2.0]).cuda()
print(f'  Tensor on: {a.device}  (OK)')
"
echo ""

# ------------------------------------------------------------------
# Step 1: Python 라이브러리 설치
# ------------------------------------------------------------------
echo "[Step 1] Python 라이브러리 설치..."
echo "  (RunPod은 pod 재시작 시 pip 패키지 날아감 — 매번 실행 필요)"

pip install --quiet --upgrade pip 2>/dev/null

# --target으로 /workspace에 설치하면 persist 되지만 path 관리가 복잡해짐
# 대신 빠르게 재설치하는 방식 채택 (캐시된 wheel 사용하면 1-2분)
pip install --quiet \
    "transformers>=4.40.0" \
    "accelerate>=0.30.0" \
    "safetensors>=0.4.0" \
    sentencepiece \
    protobuf \
    ninja

echo ""
python3 -c "
import transformers, accelerate, safetensors
print(f'  transformers: {transformers.__version__}')
print(f'  accelerate:   {accelerate.__version__}')
print(f'  safetensors:  {safetensors.__version__}')
"
echo "  설치 완료."
echo ""

# ------------------------------------------------------------------
# Step 2: OPT-6.7B 모델 다운로드 (HuggingFace → /workspace/.cache)
# ------------------------------------------------------------------
echo "[Step 2] OPT-6.7B 모델 다운로드..."
echo "  모델: $MODEL_NAME"
echo "  HF_HOME: $HF_HOME (persistent)"

python3 << 'PYEOF'
import os, torch
from transformers import AutoTokenizer, OPTForCausalLM

model_name = os.environ.get("MODEL_NAME", "facebook/opt-6.7b")

print("  토크나이저 다운로드...")
tok = AutoTokenizer.from_pretrained(model_name)
print(f"  토크나이저 OK (vocab={tok.vocab_size})")

print("  모델 다운로드 (FP16, ~13GB)... 처음이면 5-10분 소요")
model = OPTForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16)
n_params = sum(p.numel() for p in model.parameters())
print(f"  모델 OK: {n_params/1e9:.2f}B params")
print(f"  hidden_size={model.config.hidden_size}, layers={model.config.num_hidden_layers}")
del model
torch.cuda.empty_cache()
PYEOF

export MODEL_NAME
echo ""

# ------------------------------------------------------------------
# Step 3: Fused + Non-fused 체크포인트 생성
# ------------------------------------------------------------------
echo "[Step 3] Fused 체크포인트 생성 (weight absorption)..."

if [ -f "$FUSED_DIR/config.json" ]; then
    echo "  이미 존재함 — 스킵"
    echo "  Fused: $FUSED_DIR"
    echo "  (재생성: rm -rf $FUSED_DIR 후 재실행)"
else
    # 이전 실패한 파일 정리
    rm -rf "$FUSED_DIR"
    mkdir -p "$FUSED_DIR"
    # non-fused는 별도 저장하지 않음 (HF 캐시의 원본 사용 → 디스크 ~13GB 절약)
    python3 "$WORKDIR/scripts/fuse_opt_mi300x.py" \
        --model "$MODEL_NAME" \
        --out-dir "$FUSED_DIR"
fi
echo ""

# ------------------------------------------------------------------
# Step 4: HIP 커널 JIT 빌드 + Smoke Test
# ------------------------------------------------------------------
echo "[Step 4] HIP 커널 빌드 & Smoke Test..."
echo "  TORCH_EXTENSIONS_DIR=$TORCH_EXTENSIONS_DIR (persistent)"
echo "  첫 빌드: ~1-2분, 이후 캐시 히트 (pod 재시작해도 유지)"
cd "$WORKDIR"
python3 scripts/smoke_test_mi300x.py
echo ""

# ------------------------------------------------------------------
# Step 5: 벤치마크 실행
# ------------------------------------------------------------------
echo "[Step 5] 벤치마크 실행 (4종)..."

for PATH_TYPE in attn ffn; do
    for VARIANT in V1 V3; do
        OUTFILE="benchmark_opt_${PATH_TYPE}_${VARIANT}_mi300x.csv"
        echo ""
        echo "--- ${PATH_TYPE} / ${VARIANT} → ${OUTFILE} ---"
        python3 benchmark_opt_mi300x.py \
            --model "$MODEL_NAME" \
            --variant "$VARIANT" \
            --path "$PATH_TYPE" \
            --out "$OUTFILE"
    done
done
echo ""

# ------------------------------------------------------------------
# Step 6: Full model E2E parity check
# ------------------------------------------------------------------
echo "[Step 6] Full model E2E parity check..."
python3 << PYEOF
import torch
from transformers import AutoTokenizer, OPTForCausalLM

model_name = "$MODEL_NAME"
f_dir  = "$FUSED_DIR"

print("  Loading non-fused model (from HF cache)...")
tok = AutoTokenizer.from_pretrained(model_name)
model_nf = OPTForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16).cuda().eval()

print("  Loading fused model...")
model_f = OPTForCausalLM.from_pretrained(f_dir, torch_dtype=torch.float16).cuda().eval()

prompts = [
    "The capital of France is",
    "In a large language model, the attention mechanism",
    "def fibonacci(n):",
]

all_pass = True
for prompt in prompts:
    inputs = tok(prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        logits_nf = model_nf(**inputs).logits.float()
        logits_f  = model_f(**inputs).logits.float()
    md = (logits_nf - logits_f).abs().max().item()
    cos = torch.nn.functional.cosine_similarity(
        logits_nf.flatten(), logits_f.flatten(), dim=0).item()
    ok = cos > 0.999
    all_pass = all_pass and ok
    print(f'  [{"PASS" if ok else "FAIL"}] "{prompt[:40]}..." max|diff|={md:.4f} cos={cos:.8f}')

if all_pass:
    print("  All parity checks passed!")
else:
    print("  WARNING: Some parity checks failed!")
PYEOF

# ------------------------------------------------------------------
# 완료
# ------------------------------------------------------------------
echo ""
echo "============================================"
echo " 완료!"
echo "============================================"
echo ""
echo "결과 CSV:"
ls -lh "$WORKDIR"/benchmark_opt_*_mi300x.csv 2>/dev/null || echo "  (없음)"
echo ""
echo "모델 체크포인트 (persistent in /workspace):"
echo "  Fused:     $FUSED_DIR"
echo "  Non-fused: HF cache ($HF_HOME) — 원본 모델 그대로 사용"
echo ""
echo "Pod 재시작 후 다시 돌리려면:"
echo "  cd /workspace/mi300x-fused-layernorm-linear"
echo "  bash setup_and_run.sh"
echo "  (모델/체크포인트/JIT캐시는 /workspace에 있어서 재다운로드 안함)"
