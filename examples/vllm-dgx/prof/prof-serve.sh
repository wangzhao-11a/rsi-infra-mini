#!/bin/bash
# 起一个带 torch profiler 的 vLLM 服务，用来给 Agent 任务书准备热点数据。
# 用法：prof-serve.sh [端口]
set -eu
PORT=${1:-8100}
NAME=rsi-prof-$PORT
SITE=/usr/local/lib/python3.14/dist-packages
IMAGE=${RSI_VLLM_IMAGE:-vllm/vllm-openai:qwen4}
MODELS=${RSI_MODELS:-/home/admin/models}
ROOT=${RSI_DGX_ROOT:-/home/admin/rsi-dgx/rsi-infra-mini/examples/vllm-dgx}
SRC=${RSI_SRC:-$ROOT/workspace/engine/vllm}
OUT=${RSI_PROF_OUT:-/home/admin/rsi-dgx/profile/out}
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --rm --name "$NAME" --gpus all --ipc=host --network host \
  -v "$MODELS":/models:ro -v "$SRC":/src/vllm:ro -v "$OUT":/prof:rw \
  -e VLLM_USE_RUST_FRONTEND=1 \
  --entrypoint bash "$IMAGE" -c "
python3 - <<'PY'
import filecmp, os, shutil
src, dst, n = '/src/vllm', '$SITE/vllm', []
for root, _, files in os.walk(src):
    for f in files:
        if f.endswith('.pyc'):
            continue
        s = os.path.join(root, f)
        d = os.path.join(dst, os.path.relpath(s, src))
        if not os.path.exists(d) or not filecmp.cmp(s, d, shallow=False):
            os.makedirs(os.path.dirname(d), exist_ok=True)
            shutil.copyfile(s, d)
            n.append(os.path.relpath(s, src))
print(f'rsi: 覆盖了 {len(n)} 个文件', n[:20], flush=True)
PY
exec vllm serve /models/Qwen4-35B-A3B-FP8 --served-model-name qwen4 --host 127.0.0.1 --port $PORT \
  --trust-remote-code --enable-prefix-caching --tensor-parallel-size 1 --max-model-len 32768 \
  --gpu-memory-utilization 0.70 --disable-flashinfer-autotune --attention-config.indexer_kv_dtype fp8 \
  --profiler-config.profiler=torch --profiler-config.torch_profiler_dir=/prof \
  --profiler-config.torch_profiler_with_stack=false --profiler-config.torch_profiler_use_gzip=false"