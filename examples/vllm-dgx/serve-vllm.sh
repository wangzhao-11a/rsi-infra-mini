#!/bin/bash
# rsi 的服务命令：用当前目录（某个候选版本的工作区）里的 vLLM 源码，在容器里起服务。
# 工作区里只有 vllm 包的 .py 和 .json。启动时把和镜像里不一样的文件覆盖上去，
# 编译好的二进制仍用镜像里的；没改的文件不动，它们的字节码缓存还能用。
#   用法：serve-vllm.sh <端口>
set -eu
PORT=$1
NAME=rsi-svc-$PORT
SITE=/usr/local/lib/python3.14/dist-packages
IMAGE=${RSI_VLLM_IMAGE:-vllm/vllm-openai:qwen4}
MODELS=${RSI_MODELS:-/home/admin/models}
docker rm -f "$NAME" >/dev/null 2>&1 || true
exec docker run --rm --name "$NAME" --gpus all --ipc=host --network host \
  -v "$MODELS":/models:ro -v "$PWD/vllm":/src/vllm:ro -e VLLM_USE_RUST_FRONTEND=1 \
  --entrypoint bash "$IMAGE" -c "
python3 - <<'PY'
import filecmp, os, shutil
src, dst, n = '/src/vllm', '$SITE/vllm', []
for root, _, files in os.walk(src):
    for f in files:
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
  --gpu-memory-utilization 0.70 --disable-flashinfer-autotune --attention-config.indexer_kv_dtype fp8"
