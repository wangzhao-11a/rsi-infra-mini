#!/bin/bash
# 从 vLLM 镜像里取出 vllm 包的 .py 和 .json，作为 rsi 的引擎模板（task.toml 里 engine_template = "tpl"）。
# 编译好的二进制和 third_party 里的 C++ 源码不取，服务启动时用镜像里的。
set -eu
cd "$(dirname "$0")"
IMAGE=${RSI_VLLM_IMAGE:-vllm/vllm-openai:qwen4}
rm -rf tpl.tmp tpl && mkdir tpl.tmp
docker run --rm --entrypoint bash "$IMAGE" -c "cd /usr/local/lib/python3.14/dist-packages && find vllm -path vllm/third_party -prune -o -type f \( -name '*.py' -o -name '*.json' \) -print0 | tar cf - --null -T -" | tar xf - -C tpl.tmp
mv tpl.tmp tpl
echo "引擎模板：$(find tpl -type f | wc -l) 个文件，$(du -sh tpl | cut -f1)"
