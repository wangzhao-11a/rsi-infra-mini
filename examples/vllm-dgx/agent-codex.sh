#!/bin/bash
# rsi 的 Agent 命令：在容器里用 Codex 调 DGX 上的 DeepSeek，改当前目录（候选版本的工作区）。
# 容器里只挂进工作区：看不到宿主机的其他文件，也没有 docker 权限。
# rsi 给的环境变量：RSI_BRIEF 任务书，RSI_CARD 假设卡写到哪里。Codex 的完整输出存在 $RSI_CARD.log。
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
H=$(mktemp -d /tmp/rsi-codex.XXXXXX)
NAME=rsi-agent-$$
cp "$HERE/codex-config.toml" "$H/config.toml"
trap 'docker rm -f $NAME >/dev/null 2>&1; rm -rf "$H"' EXIT
# 限制 Agent 容器的 CPU，多 Agent 时它和测量同时跑
timeout "${RSI_AGENT_TIMEOUT:-1500}" docker run --rm -i --name $NAME --user "$(id -u):$(id -g)" --network host \
  ${RSI_AGENT_DOCKER_ARGS:---cpus=4} \
  -e CODEX_HOME=/codex -v "$H":/codex -v "$PWD":/work -w /work rsi-agent:codex \
  codex exec --skip-git-repo-check --dangerously-bypass-approvals-and-sandbox \
  --output-last-message /codex/last.txt - < "$RSI_BRIEF" > "$RSI_CARD.log" 2>&1
rc=$?
python3 "$HERE/card.py" "$H/last.txt" "$RSI_CARD"
exit $rc
