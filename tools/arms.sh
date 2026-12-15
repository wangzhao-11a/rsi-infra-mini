#!/usr/bin/env bash
# 把“并行”和“分工”拆开：三组各跑 REPS 次，最后把所有最佳版放在一起测。会调用 claude，花额度。
#   单Agent：1 个 Agent，普通任务书
#   轮换：  1 个 Agent，每个候选换一个方向的任务书；调用次数上限 = 同一轮三Agent 实际用掉的次数
#   三Agent：3 个 Agent 并行，各管一个方向
# 轮换 和 单Agent 比，看分工的作用；三Agent 和 轮换 比，看并行的作用。
# 每一轮按 三Agent → 轮换 → 单Agent 的顺序跑。用法：REPS=3 bash tools/arms.sh
set -u
export PYTHONIOENCODING=utf-8  # 输出重定向到文件时 Python 默认用 GBK，和 echo 的 UTF-8 混在一个日志里
cd "$(dirname "$0")/.."
REPS=${REPS:-3}
CONFIG=${CONFIG:-task.toml}
A=(); C=(); B=(); LA=(); LC=(); LB=()
LAST=""

runone() {  # runone 目录后缀 标签 命令...；跑完并写了 summary.json 才算数，结果放在 LAST
  local kind=$1 label=$2 before after
  shift 2
  before=$(ls -d runs/*-"$kind" 2>/dev/null | tail -1)
  echo "=== $label $(date +%H:%M:%S)"
  "$@"
  after=$(ls -d runs/*-"$kind" 2>/dev/null | tail -1)
  if [ -n "$after" ] && [ "$after" != "$before" ] && [ -f "$after/summary.json" ]; then
    LAST=$after
  else
    LAST=""
    echo "!!! $label 没有跑完"
  fi
}

for i in $(seq 1 "$REPS"); do
  runone fleet "三Agent#$i" python -m rsi fleet --config "$CONFIG" --agent claude --agents 3 --max-candidates 9 --time-budget 3600
  K=13
  if [ -n "$LAST" ]; then
    B+=("$LAST"); LB+=("三Agent#$i")
    K=$(python -c "import json,sys; print(json.load(open(sys.argv[1], encoding='utf-8'))['fleet']['calls'])" "$LAST/summary.json")
  fi
  runone fleet "轮换#$i（调用上限 $K）" python -m rsi fleet --config "$CONFIG" --agent claude --agents 1 --rotate --max-calls "$K" --time-budget 3600
  [ -n "$LAST" ] && { C+=("$LAST"); LC+=("轮换#$i"); }
  runone run "单Agent#$i" python -m rsi run --config "$CONFIG" --agent claude --max-candidates 9 --time-budget 3600
  [ -n "$LAST" ] && { A+=("$LAST"); LA+=("单Agent#$i"); }
done

echo "=== 头对头 $(date +%H:%M:%S)"
python -m rsi h2h "${A[@]}" "${C[@]}" "${B[@]}" --labels "${LA[@]}" "${LC[@]}" "${LB[@]}" --rounds 6
echo "=== 结束 $(date +%H:%M:%S)"
