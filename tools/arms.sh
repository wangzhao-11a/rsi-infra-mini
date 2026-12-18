#!/usr/bin/env bash
# 把“并行”“分工”“停的规则”“方向提示”拆开：几组各跑 REPS 次，最后把所有最佳版放在一起测。会调用 claude，花额度。
#   三Agent：     3 个 Agent 并行，各管一个方向
#   轮换：        1 个 Agent，每个候选换一个方向的任务书；调用次数上限 = 同一轮三Agent 实际用掉的次数（没有就用 K）
#   单Agent：     1 个 Agent，普通任务书；一次没有留下改动就结束
#   单Agent用满： 1 个 Agent，普通任务书；没有留下改动也接着调用，用满 K 次才停，不限候选个数
#   轮换无提示：  和 轮换 一样，但方向说明只写代码位置（task.nohint.toml）
# 轮换 和 单Agent 比，看分工；三Agent 和 轮换 比，看并行；单Agent用满 和 单Agent 比，看停的规则；
# 轮换无提示 和 轮换 比，看方向说明里的提示。
# 用法：REPS=3 bash tools/arms.sh                                         # 默认 三Agent、轮换、单Agent
#       ARMS="单Agent用满 轮换无提示" K=12 PREV="单Agent#1=runs/… 轮换#1=runs/…" bash tools/arms.sh
# PREV 里的运行不重跑，只放进最后的头对头一起测。ARMS 里的组名可以带编号（如 轮换无提示#2），
# 这时只跑那一次、用那个编号，用来补跑中断的几次：ARMS="轮换无提示#2 单Agent用满#3" REPS=1 PREV=… bash tools/arms.sh
set -u
export PYTHONIOENCODING=utf-8  # 输出重定向到文件时 Python 默认用 GBK，和 echo 的 UTF-8 混在一个日志里
cd "$(dirname "$0")/.."
REPS=${REPS:-3}
CONFIG=${CONFIG:-task.toml}
NOHINT=${NOHINT:-task.nohint.toml}
ARMS=${ARMS:-"三Agent 轮换 单Agent"}
K0=${K:-12}
DIRS=(); LABELS=()
for p in ${PREV:-}; do LABELS+=("${p%%=*}"); DIRS+=("${p#*=}"); done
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
  K=$K0
  for tok in $ARMS; do
    arm=${tok%%#*}
    n=$i
    [ "$tok" != "$arm" ] && n=${tok#*#}
    case $arm in
      三Agent)
        runone fleet "三Agent#$n" python -m rsi fleet --config "$CONFIG" --agent claude --agents 3 --max-candidates 9 --time-budget 3600
        [ -n "$LAST" ] && K=$(python -c "import json,sys; print(json.load(open(sys.argv[1], encoding='utf-8'))['fleet']['calls'])" "$LAST/summary.json") ;;
      轮换)
        runone fleet "轮换#$n（调用上限 $K）" python -m rsi fleet --config "$CONFIG" --agent claude --agents 1 --rotate --max-calls "$K" --time-budget 3600 ;;
      轮换无提示)
        runone fleet "轮换无提示#$n（调用上限 $K）" python -m rsi fleet --config "$NOHINT" --agent claude --agents 1 --rotate --max-calls "$K" --time-budget 3600 ;;
      单Agent)
        runone run "单Agent#$n" python -m rsi run --config "$CONFIG" --agent claude --max-candidates 9 --time-budget 3600 ;;
      单Agent用满)
        runone run "单Agent用满#$n（调用 $K 次）" python -m rsi run --config "$CONFIG" --agent claude --keep-going --max-calls "$K" --max-candidates 0 --patience 0 --time-budget 3600 ;;
      *) echo "!!! 不认识的组 $arm"; exit 2 ;;
    esac
    [ -n "$LAST" ] && { DIRS+=("$LAST"); LABELS+=("$arm#$n"); }
  done
done

echo "=== 头对头 $(date +%H:%M:%S)"
python -m rsi h2h "${DIRS[@]}" --labels "${LABELS[@]}" --rounds 6
echo "=== 结束 $(date +%H:%M:%S)"
