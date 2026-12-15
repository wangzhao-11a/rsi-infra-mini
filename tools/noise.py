"""看一次运行里 A/A 各组的均值分布，定位噪声来源。用法：python tools/noise.py runs/<目录> [负载]"""
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

run = Path(sys.argv[1])
only = sys.argv[2] if len(sys.argv) > 2 else None
groups = defaultdict(list)
for line in (run / "raw.jsonl").read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    if r["tag"].startswith("aa-") and (only is None or r["workload"] == only):
        groups[(r["workload"], r["tag"])].append(r)

by_wl = defaultdict(list)
for (wl, tag), recs in groups.items():
    by_wl[wl].append((tag, recs))

for wl, items in by_wl.items():
    means = [mean(r["e2e"] for r in recs) * 1000 for _, recs in items]
    within = [pstdev(r["e2e"] for r in recs) / mean(r["e2e"] for r in recs) for _, recs in items]
    print(f"{wl}: {len(items)} 组，组均值 e2e {min(means):.1f}–{max(means):.1f} ms，"
          f"组间变异系数 {pstdev(means) / mean(means) * 100:.1f}%，组内变异系数中位 {sorted(within)[len(within) // 2] * 100:.1f}%")
    print("  各组均值(ms)：" + " ".join(f"{m:.0f}" for m in means))
    ttft = [mean(r["ttft"] for r in recs) * 1000 for _, recs in items]
    tpot = [mean(r["tpot"] for r in recs) * 1000 for _, recs in items]
    print(f"  TTFT 均值 {mean(ttft):.2f} ms，TPOT 均值 {mean(tpot):.3f} ms")
