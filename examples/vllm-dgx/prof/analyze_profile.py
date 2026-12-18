"""汇总 torch profiler trace 里的 GPU kernel 时间。在 DGX 上跑（内存要够加载大 JSON）。

用法：python3 analyze_profile.py --dir /home/admin/rsi-dgx/profile/out --out /home/admin/rsi-dgx/profile/summary.json
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sys


def short(name: str, n: int = 120) -> str:
    return name if len(name) <= n else name[: n - 3] + "..."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/home/admin/rsi-dgx/profile/out")
    ap.add_argument("--out", default="/home/admin/rsi-dgx/profile/summary.json")
    ap.add_argument("--top", type=int, default=45)
    a = ap.parse_args()
    summary = {}
    for p in sorted(glob.glob(os.path.join(a.dir, "W*.pt.trace.json"))):
        wl = os.path.basename(p).split("_", 1)[0]
        d = json.load(open(p))
        ev = d.get("traceEvents", [])
        ker = [e for e in ev if e.get("cat") == "kernel" and e.get("ph") == "X" and "dur" in e]
        by = collections.defaultdict(lambda: [0, 0.0, 0.0])
        graph = collections.defaultdict(float)
        for e in ker:
            k = by[e["name"]]
            k[0] += 1
            k[1] += e["dur"]
            k[2] = max(k[2], e["dur"])
            gid = (e.get("args") or {}).get("graph id", 0)
            graph[bool(gid)] += e["dur"]
        tot = sum(v[1] for v in by.values()) or 1.0
        rows = [{"name": n, "calls": v[0], "us": v[1], "pct": 100 * v[1] / tot, "max_us": v[2]}
                for n, v in by.items()]
        rows.sort(key=lambda r: -r["us"])
        # 同时看到 CPU 侧各 event 总时间（用于看同步/发射开销）
        cpu = collections.defaultdict(lambda: [0, 0.0])
        for e in ev:
            c = e.get("cat")
            if c in ("cpu_op", "cuda_runtime", "cuda_driver", "user_annotation"):
                k = cpu[c]
                k[0] += 1
                k[1] += e.get("dur", 0) or 0
            elif c == "gpu_memcpy":
                k = cpu[c]
                k[0] += 1
                k[1] += e.get("dur", 0) or 0
        summary[wl] = {
            "file": p,
            "events": len(ev),
            "kernel_calls": len(ker),
            "kernel_total_ms": tot / 1000.0,
            "graph_ms": {("graph" if k else "eager"): v / 1000.0 for k, v in graph.items()},
            "cpu": {k: {"n": v[0], "ms": v[1] / 1000.0} for k, v in cpu.items()},
            "top": rows[:200],
        }
        print(f"=== {wl}  file={os.path.basename(p)}  kernels={len(ker)}  total={tot/1000:.1f} ms  "
              f"graph={summary[wl]['graph_ms']}")
        print(f"{'pct':>6} {'calls':>8} {'total_ms':>9} {'avg_us':>8}  name")
        for r in rows[:a.top]:
            print(f"{r['pct']:6.2f} {r['calls']:8d} {r['us']/1000:9.2f} {r['us']/r['calls']:8.1f}  {short(r['name'])}")
        print()
        del d, ev, ker, by
    json.dump(summary, open(a.out, "w"), ensure_ascii=False, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()