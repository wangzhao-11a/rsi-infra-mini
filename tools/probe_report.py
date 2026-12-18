"""分析 vllm_probe.py 的输出：启动耗时、同一次启动内和不同启动之间的噪声、输出一致性。

用法：python tools/probe_report.py probe1.jsonl
"""
from __future__ import annotations

import json
import math
import statistics as st
import sys
from collections import defaultdict


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def pct(x):
    return f"{x * 100:.2f}%"


def noise(evs):
    """每个负载、每个指标：组均值取对数，拆成同一次启动内的波动和启动之间的偏移。"""
    by = defaultdict(lambda: defaultdict(list))         # (wl, metric) -> start -> [log 组均值]
    for e in evs:
        if e["ev"] != "group":
            continue
        for m in ("e2e", "ttft", "tpot"):
            vals = [r[m] for r in e["reqs"] if r[m] is not None]
            by[(e["wl"], m)][e["start"]].append(math.log(st.mean(vals)))
    print("\n## 噪声（组均值的对数标准差，约等于百分比）\n")
    print("| 负载 | 指标 | 启动内每组 | 启动之间偏移 | 各次启动的均值（相对第一次） | 第一组相对其余 |")
    print("|---|---|---|---|---|---|")
    for (wl, m), starts in sorted(by.items()):
        within = [x - st.mean(v) for v in starts.values() for x in v]
        k = sum(len(v) - 1 for v in starts.values())
        sd_w = math.sqrt(sum(d * d for d in within) / k) if k else float("nan")
        means = [st.mean(v) for _, v in sorted(starts.items())]
        g = st.mean(len(v) for v in starts.values())
        var_b = (st.variance(means) - sd_w ** 2 / g) if len(means) > 1 else float("nan")
        sd_b = math.sqrt(max(var_b, 0.0)) if not math.isnan(var_b) else float("nan")
        rel = "、".join(f"{math.exp(x - means[0]) - 1:+.2%}" for x in means)
        firsts = [v[0] - st.mean(v[1:]) for v in starts.values() if len(v) > 1]
        first = f"{math.exp(st.mean(firsts)) - 1:+.2%}" if firsts else "—"
        print(f"| {wl} | {m} | {pct(sd_w)} | {pct(sd_b)} | {rel} | {first} |")


def tid(t):
    return int(t.split(":", 1)[1]) if isinstance(t, str) and t.startswith("token_id:") else t


def compare(a, b):
    """两次回放同一个提示词：第一个不同的词元位置、之前的最大 logprob 差、分叉处原版前两名的差距。"""
    ta, tb = [tid(x) for x in a["tokens"]], [tid(x) for x in b["tokens"]]
    n = min(len(ta), len(tb))
    div = next((i for i in range(n) if ta[i] != tb[i]), None)
    upto = div if div is not None else n
    drift = max((abs(a["lps"][i] - b["lps"][i]) for i in range(upto)), default=0.0)
    gap = None
    if div is not None and a["tops"] and a["tops"][div]:
        top = sorted(a["tops"][div].values(), reverse=True)
        gap = top[0] - top[1] if len(top) > 1 else None
    return div, drift, gap


def replays(evs):
    rp = {(e["start"], e["tag"]): e["outs"] for e in evs if e["ev"] == "replay"}
    pairs = []
    starts = sorted({s for s, _ in rp})
    for s in starts:
        if (s, "b") in rp:
            pairs.append((f"启动{s}：先后两次逐个发", rp[(s, "a")], rp[(s, "b")]))
        if (s, "c") in rp:
            pairs.append((f"启动{s}：逐个发 对 同时发", rp[(s, "a")], rp[(s, "c")]))
    for s in starts[1:]:
        pairs.append((f"启动0 对 启动{s}（逐个发）", rp[(0, "a")], rp[(s, "a")]))
    print("\n## 输出一致性（贪心解码 64 个词元，6 个提示词）\n")
    print("| 比较 | 完全一致的提示词 | 分叉位置 | 分叉前最大 logprob 差 | 分叉处前两名差距 |")
    print("|---|---|---|---|---|")
    for name, A, B in pairs:
        res = [compare(a, b) for a, b in zip(A, B)]
        same = sum(d is None for d, _, _ in res)
        divs = "、".join(str(d) for d, _, _ in res if d is not None) or "—"
        drift = max(x for _, x, _ in res)
        gaps = "、".join(f"{g:.3f}" for d, _, g in res if d is not None and g is not None) or "—"
        print(f"| {name} | {same} / {len(res)} | {divs} | {drift:.2e} | {gaps} |")


def main():
    evs = load(sys.argv[1])
    print("## 启动\n")
    for e in evs:
        if e["ev"] == "ready":
            print(f"- 启动{e['start']}：就绪 {e['ready_s']:.0f} 秒")
        if e["ev"] == "stopped":
            print(f"- 启动{e['start']}：停止 {e['stop_s']:.0f} 秒")
    lat = defaultdict(list)
    for e in evs:
        if e["ev"] == "group":
            lat[e["wl"]] += [r["e2e"] for r in e["reqs"]]
    print("\n每个请求的平均端到端：" + "，".join(f"{k} {st.mean(v):.2f} 秒" for k, v in sorted(lat.items())))
    noise(evs)
    replays(evs)


if __name__ == "__main__":
    main()
