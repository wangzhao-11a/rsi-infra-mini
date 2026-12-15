"""比较两种容差估计：按"比较"取 P95，和把所有轮的比值合并后按 t 分布折算。

用法：python tools/aa_estimators.py runs/<某次运行>/raw.jsonl [更多 raw.jsonl ...]
"""
import json
import re
import sys
from collections import defaultdict

import numpy as np
from scipy import stats as sps

TAG = re.compile(r"^aa-(?P<wl>\w+)-(?P<comp>\d+)-r(?P<round>\d+)(?P<side>[ab])$")
ROUNDS = 3


def load(path):
    """返回 {负载: {比较序号: {轮: {a: 均值, b: 均值}}}}，取端到端。"""
    acc = defaultdict(list)
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if TAG.match(r["tag"]):
            acc[r["tag"]].append(r["e2e"])
    out = defaultdict(lambda: defaultdict(dict))
    for tag, vals in acc.items():
        m = TAG.match(tag)
        out[m["wl"]][int(m["comp"])].setdefault(int(m["round"]), {})[m["side"]] = float(np.mean(vals))
    return out


def p95_of_comparisons(logs_by_comp):
    ratios = [np.exp(np.mean(v)) for v in logs_by_comp]
    return float(np.percentile(np.abs(np.asarray(ratios) - 1), 95))


def pooled(logs, rounds=ROUNDS):
    logs = np.asarray(logs)
    rms = np.sqrt(np.mean(logs ** 2))
    return float(np.expm1(sps.t.ppf(0.975, len(logs)) * rms / np.sqrt(rounds)))


def main():
    rng = np.random.default_rng(0)
    for path in sys.argv[1:]:
        print(path)
        for wl, comps in sorted(load(path).items()):
            by_comp = [[np.log(r["b"] / r["a"]) for _, r in sorted(rs.items())] for _, rs in sorted(comps.items())]
            logs = np.concatenate(by_comp)
            even = [x for c in by_comp for i, x in enumerate(c) if i % 2 == 0]
            odd = [x for c in by_comp for i, x in enumerate(c) if i % 2 == 1]
            sd_means = np.std([np.mean(c) for c in by_comp], ddof=1)
            # 两种估计在重抽样下各自的离散程度：从全部轮里有放回地抽出同样规模的一次标定
            a, b = [], []
            for _ in range(2000):
                fake = rng.choice(logs, size=(len(by_comp), ROUNDS))
                a.append(p95_of_comparisons(fake))
                b.append(pooled(fake.ravel()))
            print(f"  {wl}: {len(by_comp)} 次比较 × {ROUNDS} 轮"
                  f" | 每轮 log 比值的均方根 {np.sqrt(np.mean(logs ** 2)) * 100:.2f}%"
                  f" | 比较均值的标准差 实测 {sd_means * 100:.2f}% / 按独立折算 {np.std(logs, ddof=1) / np.sqrt(ROUNDS) * 100:.2f}%"
                  f" | 先 A 后 B 的轮均值 {np.mean(even) * 100:+.2f}%，先 B 后 A 的轮均值 {np.mean(odd) * 100:+.2f}%")
            print(f"      按比较取 P95：{p95_of_comparisons(by_comp) * 100:.1f}%（重抽样的四分位 {np.percentile(a, 25) * 100:.1f}%–{np.percentile(a, 75) * 100:.1f}%，变异系数 {np.std(a) / np.mean(a):.2f}）")
            print(f"      合并各轮折算：{pooled(logs) * 100:.1f}%（重抽样的四分位 {np.percentile(b, 25) * 100:.1f}%–{np.percentile(b, 75) * 100:.1f}%，变异系数 {np.std(b) / np.mean(b):.2f}）")


if __name__ == "__main__":
    main()
