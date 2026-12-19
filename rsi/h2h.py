"""头对头：几次运行各自交付的最佳版，放在同一段时间里一起测。

每次运行的报告只说明它相对基线快了多少，而且各自标定、各自受当时机器状态的影响，不能直接相减。
这里把每次运行的 final.diff 重新打到同一份引擎模板上，基线和所有不同的最佳版每一轮各测一组，
每轮的先后用固定种子打乱。每个版本都和同一轮的基线配对，版本之间也能按轮配对比较。

标签里 # 前面相同的运行算同一组（例如 单Agent#1、单Agent#2），报告按组汇总。这里不调用 Agent。
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean

import numpy as np
from scipy import stats as sps

from . import repo
from .config import Config, load
from .measure import Bench, metric_summary
from .service import pin
from .stats import METRICS, cis_from_rounds

LABEL = {"ttft": "TTFT", "tpot": "TPOT", "e2e": "端到端"}
ROLE = {"primary": "主", "guard": "守卫", "holdout": "留出"}


def _pct(r: float) -> str:
    return f"{(r - 1) * 100:+.1f}%"


def at_candidate(r: Path, n: int) -> tuple[Path, str]:
    """一次运行在候选 n 成为最佳版时的源码：那个候选相对基线的差异，和当时记录的源码指纹。"""
    state = json.loads((r / "state.json").read_text(encoding="utf-8"))
    e = next((e for e in state["entries"] if e["n"] == n), None)
    if e is None or e["verdict"] != "improve":
        raise SystemExit(f"{r.name} 的候选 {n} 没有成为最佳版，不能取它当时的版本")
    return r / e["dir"] / "source-changes.diff", e["tree"]


def rebuild(root: Path, cfg: Config, ws: Path, runs: list[Path],
            cuts: list[int | None] | None = None) -> tuple[Path, str, list[str]]:
    """在 ws 下重建引擎，把每次运行的 final.diff 打在基线上，核对源码指纹和当时记录的一致。

    cuts 里给了候选编号的运行，不取最后的最佳版，取那个候选成为最佳版时的源码。
    """
    repo.rmtree_force(ws)
    ws.mkdir(parents=True)
    eng = ws / "engine"
    base = repo.init_workspace(root / cfg.engine_template, eng)
    commits = []
    for r, cut in zip(runs, cuts or [None] * len(runs)):
        repo.checkout(eng, base)
        if cut:
            diff, want = at_candidate(r, cut)
        else:
            diff, want = r / "final.diff", None
        if not diff.exists() or not diff.read_text(encoding="utf-8").strip():
            commits.append(base)    # 那次运行交付的就是基线
            continue
        repo.apply_patch(eng, diff.read_text(encoding="utf-8"))
        c = repo.commit_all(eng, r.name)
        if not cut:
            state = json.loads((r / "state.json").read_text(encoding="utf-8"))
            want = next((e["tree"] for e in state["entries"] if e.get("commit") == state["best"][:12]), None)
        got = repo.tree_hash(eng, c)[:12]
        if want and want != got:
            raise SystemExit(f"{r.name} 的最佳版重建出来的源码指纹 {got} 和当时记录的 {want} 不一致")
        commits.append(c)
    return eng, base, commits


def schedule(n: int, r: int) -> list[int]:
    """第 r 轮 n 个版本的测量先后：每轮用固定的种子打乱，一轮之内的慢漂移平均分到各个版本上，结果可以复现。"""
    order = list(range(n))
    random.Random(20261215 + r).shuffle(order)
    return order


def arm_of(label: str) -> str:
    return label.split("#")[0]


def t_interval(logs: list[float], level: float = 0.95) -> tuple[float, float, float]:
    """对数比值的均值和 t 区间，换回比值。"""
    x = np.asarray(logs, dtype=float)
    m = float(x.mean())
    if len(x) < 2 or float(x.std(ddof=1)) == 0.0:
        return float(np.exp(m)), float(np.exp(m)), float(np.exp(m))
    half = float(sps.t.ppf(0.5 + level / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    return float(np.exp(m)), float(np.exp(m - half)), float(np.exp(m + half))


def run(root: Path, run_dir: Path, runs: list[Path], labels: list[str], rounds: int,
        cuts: list[int | None] | None = None) -> Path:
    if len(labels) != len(runs):
        raise SystemExit("--labels 的个数要和运行目录一样多")
    cuts = cuts or [None] * len(runs)
    cfg = load(runs[0] / "task.toml")     # 用第一次运行当时的配置，负载和比较方式都一样
    ws = root / "workspace-h2h"
    eng, base, commits = rebuild(root, cfg, ws, runs, cuts)
    # 同一份源码只测一次：按源码指纹去重
    by_tree: dict[str, str] = {}
    for c in [base, *commits]:
        by_tree.setdefault(repo.tree_hash(eng, c), c)
    rep = {c: by_tree[repo.tree_hash(eng, c)] for c in [base, *commits]}
    versions = list(by_tree.values())
    clock = defaultdict(float)
    bench = Bench(cfg, eng, ws / "wt", run_dir, clock)
    pin(None, cfg.client_cpus)
    print(f"{len(runs)} 次运行，{len(versions) - 1} 个不同的最佳版加基线，每个负载测 {rounds} 轮", flush=True)

    data: dict[str, dict[str, list[dict]]] = {}
    for wl in cfg.workloads:
        data[wl.name] = {v: [None] * rounds for v in versions}
        for r in range(rounds):
            for i in schedule(len(versions), r):
                v = versions[i]
                data[wl.name][v][r] = bench.group(v, wl, f"h2h-{wl.name}-r{r}-v{i}")
        print(f"{wl.name} 测完", flush=True)

    def logs(label: str, wl: str, m: str = "e2e") -> list[float]:
        v = rep[commits[labels.index(label)]]
        return [float(np.log(b[m] / a[m])) for a, b in zip(data[wl][base], data[wl][v])]

    sums = [json.loads((r / "summary.json").read_text(encoding="utf-8")) for r in runs]
    for i, (r, cut) in enumerate(zip(runs, cuts)):
        if cut:   # 回退到候选 cut 的运行：成为最佳版的个数只数到它为止，调用次数和花费照实
            st = json.loads((r / "state.json").read_text(encoding="utf-8"))
            sums[i] = dict(sums[i], accepted=sum(e["verdict"] == "improve" and e["n"] <= cut for e in st["entries"]))
    arms = list(dict.fromkeys(arm_of(x) for x in labels))
    wls = cfg.workloads

    def fmt(t) -> str:
        return f"{_pct(t[0])}（{_pct(t[1])} 到 {_pct(t[2])}）"

    L = ["# 头对头比较", "",
         f"{datetime.now():%Y-%m-%d %H:%M}。{len(runs)} 次运行的最佳版重建在同一份引擎模板上，去重后 "
         f"{len(versions) - 1} 个不同版本，加上基线，每个负载每轮各测一组，共 {rounds} 轮；"
         "每轮的先后用固定种子打乱，每组重启服务。这一步不调用 Agent。", "",
         "## 1　每次运行", "",
         "| 运行 | 目录 | Agent | 调用次数 | 美元 | 候选 / 成为最佳版 | 证据不足 / 退化 / 拒收 | 合并冲突 | 闭环秒 | 停下的原因 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for lab, r, s, cut in zip(labels, runs, sums, cuts):
        f = s.get("fleet") or {}
        who = ("1 个，轮换方向" if f.get("rotate") else f"{f['agents']} 个并行") if f else "1 个"
        calls = f.get("calls", s["agent_calls"]) if f else s["agent_calls"]
        v = s["verdicts"]
        where = f"`{r.name}`" + (f"，取候选 {cut} 时的最佳版" if cut else "")
        L.append(f"| {lab} | {where} | {who} | {calls} | {s['cost_usd'] or 0:.2f} | {s['candidates']} / {s['accepted']} | "
                 f"{v['insufficient']} / {v['regress']} / {v['rejected']} | {f.get('conflicts', 0)} | {s['loop_s']:.0f} | "
                 f"{s['stop_reason']} |")
    L += ["", "## 2　每次运行的最佳版相对基线（端到端，同一段时间里测）", "",
          "| 运行 | " + " | ".join(f"{w.name}（{ROLE[w.role]}）" for w in wls) + " |", "|---|" + "---|" * len(wls)]
    for lab in labels:
        same = rep[commits[labels.index(lab)]] == base
        L.append(f"| {lab} | " + " | ".join("交付的是基线" if same else fmt(t_interval(logs(lab, w.name))) for w in wls) + " |")
    dup = len(runs) - (len(versions) - 1)
    L += ["", f"区间只反映这 {rounds} 轮测量的波动。" + (f"有 {dup} 次运行交付的源码和别的运行完全相同。" if dup > 0 else ""), ""]

    L += ["## 2.1　分位数与 goodput", "",
          "分位数把各轮的逐请求记录合并后计算；goodput 只统计满足任务里 SLA 的请求，"
          "括号里是达标请求占比。没有配置 SLA 时全部请求都计为达标。", "",
          "| 运行 | 负载 | p50（ms） | p95（ms） | p99（ms） | goodput（达标率） |",
          "|---|---|---|---|---|---|"]
    for lab in labels:
        v = rep[commits[labels.index(lab)]]
        for w in wls:
            recs = [r for g in data[w.name][v] for r in g.get("recs", [])]
            wall_s = sum(g.get("wall_s", 0.0) for g in data[w.name][v])
            s = metric_summary(recs, w, wall_s)
            L.append(f"| {lab} | {w.name}（{ROLE[w.role]}） | {s['p50_e2e'] * 1000:.2f} | "
                     f"{s['p95_e2e'] * 1000:.2f} | {s['p99_e2e'] * 1000:.2f} | "
                     f"{s['goodput']:.1f}（{s['good_frac'] * 100:.1f}%） |")
    L.append("")

    L += ["## 3　按组汇总", "",
          "提速取各次运行的几何平均；括号里是各次运行里最差和最好的一次，看结果稳不稳。", "",
          "| 组 | 次数 | 平均调用次数 | 平均美元 | 平均闭环秒 | 平均成为最佳版 | "
          + " | ".join(f"{w.name}（{ROLE[w.role]}）端到端" for w in wls) + " |",
          "|---|---|---|---|---|---|" + "---|" * len(wls)]
    for arm in arms:
        idx = [i for i, x in enumerate(labels) if arm_of(x) == arm]
        ss = [sums[i] for i in idx]
        calls = [(s.get("fleet") or {}).get("calls", s["agent_calls"]) for s in ss]
        cells = []
        for w in wls:
            per = [float(np.mean(logs(labels[i], w.name))) for i in idx]
            g = float(np.exp(np.mean(per)))
            cells.append(f"{_pct(g)}（{_pct(float(np.exp(max(per))))} 到 {_pct(float(np.exp(min(per))))}）")
        L.append(f"| {arm} | {len(idx)} | {mean(calls):.1f} | {mean(s['cost_usd'] or 0 for s in ss):.2f} | "
                 f"{mean(s['loop_s'] for s in ss):.0f} | {mean(s['accepted'] for s in ss):.1f} | " + " | ".join(cells) + " |")
    L.append("")

    if len(arms) > 1:
        L += ["## 4　组与组之间（端到端）", "",
              "每一轮先把一组里各次运行相对基线的对数比值取平均，再看两组之差；区间只反映测量波动，"
              "不反映 Agent 每次跑出来的结果不同——那一项看第 3 节括号里的范围。", "",
              "| 比较 | " + " | ".join(f"{w.name}（{ROLE[w.role]}）" for w in wls) + " |", "|---|" + "---|" * len(wls)]
        for i, x in enumerate(arms):
            for y in arms[i + 1:]:
                cells = []
                for w in wls:
                    ax = np.mean([logs(lab, w.name) for lab in labels if arm_of(lab) == x], axis=0)
                    ay = np.mean([logs(lab, w.name) for lab in labels if arm_of(lab) == y], axis=0)
                    cells.append(fmt(t_interval(list(ay - ax))))
                L.append(f"| {y} 相对 {x} | " + " | ".join(cells) + " |")
        L.append("")

    path = run_dir / "report.md"
    path.write_text("\n".join(L), encoding="utf-8")
    (run_dir / "h2h.json").write_text(json.dumps({
        "runs": [r.name for r in runs], "labels": labels, "rounds": rounds,
        "e2e_logs": {lab: {w.name: logs(lab, w.name) for w in wls} for lab in labels}}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    repo.checkout(eng, base)
    print(f"报告 {path}", flush=True)
    return path
