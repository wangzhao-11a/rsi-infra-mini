"""裁判对照实验：同一批答案已知的候选，分别用两种采纳规则判一遍。

- 单次规则：照 RedRSI-Serve 开源代码的默认做法（runtime/hotswap.py 的采纳判断、run.py 里
  --min-gain-pct 的默认值 0.35），候选只跑一次完整压测，比"当前最好成绩"快 0.35% 以上就采纳，
  并把这一次的成绩记成新的最好成绩。
- 配对规则：本项目的裁判。A/A 标定出容差，候选和基线交错配对测量，证据不足就加测到上限。

候选分两类，答案由构造保证：
- 无效改动：只改一行注释，运行时完全相同，真实效果是 0。
- 真实改进：实验用的基线在预填充里故意多算一些层、结果丢弃；候选去掉其中一部分，一定变快。
  变快多少另用长时间的配对测量给出参考值。

两种规则用的是同一台机器、同一时段、交替进行的测量，区别只在怎么测、怎么判。
"""
from __future__ import annotations

import json
import random
from math import prod
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from . import repo
from .agents import apply_edits
from .config import Config
from .controller import NAMES, Controller
from .service import ServiceError
from .stats import cis_from_rounds

M = "runtime/model.py"
WASTE = 10  # 基线里每 20 个预填充词元有这么多个多算一层
WASTE_EDITS = [
    (M, "DECAY = 0.97\n",
        "DECAY = 0.97\n"
        f"WASTE = {WASTE}  # 对照实验植入的浪费：预填充时每 20 个词元里有这么多个多算一层，结果丢弃\n"),
    (M, "            h += DECAY ** (n - 1 - i) * self._stack(self.emb[tok])\n",
        "            h += DECAY ** (n - 1 - i) * self._stack(self.emb[tok])\n"
        "            if i % 20 < WASTE:\n"
        "                self._layer(self.emb[tok], 0)\n"),
]
GAINS = (2, 4, 8)          # 真实改进：每 20 个词元少浪费这么多层
THRESHOLDS = (0.0035, 0.01, 0.02, 0.05)   # 单次规则的采纳门槛；第一个是 RedRSI-Serve 的默认值
RETRIES = 2    # 服务偶尔起不来（多半是机器内存紧张）时重测几次；这里的候选都是好的，起不来不是它们的问题
NOISY = 0.12   # 每轮噪声超过这个值，报告开头提示这次测量不可靠


def single_rule(best0: float, values: list[float], min_gain: float, ratchet: bool = True) -> tuple[list[bool], float]:
    """按单次规则判一串测量值：比当前最好快 min_gain 以上就采纳，ratchet 时把它记成新的最好。

    测量值本身不受判定影响，所以同一串数据可以按不同门槛重放。返回每个是否采纳和最后的最好成绩。
    """
    best, accepted = best0, []
    for v in values:
        ok = v <= best / (1 + min_gain)
        accepted.append(ok)
        if ok and ratchet:
            best = v
    return accepted, best


def drift_of(values: list[float]) -> float:
    """同一份源码多次单测的整体漂移：后三分之一的中位数相对前三分之一的中位数。"""
    k = max(1, len(values) // 3)
    return median(values[-k:]) / median(values[:k]) - 1


def _pct(x: float) -> str:
    return f"{x * 100:+.1f}%"


class JudgeBench:
    def __init__(self, cfg: Config, root: Path, run_dir: Path, nulls: int = 12, repeats: int = 4,
                 truth_rounds: int = 10, big: int = 3, seed: int = 20261215):
        cfg1 = cfg.model_copy(update={"workloads": [cfg.primary]})   # 只用主负载
        self.ctl = Controller(cfg1, None, root, run_dir)
        self.wl = cfg1.primary
        # 单次规则的一次"完整压测"用更多请求，对应 RedRSI-Serve 一次跑 48 个请求的完整压测
        self.wl_big = self.wl.model_copy(update={"requests": self.wl.requests * big})
        self.nulls, self.repeats, self.truth_rounds, self.big = nulls, repeats, truth_rounds, big
        self.rng = random.Random(seed)
        self.run_dir = run_dir
        self.out: dict = {"settings": {"nulls": nulls, "repeats": repeats, "truth_rounds": truth_rounds,
                                       "single_requests": self.wl_big.requests, "paired_group_requests": self.wl.requests,
                                       "rounds": cfg.rounds, "max_rounds": cfg.max_rounds}}
        self.cost = {"single": {"groups": 0, "seconds": 0.0}, "paired": {"groups": 0, "seconds": 0.0}}
        self.retries = 0                 # 服务没起来、整段重测的次数
        self.bases: list[float] = []   # 每次同期基线单测，按时间先后，用来看机器有没有整体漂移

    # ---------- 准备 ----------

    def _commit(self, base: str, edits, label: str) -> str:
        repo.checkout(self.ctl.repo, base)
        apply_edits(self.ctl.repo, edits, label)
        return repo.commit_all(self.ctl.repo, label)

    def build(self) -> None:
        ctl = self.ctl
        ctl.setup()
        apply_edits(ctl.repo, WASTE_EDITS, "植入浪费")
        base = repo.commit_all(ctl.repo, "bench-baseline: 植入已知的浪费")
        ctl.baseline = ctl.best = ctl.edit_start = base
        self.base = base
        self.null_commits = [self._commit(base, [(M, "DECAY = 0.97\n", f"DECAY = 0.97  # 无效改动 {j}\n")], f"null-{j}")
                             for j in range(self.nulls)]
        self.gain_commits = {k: self._commit(base, [(M, f"WASTE = {WASTE}  #", f"WASTE = {WASTE - k}  #")], f"gain-{k}")
                             for k in GAINS}
        repo.checkout(ctl.repo, base)
        ctl.log(f"实验基线 {base[:12]}：{self.nulls} 个无效改动，{len(GAINS)} 档真实改进")

    # ---------- 两种规则 ----------

    def single(self, commit: str, tag: str, count: bool = True) -> float:
        """一次完整压测。count=False 的是实验自己加测的同期基线，单次规则本身不会测它，不计成本。"""
        t0 = perf_counter()
        v = self._retry(lambda k: self.ctl.bench.group(commit, self.wl_big, f"{tag}{k}")["e2e"], tag)
        if count:
            self.cost["single"]["groups"] += 1
            self.cost["single"]["seconds"] += perf_counter() - t0
        return v

    def _retry(self, fn, tag: str):
        """fn(后缀) 碰到服务起不来就整段重来，最多 RETRIES 次；重来的次数记进报告。"""
        for k in range(RETRIES + 1):
            try:
                return fn(f"-retry{k}" if k else "")
            except ServiceError as ex:
                if k == RETRIES:
                    raise
                self.retries += 1
                self.ctl.log(f"{tag}：服务没起来，重测（第 {k + 1} 次）：{str(ex)[:80]}")

    def single_pair(self, commit: str, tag: str, i: int) -> tuple[float, float]:
        """候选单测一次，紧挨着再单测一次基线，先后按 i 的奇偶交替，抵消线性漂移。返回（基线，候选）。"""
        if i % 2:
            v = self.single(commit, f"{tag}-single")
            b = self.single(self.base, f"{tag}-base", count=False)
        else:
            b = self.single(self.base, f"{tag}-base", count=False)
            v = self.single(commit, f"{tag}-single")
        self.bases.append(b)
        return b, v

    def paired(self, commit: str, tag: str) -> dict:
        t0 = perf_counter()
        rounds, cis, tol, verdict = self._retry(
            lambda k: self.ctl.compare_adaptive(self.base, commit, self.wl, f"{tag}{k}"), tag)
        self.cost["paired"]["groups"] += 2 * len(rounds)
        self.cost["paired"]["seconds"] += perf_counter() - t0
        c = cis["e2e"]
        return {"verdict": verdict, "rounds": len(rounds), "ratio": c.ratio, "lo": c.lo, "hi": c.hi, "tol": tol["e2e"]}

    # ---------- 三段实验 ----------

    def truth(self) -> None:
        """真实改进的参考幅度：长时间的交错配对测量。"""
        self.out["truth"] = {}
        for k, c in self.gain_commits.items():
            rounds = self.ctl.bench.compare(self.base, c, self.wl, self.truth_rounds, f"truth-{k}")
            ci = cis_from_rounds(rounds)["e2e"]
            self.out["truth"][k] = {"ratio": ci.ratio, "lo": ci.lo, "hi": ci.hi, "n": ci.n}
            self.ctl.log(f"真值 gain-{k}：端到端 {_pct(ci.ratio - 1)}（{_pct(ci.lo - 1)} 到 {_pct(ci.hi - 1)}，{ci.n} 轮）")

    def null_phase(self) -> None:
        """一串无效改动，模拟一段没有任何真实进展的优化过程。两种规则交替测量。

        每个候选的单测旁边都有一次同期的基线单测。2026-12-15 第一次完整运行只在开头测了一次基线，
        机器中途整体慢了 25%，单次规则的“当前最好”停在开头那次，之后什么都收不进来，结果没法用。
        """
        rows = []
        for j, c in enumerate(self.null_commits):
            b, v = self.single_pair(c, f"null-{j}", j)
            p = self.paired(c, f"null-{j}-paired")
            rows.append({"j": j, "base_e2e": b, "single_e2e": v, **{f"paired_{k}": x for k, x in p.items()}})
            self.ctl.log(f"无效改动 {j}：单次测量是同期基线的 {v / b:.3f} 倍；配对规则判{NAMES[p['verdict']]}"
                         f"（{p['rounds']} 轮，{_pct(p['ratio'] - 1)}）")
        self.out["null"] = {"rows": rows}

    def gain_phase(self) -> None:
        """每一档真实改进重复几次。单次规则每次重复先测一次基线当"当前最好"，不累积。"""
        rows = []
        for rep in range(self.repeats):
            order = list(self.gain_commits.items())
            self.rng.shuffle(order)
            for k, c in order:
                b, v = self.single_pair(c, f"gain-{k}-r{rep}", len(rows))
                p = self.paired(c, f"gain-{k}-r{rep}-paired")
                rows.append({"k": k, "rep": rep, "base_e2e": b, "single_e2e": v,
                             **{f"paired_{x}": y for x, y in p.items()}})
                self.ctl.log(f"真实改进 gain-{k} 第 {rep + 1} 次：单次 {v / b:.3f} 倍；配对判{NAMES[p['verdict']]}"
                             f"（{p['rounds']} 轮，{_pct(p['ratio'] - 1)}）")
        self.out["gain"] = rows

    # ---------- 汇总 ----------

    def summarize(self) -> dict:
        s: dict = {"null": {}, "gain": {}, "cost": {}, "drift": drift_of(self.bases),
                   "base_spread": max(self.bases) / min(self.bases) - 1}
        nl = self.out["null"]
        # 每次单测除以同期基线，去掉机器整体快慢的影响，再按单次规则逐个累积
        ratios = [r["single_e2e"] / r["base_e2e"] for r in nl["rows"]]
        for thr in THRESHOLDS:
            acc, best = single_rule(1.0, ratios, thr)
            s["null"][f"single@{thr}"] = {"each": sum(x <= 1 / (1 + thr) for x in ratios),
                                          "accepted": sum(acc), "phantom": 1 / best - 1}
        verdicts = [r["paired_verdict"] for r in nl["rows"]]
        gains = [1 / r["paired_ratio"] for r in nl["rows"] if r["paired_verdict"] == "improve"]
        s["null"]["paired"] = {"accepted": verdicts.count("improve"), "regress": verdicts.count("regress"),
                               "insufficient": verdicts.count("insufficient"), "phantom": prod(gains) - 1 if gains else 0.0}
        for k in GAINS:
            rows = [r for r in self.out["gain"] if r["k"] == k]
            d = {f"single@{thr}": sum(r["single_e2e"] <= r["base_e2e"] / (1 + thr) for r in rows) for thr in THRESHOLDS}
            pv = [r["paired_verdict"] for r in rows]
            d.update(paired=pv.count("improve"), paired_insufficient=pv.count("insufficient"),
                     paired_regress=pv.count("regress"), n=len(rows))
            s["gain"][k] = d
        n_cands = self.nulls + self.repeats * len(GAINS)
        for rule, c in self.cost.items():
            s["cost"][rule] = {"groups_per_cand": c["groups"] / n_cands, "seconds_per_cand": c["seconds"] / n_cands}
        return s

    def report(self, s: dict) -> Path:
        st, tr = self.out["settings"], self.out["truth"]
        noise = self.ctl.noise[self.wl.name]["rms"]["e2e"]
        thr0 = THRESHOLDS[0]
        L = ["# 裁判对照实验", "",
             "同一批答案已知的候选，分别用两种采纳规则判一遍。测量在同一台机器上交替进行。", "",
             "## 1　设置", "",
             f"- **单次规则**：照 RedRSI-Serve 开源代码的默认做法，候选只跑一次完整压测（{st['single_requests']} 个请求），"
             f"比当前最好成绩快 {thr0 * 100:.2f}% 以上就采纳，并把这一次的成绩记成新的最好成绩。"
             "下表也列出把门槛提高到 1%、2%、5% 时的结果，用的是同一批测量数据。",
             f"- **配对规则**：本项目的裁判。候选和基线交错测量，每组 {st['paired_group_requests']} 个请求、每组重启服务；"
             f"先测 {st['rounds']} 轮，证据不足就加测到 {st['max_rounds']} 轮；容差来自 A/A 标定，轮数越多越窄。",
             f"- **无效改动** {st['nulls']} 个：只改一行注释，真实效果为 0。",
             f"- **真实改进** {len(GAINS)} 档，每档重复 {st['repeats']} 次：实验基线在预填充里故意多算一些层，候选去掉其中一部分。",
             f"- 这台机器上主负载端到端的每轮噪声（A/A 均方根）是 {noise * 100:.1f}%。",
             "- 单次规则每测一个候选，旁边都单测一次基线（先后交替），候选的成绩除以这次基线，"
             "去掉机器整体变快变慢的影响。这次基线只是实验用的参照，单次规则本身不测它，不计入它的成本。",
             f"- 基线一共单测 {len(self.bases)} 次，最慢比最快慢 {s['base_spread'] * 100:.1f}%；"
             f"后三分之一相对前三分之一 {_pct(s['drift'])}。"
             + (f"服务没起来、整段重测过 {self.retries} 次。" if self.retries else ""), ""]
        if noise > NOISY:
            L += [f"> **这次测量时机器很吵**：每轮噪声 {noise * 100:.1f}%，本机空闲时一般在 4% 到 9%。"
                  "两种规则的结果都不可靠，请在机器空闲时重跑。", ""]
        if abs(s["drift"]) > 2 * noise:
            L += [f"> **机器在实验中途整体漂移了 {_pct(s['drift'])}**，超过每轮噪声的两倍。"
                  "下面的单次规则已经按同期基线校正；真实运行的单次规则没有这个校正，漂移会直接叠加："
                  "机器变慢时什么都收不进来，变快时什么都收。", ""]
        L += [
             "## 2　真实改进的参考幅度", "",
             f"每档用 {st['truth_rounds']} 轮交错配对测量。", "",
             "| 候选 | 端到端变化 | 95% 区间 |", "|---|---|---|"]
        for k in GAINS:
            t = tr[k]
            L.append(f"| gain-{k} | {_pct(t['ratio'] - 1)} | {_pct(t['lo'] - 1)} 到 {_pct(t['hi'] - 1)} |")

        L += ["", "## 3　无效改动：会不会把噪声当成收益", "",
              f"{st['nulls']} 个无效改动依次提交，模拟一段没有任何真实进展的优化过程。"
              "「单个比」是每个候选只和同期基线比、会被收下的个数；「逐个累积」照单次规则的做法，"
              "收下一个就把它的成绩记成新的最好，后面的和它比。「账面提速」是逐个累积后规则自己记下的提速；真实提速是 0。", "",
              "| 规则 | 单个比：误收 | 逐个累积：采纳 | 账面提速 |", "|---|---|---|---|"]
        for thr in THRESHOLDS:
            d = s["null"][f"single@{thr}"]
            name = f"单次，门槛 {thr * 100:g}%" + ("（RedRSI-Serve 默认）" if thr == thr0 else "")
            L.append(f"| {name} | {d['each']} / {st['nulls']} | {d['accepted']} / {st['nulls']} | {_pct(d['phantom'])} |")
        p = s["null"]["paired"]
        L.append(f"| 配对 | {p['accepted']} / {st['nulls']} | {p['accepted']} / {st['nulls']} | {_pct(p['phantom'])} |")
        L += ["", f"配对规则对无效改动的其余结论：证据不足 {p['insufficient']} 个，退化 {p['regress']} 个。"
              "判成退化同样是误判，只是不会进最佳版。", ""]

        L += ["## 4　真实改进：能不能测出来", "",
              f"每格是 {st['repeats']} 次里判成改善的次数。单次规则和同期基线比，不累积。", "",
              "| 候选 | 参考幅度 | " + " | ".join(f"单次 {t * 100:g}%" for t in THRESHOLDS) + " | 配对 | 配对判证据不足 |",
              "|---|---|" + "---|" * len(THRESHOLDS) + "---|---|"]
        for k in GAINS:
            d = s["gain"][k]
            L.append(f"| gain-{k} | {_pct(tr[k]['ratio'] - 1)} | "
                     + " | ".join(f"{d[f'single@{t}']} / {d['n']}" for t in THRESHOLDS)
                     + f" | {d['paired']} / {d['n']} | {d['paired_insufficient']} |")

        c = s["cost"]
        L += ["", "## 5　成本", "",
              "| 规则 | 每个候选起服务次数 | 每个候选秒数 |", "|---|---|---|",
              f"| 单次 | {c['single']['groups_per_cand']:.1f} | {c['single']['seconds_per_cand']:.1f} |",
              f"| 配对 | {c['paired']['groups_per_cand']:.1f} | {c['paired']['seconds_per_cand']:.1f} |", "",
              "## 6　这个实验说明不了的", "",
              "- 这是 CPU 上的玩具引擎，噪声的大小和结构与昇腾、GPU 上的真实服务不同。结论要在真实硬件上重做一遍"
              "（研究方案里的 P0）。",
              "- 只模拟了 RedRSI-Serve 最后那一步的采纳判断。它在完整压测之前还有一道快筛，同样是单次测量，"
              "只会多拒、不会多收；这里没有模拟。",
              "- 它的一次完整压测是 48 个请求、并发 48；这里是串行请求。本机的噪声主要是整组偏移，"
              "加大一组里的请求数改善不大（见 README 的「写的过程中踩到的几件事」）。", ""]
        path = self.run_dir / "report.md"
        path.write_text("\n".join(L), encoding="utf-8")
        return path

    def run(self) -> Path:
        self.build()
        self.ctl.calibrate()
        self.truth()
        self.null_phase()
        self.gain_phase()
        s = self.summarize()
        (self.run_dir / "summary.json").write_text(
            json.dumps({"raw": self.out, "summary": s, "noise": self.ctl.noise},
                       ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        path = self.report(s)
        self.ctl.log(f"报告 {path}")
        return path
