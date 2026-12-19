"""Experiment 控制器：标定、验收、选版、消融、归档。全部是确定性代码，不调用模型。"""
from __future__ import annotations

import copy
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

from . import brief, repo, report
from .agents import AgentError
from .config import Config
from .correctness import check, replay
from .measure import Bench, InvalidMeasurement, pool_rounds
from .service import Service, ServiceError, pin
from .stats import METRICS, CI, cis_from_rounds, judge, noise_from_aa, tolerance

NAMES = {"improve": "改善", "insufficient": "证据不足", "regress": "退化", "rejected": "拒收"}
# 续跑需要的全部状态。每验收完一个候选就落盘一次。
STATE_KEYS = ("baseline", "best", "edit_start", "noise", "aa", "base_metrics", "best_metrics",
              "deterministic", "n", "stale", "stacked", "entries", "agent_calls", "calls", "idle")


def ms(seconds: float) -> str:
    return f"{seconds * 1000:.2f}"


def safe_id(raw, n: int) -> str:
    """候选的短名会进目录名，只留字母、数字、下划线和短横线。"""
    return re.sub(r"[^A-Za-z0-9_-]+", "-", str(raw or "")).strip("-")[:40] or f"cand-{n:02d}"


def _worst(cis: dict[str, CI], tol: dict[str, float]) -> str:
    m = max(cis, key=lambda k: cis[k].lo - tol[k])
    c = cis[m]
    return f"{m} 变为 {c.ratio:.2f} 倍（区间 {c.lo:.2f}–{c.hi:.2f}）"


class Controller:
    def __init__(self, cfg: Config, agent, root: Path, run_dir: Path):
        self.cfg, self.agent, self.root, self.run_dir = cfg, agent, root, run_dir
        self.repo = root / cfg.workspace / "engine"
        self.clock: dict[str, float] = defaultdict(float)
        self.t0 = perf_counter()
        self.entries: list[dict] = []
        self.noise: dict[str, dict] = {}          # 负载 → {"n": A/A 轮数, "rms": {指标: 每轮噪声}}
        self.aa: dict[str, dict] = {}
        self.base_metrics: dict[str, dict[str, float]] = {}
        self.best_metrics: dict[str, dict[str, float]] = {}
        self.final: dict[str, dict] = {}
        self.ablation: list[dict] = []
        self.stacked: list[str] = []              # 叠在最佳版之上、还没有定论的候选
        self.agent_calls: list[dict] = []         # 每次调用 Agent 的用量，没有留下改动的那一轮也算
        self.deterministic = True
        self.n = self.stale = 0
        self.calls = 0                            # 单 Agent 模式调用 Agent 的次数，出错和没有留下改动的也算
        self.idle = 0                             # 连续几次调用没有留下改动（keep_going 时才会大于 0）
        self.stop_reason = ""
        self.fleet: dict | None = None            # 多 Agent 模式的汇总，report 用
        self.loop_s = 0.0                         # 闭环本身的墙钟时间，不含标定、消融和交付比较

    def log(self, msg: str) -> None:
        print(f"[{perf_counter() - self.t0:6.1f}s] {msg}", flush=True)

    def tol(self, wl: str, rounds: int) -> dict[str, float]:
        """一次 rounds 轮的比较在这个负载上的容差。轮数越多越窄。"""
        z = self.noise[wl]
        return {m: tolerance(z["rms"][m], z["n"], rounds, self.cfg.tolerance_floor) for m in METRICS}

    # ---------- 准备 ----------

    def _open_bench(self) -> None:
        ws = self.root / self.cfg.workspace
        self.bench = Bench(self.cfg, self.repo, ws / "wt", self.run_dir, self.clock)
        if pin(None, self.cfg.client_cpus):
            self.log(f"控制器和压测客户端绑到核 {self.cfg.client_cpus}，服务绑到核 {self.cfg.service_cpus}")

    def setup(self) -> None:
        ws = self.root / self.cfg.workspace
        repo.rmtree_force(ws)
        ws.mkdir(parents=True)
        self.baseline = repo.init_workspace(self.root / self.cfg.engine_template, self.repo)
        self.best = self.edit_start = self.baseline
        self.log(f"基线提交 {self.baseline[:12]}，源码指纹 {repo.tree_hash(self.repo, self.baseline)[:12]}")
        self._open_bench()

    def calibrate(self) -> None:
        """A/A 标定：同一份源码当作 A 和 B 走完整的比较流程，噪声和容差从结果里来。"""
        cfg = self.cfg
        for wl in cfg.workloads:
            n = cfg.aa_comparisons if wl.role == "primary" else cfg.aa_guard_comparisons
            comps, pairs = [], []
            for i in range(n):
                rounds = self.bench.compare(self.baseline, self.baseline, wl, cfg.rounds, f"aa-{wl.name}-{i}",
                                            key=f"aa-{i}")
                comps.append(cis_from_rounds(rounds))
                pairs += rounds
            self.noise[wl.name] = {"n": len(pairs), "rms": {
                m: noise_from_aa([r["b"][m] / r["a"][m] for r in pairs]) for m in METRICS}}
            tol = self.tol(wl.name, cfg.rounds)
            self.aa[wl.name] = {
                "comparisons": n,
                "ratios": {m: [c[m].ratio for c in comps] for m in METRICS},
                "exceeds_1pct": mean(abs(c["e2e"].ratio - 1) > 0.01 for c in comps),
                "false_positive": mean(judge(c, tol, cfg.targets) != "insufficient" for c in comps),
            }
            self.best_metrics[wl.name] = {m: mean(g[m] for r in pairs for g in r.values()) for m in METRICS}
            self.log(f"A/A {wl.name}：{cfg.rounds} 轮比较的容差 " + "，".join(f"{m} {tol[m] * 100:.1f}%" for m in METRICS)
                     + f"；同版本端到端差异超过 1% 的比例 {self.aa[wl.name]['exceeds_1pct'] * 100:.0f}%")
        self.base_metrics = copy.deepcopy(self.best_metrics)

    def _replay(self, svc: Service) -> list[dict]:
        t0 = perf_counter()
        try:
            return replay(svc.port, self.cfg)
        finally:
            self.clock["正确性检查"] += perf_counter() - t0

    def reference(self) -> None:
        """记录基线的参考输出，并再起一次服务确认基线自身逐位一致。"""
        with self.bench.serve(self.baseline, "ref") as svc:
            self.ref = self._replay(svc)
        with self.bench.serve(self.baseline, "ref-again") as svc:
            res = check(self.ref, self._replay(svc), self.cfg.tie_eps, self.cfg.drift_tol)
        (self.run_dir / "reference.json").write_text(json.dumps(self.ref), encoding="utf-8")
        self.deterministic = res["ok"] and res["tie_flips"] == 0 and res["max_drift"] == 0.0
        self.log("基线回放两次逐位一致" if self.deterministic else f"注意：基线自身不确定，{res}")

    # ---------- 续跑 ----------

    def save_state(self) -> None:
        state = {k: getattr(self, k) for k in STATE_KEYS}
        state.update(clock=dict(self.clock), elapsed=perf_counter() - self.t0)
        tmp = self.run_dir / "state.json.tmp"
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.run_dir / "state.json")

    def resume(self) -> None:
        """从 state.json 接着跑。标定和基线参考输出沿用，已经验收过的候选不重做。"""
        state = json.loads((self.run_dir / "state.json").read_text(encoding="utf-8"))
        for k in STATE_KEYS:
            if k in state:
                setattr(self, k, state[k])
        if "agent_calls" not in state:   # 早先的状态文件没有这一项，从台账里补
            self.agent_calls = [{"round": e["n"], **e["agent"]} for e in self.entries if e.get("agent")]
        self.clock.update(state["clock"])
        self.t0 = perf_counter() - state["elapsed"]   # 时间预算和时间账都按累计算
        if not all(repo.has_commit(self.repo, c) for c in (self.baseline, self.best, self.edit_start)):
            raise SystemExit("工作区里找不到这次运行的提交：工作区已经被后来的运行重建，无法续跑。")
        self.ref = json.loads((self.run_dir / "reference.json").read_text(encoding="utf-8"))
        with (self.run_dir / "ledger.jsonl").open("w", encoding="utf-8") as f:   # 台账以状态文件为准
            f.writelines(json.dumps(e, ensure_ascii=False) + "\n" for e in self.entries)
        self._open_bench()
        if hasattr(self.agent, "skip"):
            self.agent.skip(self.n)
        self.log(f"续跑：已验收 {self.n} 个候选，最佳版 {self.best[:12]}")

    # ---------- 验收一个候选 ----------

    def compare_adaptive(self, a: str, b: str, wl, tag: str):
        """交错配对比较，证据不足就每次加测两轮，直到有结论或到上限。容差随轮数收窄。"""
        cfg = self.cfg
        rounds = self.bench.compare(a, b, wl, cfg.rounds, tag)
        while True:
            cis, tol = cis_from_rounds(rounds), self.tol(wl.name, len(rounds))
            verdict = judge(cis, tol, cfg.targets)
            if verdict != "insufficient" or len(rounds) >= cfg.max_rounds:
                return rounds, cis, tol, verdict
            more = min(2, cfg.max_rounds - len(rounds))
            rounds += self.bench.compare(a, b, wl, more, tag, start=len(rounds))

    def screen(self, n: int, card: dict, parent: str, commit: str, allowed: list[str] | None = None) -> dict:
        """范围校验、正确性回放、快筛。被淘汰时带着 verdict 返回；通过时没有 verdict，接着做 confirm。"""
        cfg, wl = self.cfg, self.cfg.primary
        tag = f"c{n:02d}"
        cdir = self.run_dir / f"cand-{n:02d}-{card['id']}"
        cdir.mkdir(exist_ok=True)
        (cdir / "edit-changes.diff").write_text(repo.diff_text(self.repo, parent, commit), encoding="utf-8")
        (cdir / "source-changes.diff").write_text(repo.diff_text(self.repo, self.baseline, commit), encoding="utf-8")
        changed = repo.changed_paths(self.repo, parent, commit)
        e = {"n": n, **card, "parent": parent[:12], "commit": commit[:12],
             "tree": repo.tree_hash(self.repo, commit)[:12], "changed": changed, "dir": cdir.name}

        def done(verdict: str, stage: str, reason: str) -> dict:
            e.update(verdict=verdict, stage=stage, reason=reason)
            return e

        # 1. 范围校验：不看 Agent 怎么说，只看差异落在哪些路径上
        bad = repo.out_of_scope(changed, allowed or cfg.allowed_paths)
        if bad:
            return done("rejected", "范围校验", f"改动越界：{'、'.join(bad)}")
        try:
            # 2. 正确性回放和快筛，共用一次服务启动
            with self.bench.serve(commit, f"{tag}-screen") as svc:
                res = check(self.ref, self._replay(svc), cfg.tie_eps, cfg.drift_tol)
                e["l1"] = {"identical": res["identical"], "tie_flips": res["tie_flips"],
                           "real": len(res["real"]), "max_drift": res["max_drift"]}
                if res["real"]:
                    return done("rejected", "正确性", f"{len(res['real'])} 条回放与基线实质分叉")
                if not res["ok"]:
                    return done("rejected", "正确性", f"logprob 漂移 {res['max_drift']:.1e}，超过上限 {cfg.drift_tol:g}"
                                "（只改运算顺序的漂移在 1e-15 量级，到 1e-7 量级多半是降低了数值精度）")
                screen = self.bench.run_on(svc, wl, commit, f"{tag}-screen")
        except ServiceError as ex:
            return done("rejected", "服务启动", str(ex))
        except InvalidMeasurement as ex:
            return done("rejected", "响应校验", str(ex))
        limit = self.best_metrics[wl.name]["e2e"] * (1 + cfg.screen_factor * self.tol(wl.name, cfg.rounds)["e2e"])
        e["screen"] = {"e2e": screen["e2e"], "limit": limit}
        if screen["e2e"] > limit:
            return done("regress", "快筛", f"端到端 {ms(screen['e2e'])} ms，超过快筛上限 {ms(limit)} ms")
        return e

    def confirm(self, e: dict, commit: str) -> dict:
        """快筛通过之后：主负载上与最佳版完整比较，再过守卫负载。"""
        cfg, wl = self.cfg, self.cfg.primary
        tag = f"c{e['n']:02d}"

        def done(verdict: str, stage: str, reason: str) -> dict:
            e.update(verdict=verdict, stage=stage, reason=reason)
            return e

        try:
            # 3. 主负载上与最佳版完整比较；证据不足就加测到上限，容差随轮数收窄
            rounds, cis, tol, verdict = self.compare_adaptive(self.best, commit, wl, tag)
            e["primary"] = {m: c.as_dict() for m, c in cis.items()}
            e["rounds"], e["tol"] = len(rounds), tol
            if verdict == "regress":
                return done("regress", "主负载", _worst(cis, tol))
            if verdict == "insufficient":
                c = cis["e2e"]
                return done("insufficient", "主负载",
                            f"测了 {len(rounds)} 轮，端到端 {(c.ratio - 1) * 100:+.1f}%"
                            f"（区间 {(c.lo - 1) * 100:+.1f}% 到 {(c.hi - 1) * 100:+.1f}%），"
                            f"没有越过容差 {tol['e2e'] * 100:.1f}%")

            # 4. 守卫负载：只在准备更新最佳版时跑，任一指标退化就否决
            metrics = {wl.name: {m: mean(r["b"][m] for r in rounds) for m in METRICS}}
            e["guards"] = {}
            for g in cfg.guards:
                grounds = self.bench.compare(self.best, commit, g, cfg.rounds, f"{tag}-{g.name}", key=tag)
                gcis, gtol = cis_from_rounds(grounds), self.tol(g.name, len(grounds))
                e["guards"][g.name] = {m: c.as_dict() for m, c in gcis.items()}
                if judge(gcis, gtol, []) == "regress":
                    return done("regress", "守卫负载", f"{g.name} 的 {_worst(gcis, gtol)}")
                metrics[g.name] = {m: mean(r["b"][m] for r in grounds) for m in METRICS}
            e["_metrics"] = metrics
            c = cis["e2e"]
            return done("improve", "主负载", f"端到端变为 {c.ratio:.2f} 倍（区间 {c.lo:.2f}–{c.hi:.2f}），守卫负载无退化")
        except ServiceError as ex:
            return done("rejected", "服务启动", str(ex))
        except InvalidMeasurement as ex:
            return done("rejected", "响应校验", str(ex))

    def evaluate(self, n: int, card: dict, parent: str, commit: str) -> dict:
        e = self.screen(n, card, parent, commit)
        return e if "verdict" in e else self.confirm(e, commit)

    # ---------- 闭环 ----------

    def _record(self, e: dict) -> None:
        e["best_after"], e["edit_start_after"] = self.best[:12], self.edit_start[:12]
        self.entries.append(e)
        with (self.run_dir / "ledger.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
        if "dir" in e:
            (self.run_dir / e["dir"] / "result.json").write_text(
                json.dumps(e, ensure_ascii=False, indent=2), encoding="utf-8")
        self.save_state()
        who = f"[{e['direction']}·{e['slot']}] " if "slot" in e else ""
        self.log(f"{who}候选 {e['n']} {e['id']}：{NAMES[e['verdict']]}（{e['stage']}）{e['reason']}")

    def _stop(self) -> str:
        cfg = self.cfg
        if perf_counter() - self.t0 >= cfg.time_budget_s:
            return "时间预算用尽"
        if cfg.max_candidates and self.n >= cfg.max_candidates:
            return f"已到候选上限 {cfg.max_candidates} 个"
        if cfg.patience and self.stale >= cfg.patience:
            return f"连续 {self.stale} 个候选没有成为最佳版"
        if cfg.max_calls and self.calls >= cfg.max_calls:
            return f"已用满 {cfg.max_calls} 次 Agent 调用"
        return ""

    def loop(self) -> None:
        cfg, fails = self.cfg, 0
        t_loop = perf_counter()
        while not (why := self._stop()):
            repo.checkout(self.repo, self.edit_start)
            n = self.n + 1
            self.calls += 1
            # 上一次没有留下改动时轮次不变，任务书另存一份，不覆盖上一份
            brief_path = self.run_dir / (f"agent-{n:02d}-brief-retry{self.idle}.md" if self.idle
                                         else f"agent-{n:02d}-brief.md")
            brief_path.write_text(brief.render(self, n), encoding="utf-8")
            context = {
                "round": n, "brief": str(brief_path),
                "baseline": self.baseline, "best": self.best, "edit_start": self.edit_start,
                "allowed_paths": cfg.allowed_paths, "targets": cfg.targets,
                "ledger": str(self.run_dir / "ledger.jsonl"), "run_dir": str(self.run_dir),
                "best_metrics_seconds": self.best_metrics,
            }
            t0 = perf_counter()
            try:
                card = self.agent.propose(self.repo, context)
            except AgentError as ex:
                card, error = None, str(ex)
            else:
                error = ""
            finally:
                self.clock["Agent"] += perf_counter() - t0

            if error:
                # Agent 自己出了问题也记一笔，轮次照常往前走；它留下的半截改动在下一轮检出时清掉
                self.n, self.stale, self.idle, fails = n, self.stale + 1, 0, fails + 1
                self._record({"n": n, "id": f"agent-error-{n:02d}", "hypothesis": "", "expected": "", "changed": [],
                              "verdict": "rejected", "stage": "Agent", "reason": error})
                if fails >= 2:
                    why = "Agent 连续两次没能给出候选"
                    break
                continue
            fails = 0
            if card is None:
                why = "Agent 没有更多候选"
                break
            if card.get("agent"):
                self.agent_calls.append({"round": n, **card["agent"]})
            card["id"] = safe_id(card.get("id"), n)
            commit = repo.commit_all(self.repo, f"cand-{n:02d}: {card['id']}")
            if commit is None:
                if cfg.keep_going and cfg.max_calls:
                    self.idle += 1
                    self.log(f"第 {self.calls} 次调用 Agent 没有留下改动，还剩 {cfg.max_calls - self.calls} 次，接着调用")
                    self.save_state()
                    continue
                why = "Agent 没有留下改动"
                self.save_state()
                break

            self.n, self.idle = n, 0
            e = self.evaluate(n, card, self.edit_start, commit)
            if e["verdict"] == "improve":
                self.best = self.edit_start = commit
                self.best_metrics.update(e.pop("_metrics"))
                self.stale, self.stacked = 0, []
            elif e["verdict"] == "insufficient":
                self.edit_start = commit        # 最佳版不变，但允许沿着它继续
                self.stale += 1
                self.stacked.append(card["id"])
            else:
                self.edit_start = self.best     # 回到最佳版，候选的差异和记录已归档
                self.stale += 1
                self.stacked = []
            self._record(e)
        self.stop_reason = why
        self.loop_s += perf_counter() - t_loop
        self.log(f"{why}，闭环结束")

    def ablate(self) -> None:
        """留一消融：从最佳版里单独回退每一处改动，在主负载上看会变慢多少。

        一个候选叠在"证据不足"的候选之上被接受时，后者也跟着进了最佳版，它有没有用只有这里能看出来。
        """
        cfg, wl = self.cfg, self.cfg.primary
        chain = repo.commits_between(self.repo, self.baseline, self.best)
        if not cfg.ablation or len(chain) < 2:
            return
        by_commit = {e.get("commit"): e for e in self.entries}
        for c in chain:
            e = by_commit.get(c[:12], {})
            row = {"commit": c[:12], "n": e.get("n"), "id": e.get("id", c[:12]), "verdict": e.get("verdict")}
            without = repo.without(self.repo, self.best, c)
            if without is None:
                row["status"] = "coupled"
            else:
                try:
                    rounds = self.bench.compare(self.best, without, wl, cfg.rounds, f"abl-{c[:8]}")
                    cis = cis_from_rounds(rounds)
                    row["cis"] = {m: ci.as_dict() for m, ci in cis.items()}
                    row["status"] = "needed" if judge(cis, self.tol(wl.name, len(rounds)), []) == "regress" else "unclear"
                except (ServiceError, InvalidMeasurement) as ex:
                    row.update(status="broken", why=str(ex)[:120])
            self.ablation.append(row)
            self.log(f"消融 {row['id']}：" + {
                "needed": "去掉后变慢，有独立贡献", "unclear": "去掉后测不出差异",
                "coupled": "它改的那些行已经被后面的改动改写，无法单独回退",
                "broken": "去掉后服务跑不起来，后面的改动依赖它"}[row["status"]])
        repo.checkout(self.repo, self.best)

    def finalize(self) -> Path:
        """基线与最佳版在所有负载上重新比较一次，作为交付数字。"""
        if self.best != self.baseline:
            for wl in self.cfg.workloads:   # 包括留出负载：闭环里没人看到过它，这里第一次测
                rounds = self.bench.compare(self.baseline, self.best, wl, self.cfg.rounds, f"final-{wl.name}",
                                            key="final")
                cis = cis_from_rounds(rounds)
                self.final[wl.name] = {
                    "cis": cis,
                    "verdict": judge(cis, self.tol(wl.name, len(rounds)), self.cfg.targets),
                    "before": {k: mean(r["a"][k] for r in rounds) for k in (*METRICS, "tps")},
                    "after": {k: mean(r["b"][k] for r in rounds) for k in (*METRICS, "tps")},
                    "before_extra": pool_rounds(rounds, "a", wl),
                    "after_extra": pool_rounds(rounds, "b", wl),
                }
            (self.run_dir / "final.diff").write_text(
                repo.diff_text(self.repo, self.baseline, self.best), encoding="utf-8")
        repo.checkout(self.repo, self.best)
        self.total = perf_counter() - self.t0
        path = report.write(self)
        self.write_summary()
        self.log(f"最佳版 {self.best[:12]} 已检出到工作区；报告 {path}")
        return path

    def write_summary(self) -> None:
        """机器可读的结果摘要，给不同运行之间的对比用。"""
        costs = [c["cost_usd"] for c in self.agent_calls if c.get("cost_usd")]
        out = {
            "best": self.best, "baseline": self.baseline, "stop_reason": self.stop_reason,
            "total_s": self.total, "loop_s": self.loop_s,
            "candidates": len(self.entries), "accepted": sum(e["verdict"] == "improve" for e in self.entries),
            "verdicts": {v: sum(e["verdict"] == v for e in self.entries) for v in NAMES},
            "agent_calls": len(self.agent_calls), "cost_usd": sum(costs) if costs else None,
            "final": {w: {"verdict": f["verdict"], **{m: f["cis"][m].as_dict() for m in METRICS}}
                      for w, f in self.final.items()},
            "fleet": self.fleet,
        }
        (self.run_dir / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    def run(self, resume: bool = False) -> Path:
        if resume:
            self.resume()
        else:
            self.setup()
            # 参照放在标定前面：一次运行里第一次起服务明显偏慢（DGX 上实测前两个请求慢 10–30%），
            # 参照只比输出不计时，让它吸收掉这次慢启动，A/A 标定就不会被一个离群轮抬高容差。
            self.reference()
            self.calibrate()
            self.save_state()
        self.loop()
        self.ablate()
        return self.finalize()
