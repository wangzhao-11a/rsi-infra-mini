"""测量：起服务、跑一组请求、汇总；以及 A、B 两个版本的交错比较。"""
from __future__ import annotations

import itertools
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np

from . import repo
from .config import Config, Workload
from .loadgen import InvalidMeasurement, make_prompt, make_salt, run_requests
from .service import Service

PSI_MEMORY = Path("/proc/pressure/memory")


def mem_stall_us() -> int | None:
    """系统开机以来因内存不足（回收、换页）卡住的累计微秒数，PSI 的 some 一行。没有这个文件时返回 None。"""
    try:
        for line in PSI_MEMORY.read_text().splitlines():
            if line.startswith("some"):
                return int(line.rsplit("total=", 1)[1])
    except (OSError, ValueError, IndexError):
        pass
    return None


def metric_summary(recs: list[dict], wl: Workload, wall_s: float) -> dict:
    """逐请求的分位数和 goodput。

    goodput 只统计同时满足 wl 里已设置的 TTFT/TPOT/E2E SLA 的请求；没有设置 SLA 时全部请求都算达标，
    因此 goodput 等于总输出吞吐。它不参与 judge 的判定，只作为报告里的补充证据。
    """
    out = {"n": len(recs), "wall_s": wall_s}
    for m in ("ttft", "tpot", "e2e"):
        vals = np.asarray([r[m] for r in recs], dtype=float)
        for q in (50, 95, 99):
            out[f"p{q}_{m}"] = float(np.percentile(vals, q)) if len(vals) else None
    good = []
    for r in recs:
        ok = True
        for m in ("ttft", "tpot", "e2e"):
            sla = getattr(wl, f"{m}_sla_ms", None)
            if sla is not None and r[m] * 1000 > sla:
                ok = False
                break
        good.append(ok)
    good_n = sum(good)
    out["good_n"] = good_n
    out["good_frac"] = good_n / len(recs) if recs else 0.0
    out["goodput"] = (sum(r["n_out"] for r, ok in zip(recs, good) if ok) / wall_s) if wall_s > 0 else 0.0
    return out


def pool_rounds(rounds: list[dict], side: str, wl: Workload) -> dict:
    """把多轮同一边的逐请求记录合并，计算真实分位数，而不是先取每轮均值再取分位数。"""
    recs = [r for g in rounds for r in g[side].get("recs", [])]
    wall_s = sum(g[side].get("wall_s", 0.0) for g in rounds)
    return metric_summary(recs, wl, wall_s)


class Bench:
    def __init__(self, cfg: Config, repo_dir: Path, wt_root: Path, run_dir: Path, clock: dict):
        self.cfg, self.repo, self.wt_root, self.run_dir, self.clock = cfg, repo_dir, wt_root, run_dir, clock
        self.raw = run_dir / "raw.jsonl"
        (run_dir / "logs").mkdir(parents=True, exist_ok=True)
        self._salt = random.Random(20261214)
        self._seq = itertools.count(len(list((run_dir / "logs").glob("*.log"))) + 1)  # 续跑时接着编号
        self._shared: dict[tuple, dict] = {}    # share_starts：(A, B, 比较的名字, 轮, 哪一边) → 各负载的汇总

    def serve(self, commit: str, tag: str) -> Service:
        cwd = repo.worktree(self.repo, self.wt_root, commit)
        log = self.run_dir / "logs" / f"{next(self._seq):04d}-{tag}.log"
        return Service(self.cfg.service_cmd, cwd, log, self.cfg.ready_timeout_s, self.clock,
                       env=self.cfg.service_env, cpus=self.cfg.service_cpus, stop_cmd=self.cfg.stop_cmd,
                       ready_cmd=self.cfg.ready_cmd, retries=self.cfg.start_retries)

    def _requests(self, svc: Service, wl: Workload) -> tuple[list[dict], float]:
        # 每次都换一批提示词：重测时用同样的提示词会命中前缀缓存
        words = self.cfg.api == "openai"
        prompts = [make_prompt(wl.name, wl.prompt_len, i, make_salt(self._salt), words) for i in range(wl.requests)]
        warm = [make_prompt(wl.name, wl.prompt_len, 10_000 + i, make_salt(self._salt), words)
                for i in range(self.cfg.warmup)]
        t0 = perf_counter()
        try:
            extra = {} if wl.arrival == "constant" else {"arrival": wl.arrival, "request_rate": wl.request_rate}
            return run_requests(svc.port, prompts, wl.max_tokens, wl.concurrency, warm,
                                api=self.cfg.api_spec, timeout=self.cfg.request_timeout_s, **extra)
        finally:
            self.clock["压测"] += perf_counter() - t0

    def run_on(self, svc: Service, wl: Workload, commit: str, tag: str) -> dict:
        """在一个已就绪的服务上跑一组请求，返回这一组的汇总。

        打开 mem_stall_max_ms 时，这一组期间系统因内存不足卡住太久就作废重测：这时测到的是换页，不是引擎。
        作废的组记在 void.jsonl 里。重测到上限仍超标就用最后一次，在原始数据里标出卡顿时长。"""
        limit = self.cfg.mem_stall_max_ms
        for attempt in range(self.cfg.mem_stall_retries + 1):
            s0 = mem_stall_us()
            recs, wall = self._requests(svc, wl)
            s1 = mem_stall_us()
            stall = (s1 - s0) / 1000 if s0 is not None and s1 is not None else None
            if not limit or stall is None or stall <= limit or attempt == self.cfg.mem_stall_retries:
                break
            print(f"  {tag}：这一组期间内存卡顿 {stall:.0f} ms，超过 {limit:g} ms，作废重测", flush=True)
            with (self.run_dir / "void.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"tag": tag, "commit": commit[:12], "workload": wl.name, "attempt": attempt,
                                    "mem_stall_ms": stall, "e2e": float(np.mean([r["e2e"] for r in recs])),
                                    "tpot": float(np.mean([r["tpot"] for r in recs]))}) + "\n")

        bad = [r for r in recs if r["n_out"] != wl.max_tokens or r["usage_out"] != r["n_out"]]
        if bad:
            raise InvalidMeasurement(f"{len(bad)} 个响应的输出词元数与请求不符（要求 {wl.max_tokens}，实际 {bad[0]['n_out']}）")
        extra = {} if stall is None else {"mem_stall_ms": stall, "attempt": attempt}
        with self.raw.open("a", encoding="utf-8") as f:
            for i, r in enumerate(recs):
                f.write(json.dumps({"tag": tag, "commit": commit[:12], "workload": wl.name, "req": i, **r, **extra})
                        + "\n")
        return {
            "ttft": float(np.mean([r["ttft"] for r in recs])),
            "tpot": float(np.mean([r["tpot"] for r in recs])),
            "e2e": float(np.mean([r["e2e"] for r in recs])),
            "p99_e2e": float(np.percentile([r["e2e"] for r in recs], 99)),
            "tps": sum(r["n_out"] for r in recs) / wall,
            "wall_s": wall,
            "recs": recs,
            "n": len(recs),
        }

    def group(self, commit: str, wl: Workload, tag: str) -> dict:
        with self.serve(commit, tag) as svc:
            return self.run_on(svc, wl, commit, tag)

    def group_all(self, commit: str, tag: str, holdout: bool) -> dict[str, dict]:
        """一次启动，各负载按配置里的顺序各测一组。"""
        wls = [w for w in self.cfg.workloads if holdout or w.role != "holdout"]
        with self.serve(commit, tag) as svc:
            return {w.name: self.run_on(svc, w, commit, f"{tag}-{w.name}") for w in wls}

    def compare(self, a: str, b: str, wl: Workload, rounds: int, tag: str, start: int = 0,
                key: str | None = None) -> list[dict]:
        """交错测量：偶数轮先 A 后 B，奇数轮先 B 后 A，每组都重启服务。

        share_starts 时，名字（key，默认 tag）相同的比较共用启动：同一轮同一边只起一次服务，
        各负载在这一次启动里都测过，后来要别的负载直接取结果。"""
        key = key or tag
        out = []
        for r in range(start, start + rounds):
            res = {}
            for side in (("a", "b") if r % 2 == 0 else ("b", "a")):
                commit = a if side == "a" else b
                if not self.cfg.share_starts:
                    res[side] = self.group(commit, wl, f"{tag}-r{r}{side}")
                    continue
                k = (a, b, key, r, side)
                if wl.name not in self._shared.get(k, {}):
                    holdout = wl.role == "holdout" or key.startswith(("aa-", "final"))
                    self._shared[k] = self.group_all(commit, f"{key}-r{r}{side}", holdout)
                res[side] = self._shared[k][wl.name]
            out.append(res)
        return out
