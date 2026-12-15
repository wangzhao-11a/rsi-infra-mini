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


class Bench:
    def __init__(self, cfg: Config, repo_dir: Path, wt_root: Path, run_dir: Path, clock: dict):
        self.cfg, self.repo, self.wt_root, self.run_dir, self.clock = cfg, repo_dir, wt_root, run_dir, clock
        self.raw = run_dir / "raw.jsonl"
        (run_dir / "logs").mkdir(parents=True, exist_ok=True)
        self._salt = random.Random(20261214)
        self._seq = itertools.count(len(list((run_dir / "logs").glob("*.log"))) + 1)  # 续跑时接着编号

    def serve(self, commit: str, tag: str) -> Service:
        cwd = repo.worktree(self.repo, self.wt_root, commit)
        log = self.run_dir / "logs" / f"{next(self._seq):04d}-{tag}.log"
        return Service(self.cfg.service_cmd, cwd, log, self.cfg.ready_timeout_s, self.clock,
                       env=self.cfg.service_env, cpus=self.cfg.service_cpus)

    def run_on(self, svc: Service, wl: Workload, commit: str, tag: str) -> dict:
        """在一个已就绪的服务上跑一组请求，返回这一组的汇总。"""
        prompts = [make_prompt(wl.name, wl.prompt_len, i, make_salt(self._salt)) for i in range(wl.requests)]
        warm = [make_prompt(wl.name, wl.prompt_len, 10_000 + i, make_salt(self._salt)) for i in range(self.cfg.warmup)]
        t0 = perf_counter()
        recs, wall = run_requests(svc.port, prompts, wl.max_tokens, wl.concurrency, warm)
        self.clock["压测"] += perf_counter() - t0

        bad = [r for r in recs if r["n_out"] != wl.max_tokens or r["usage_out"] != r["n_out"]]
        if bad:
            raise InvalidMeasurement(f"{len(bad)} 个响应的输出词元数与请求不符（要求 {wl.max_tokens}，实际 {bad[0]['n_out']}）")
        with self.raw.open("a", encoding="utf-8") as f:
            for i, r in enumerate(recs):
                f.write(json.dumps({"tag": tag, "commit": commit[:12], "workload": wl.name, "req": i, **r}) + "\n")
        return {
            "ttft": float(np.mean([r["ttft"] for r in recs])),
            "tpot": float(np.mean([r["tpot"] for r in recs])),
            "e2e": float(np.mean([r["e2e"] for r in recs])),
            "p99_e2e": float(np.percentile([r["e2e"] for r in recs], 99)),
            "tps": sum(r["n_out"] for r in recs) / wall,
            "n": len(recs),
        }

    def group(self, commit: str, wl: Workload, tag: str) -> dict:
        with self.serve(commit, tag) as svc:
            return self.run_on(svc, wl, commit, tag)

    def compare(self, a: str, b: str, wl: Workload, rounds: int, tag: str, start: int = 0) -> list[dict]:
        """交错测量：偶数轮先 A 后 B，奇数轮先 B 后 A，每组都重启服务。"""
        out = []
        for r in range(start, start + rounds):
            res = {}
            for side in (("a", "b") if r % 2 == 0 else ("b", "a")):
                res[side] = self.group(a if side == "a" else b, wl, f"{tag}-r{r}{side}")
            out.append(res)
        return out
