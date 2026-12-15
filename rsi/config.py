"""任务配置：TOML 文件加 Pydantic 校验。"""
from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class Workload(BaseModel):
    name: str
    desc: str = ""
    role: Literal["primary", "guard"] = "guard"
    prompt_len: int = Field(gt=0)
    max_tokens: int = Field(gt=1)
    requests: int = Field(default=8, gt=0)
    concurrency: int = Field(default=1, gt=0)


class Config(BaseModel):
    workspace: str = "workspace"
    engine_template: str = "toy_engine"
    service_cmd: list[str]          # {python} 和 {port} 会被替换
    service_env: dict[str, str] = {}  # 追加给服务进程的环境变量，例如限制 BLAS 线程数
    service_cpus: list[int] = []    # 服务进程绑定的逻辑核；留空不绑
    client_cpus: list[int] = []     # 控制器和压测客户端绑定的逻辑核；留空不绑
    allowed_paths: list[str]        # Agent 可以修改的路径前缀
    workloads: list[Workload]
    targets: list[str] = ["e2e"]    # 目标指标；ttft / tpot / e2e
    rounds: int = 3                 # 一次比较的初始轮数，每轮 A、B 各测一组
    max_rounds: int = 7             # 证据不足时加测的上限
    aa_comparisons: int = 6         # 主负载 A/A 标定的比较次数
    aa_guard_comparisons: int = 4   # 守卫负载 A/A 标定的比较次数
    tolerance_floor: float = 0.01   # 容差下限
    screen_factor: float = 3.0      # 快筛：比最佳版慢超过 screen_factor × 容差就淘汰
    warmup: int = 2
    ready_timeout_s: float = 30.0
    time_budget_s: float = 1800.0
    max_candidates: int = 0         # 候选个数上限；0 表示不限
    patience: int = 0               # 连续这么多个候选没有成为最佳版就停；0 表示不限
    ablation: bool = True           # 闭环结束后做留一消融
    replay_prompts: int = 6
    replay_tokens: int = 24
    tie_eps: float = 1e-6           # 分叉处前两名 logprob 之差小于它，算并列翻转
    drift_tol: float = 1e-6         # 分叉之前允许的 logprob 漂移

    @model_validator(mode="after")
    def _one_primary(self):
        if sum(w.role == "primary" for w in self.workloads) != 1:
            raise ValueError("必须有且只有一个 role = \"primary\" 的负载")
        return self

    @property
    def primary(self) -> Workload:
        return next(w for w in self.workloads if w.role == "primary")

    @property
    def guards(self) -> list[Workload]:
        return [w for w in self.workloads if w.role == "guard"]


def load(path: str | Path) -> Config:
    return Config.model_validate(tomllib.loads(Path(path).read_text(encoding="utf-8")))
