"""任务配置：TOML 文件加 Pydantic 校验。"""
from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class Workload(BaseModel):
    name: str
    desc: str = ""
    # primary：优化目标；guard：更新最佳版前必须不退化；
    # holdout：留出负载，任务书和判定都看不到，只在交付时测一次，用来检验优化是否只对见过的负载有效
    role: Literal["primary", "guard", "holdout"] = "guard"
    prompt_len: int = Field(gt=0)
    max_tokens: int = Field(gt=1)
    requests: int = Field(default=8, gt=0)
    concurrency: int = Field(default=1, gt=0)
    # 可选的 SLA：设置后报告额外统计 goodput（同时满足 TTFT/TPOT[/E2E] 门槛的请求比例和词元吞吐）。
    # 不参与判定，只用来发现“平均变快、但部分请求超过门槛”的退化。
    ttft_sla_ms: float | None = Field(default=None, gt=0)
    tpot_sla_ms: float | None = Field(default=None, gt=0)
    e2e_sla_ms: float | None = Field(default=None, gt=0)
    # 到达模式：constant 沿用原来的并发上限；poisson 按指数分布到达，request_rate 是平均请求/秒。
    arrival: Literal["constant", "poisson"] = "constant"
    request_rate: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _poisson_needs_rate(self):
        if self.arrival == "poisson" and self.request_rate is None:
            raise ValueError(f"负载 {self.name} 使用 poisson 到达时必须设置 request_rate")
        return self


class Direction(BaseModel):
    """多 Agent 模式的一个优化方向。"""
    name: str
    focus: str = ""                 # 写进任务书：这个方向管什么
    allowed_paths: list[str] = []   # 这个方向可以改的路径前缀；留空用全局的 allowed_paths


class Config(BaseModel):
    workspace: str = "workspace"
    engine_template: str = "toy_engine"
    service_cmd: list[str]          # {python} 和 {port} 会被替换
    service_env: dict[str, str] = {}  # 追加给服务进程的环境变量，例如限制 BLAS 线程数
    service_cpus: list[int] = []    # 服务进程绑定的逻辑核；留空不绑
    # 服务接口：toy 是玩具引擎自己的流式格式；openai 是 OpenAI 兼容的 /v1/completions（vLLM、SGLang）
    api: Literal["toy", "openai"] = "toy"
    model: str = ""                 # openai 接口请求里的 model 字段
    stop_cmd: list[str] = []        # 停服务之后再执行的命令，{port} 会被替换；例如 docker rm -f，保证容器真的没了
    ready_cmd: list[str] = []       # 服务就绪之后、开始测之前执行的命令，{port} 会被替换；例如丢掉权重文件的页缓存
    # 服务启动失败时重试的次数。真实引擎偶尔会启动失败（2026-12-16 DGX 上第 65 次启动，GDN 预热内核报 CUDA 错误），
    # 不重试的话标定阶段整个运行崩掉，快筛阶段则把候选错判成"服务启动"失败。候选真把服务改坏时每次都会失败，多花几次启动
    start_retries: int = 0
    request_timeout_s: float = 60.0
    # 测量有效性：每组请求前后读系统的内存压力计数（Linux 的 /proc/pressure/memory，some 那一行），
    # 这一组期间内存卡顿超过这么多毫秒就作废，换一批提示词在同一次启动里重测，最多重测 mem_stall_retries 次。
    # 0 表示不查；没有这个文件的系统上也不查
    mem_stall_max_ms: float = 0.0
    mem_stall_retries: int = 2
    replay_texts: list[str] = []    # 正确性回放用的固定提示词；留空用随机生成的
    # 一次启动把各负载都测一遍，主负载和守卫负载的比较共用这些启动。真实引擎起一次服务要几分钟，
    # 比测量本身贵得多时打开。留出负载只在标定和交付时测
    share_starts: bool = False
    service_desc: str = ""          # 写进任务书「运行环境」：服务怎么起、跑在什么硬件上；留空写启动命令
    client_cpus: list[int] = []     # 控制器和压测客户端绑定的逻辑核；留空不绑
    agent_cpus: list[int] = []      # 多 Agent 模式下 Agent 进程绑定的逻辑核；留空用前两组以外的所有核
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
    max_calls: int = 0              # 单 Agent 调用 Agent 的总次数上限，没有留下改动的那次也算；0 表示不限
    keep_going: bool = False        # Agent 没有留下改动时不结束，接着调用，直到用满 max_calls
    ablation: bool = True          # 闭环结束后做留一消融
    # 多 Agent 模式（python -m rsi fleet）
    directions: list[Direction] = []
    agents: int = Field(default=3, gt=0)   # 同时干活的 Agent 个数
    direction_patience: int = 3     # 一个方向连续这么多个候选没有成为最佳版就关闭；0 表示不关
    aging_s: float = 300.0          # 快筛过的候选排队超过这么久，不再按潜力排，先做完整比较
    replay_prompts: int = 6
    replay_tokens: int = 24
    tie_eps: float = 1e-9           # 分叉处前两名 logprob 之差小于它，算并列翻转；和 drift_tol 一样按双精度定
    # 分叉之前允许的 logprob 漂移。按双精度定：只改运算顺序的漂移在 1e-15 量级，
    # 改成单精度在 1e-7 量级（2026-12-15 两次真实运行里 Agent 这样做过，当时的上限 1e-6 放行了）
    drift_tol: float = 1e-9

    @model_validator(mode="after")
    def _one_primary(self):
        if sum(w.role == "primary" for w in self.workloads) != 1:
            raise ValueError("必须有且只有一个 role = \"primary\" 的负载")
        return self

    @model_validator(mode="after")
    def _directions_in_scope(self):
        names = [d.name for d in self.directions]
        if len(set(names)) != len(names):
            raise ValueError("方向的名字不能重复")
        for d in self.directions:
            bad = [p for p in d.allowed_paths if not any(p.startswith(a) for a in self.allowed_paths)]
            if bad:
                raise ValueError(f"方向「{d.name}」的可改路径超出了全局范围：{bad}")
        return self

    @property
    def api_spec(self) -> dict | None:
        """传给压测客户端：None 是玩具引擎的格式。"""
        return {"model": self.model} if self.api == "openai" else None

    @property
    def primary(self) -> Workload:
        return next(w for w in self.workloads if w.role == "primary")

    @property
    def guards(self) -> list[Workload]:
        return [w for w in self.workloads if w.role == "guard"]

    @property
    def visible(self) -> list[Workload]:
        """闭环里能看到的负载：写进任务书、参与判定。留出负载不在其中。"""
        return [w for w in self.workloads if w.role != "holdout"]


def load(path: str | Path) -> Config:
    return Config.model_validate(tomllib.loads(Path(path).read_text(encoding="utf-8")))
