# 在真实 vLLM 上跑完整闭环（DGX Spark）

Agent 改 vLLM 的 Python 源码，控制器在一块 GB10 上起 vLLM 实测、验收、选版。Agent 用的是局域网里另一组 DGX 上部署的
DeepSeek-V4-Flash，通过 Codex 命令行调用，不需要任何外部 token，和行内只能用内部模型的情况一样。

## 文件

| 文件 | 用途 |
|---|---|
| `task.toml` | 任务配置：负载、裁判参数、正确性门槛、写进任务书的运行环境说明 |
| `make-template.sh` | 从 vLLM 镜像里取出 vllm 包的 `.py` 和 `.json`，作为引擎模板 `tpl/` |
| `serve-vllm.sh` | 服务命令：把工作区里和镜像不同的文件覆盖到镜像里装好的 vllm 上，再起 `vllm serve` |
| `Dockerfile.agent` | Agent 的沙箱镜像：只有 Codex 命令行、git、ripgrep、python3 |
| `agent-codex.sh` | Agent 命令：在沙箱容器里跑 `codex exec`，容器里只挂进工作区 |
| `codex-config.toml` | Codex 接 DeepSeek 的配置（OpenAI responses 接口） |
| `card.py` | 从 Agent 最后一条回复里取出假设卡 |

## 准备

```bash
bash make-template.sh
docker build -t rsi-agent:codex -f Dockerfile.agent .
python3 -m venv --system-site-packages ~/rsi-dgx/venv && ~/rsi-dgx/venv/bin/pip install -r ../../requirements.txt
```

`task.toml` 和两个脚本里写死了 `/home/admin/...` 的路径和 DeepSeek 服务的地址，换机器要改。

## 运行

```bash
cd ../..   # 仓库根目录
python -m rsi run --config examples/vllm-dgx/task.toml \
  --agent-cmd "bash $PWD/examples/vllm-dgx/agent-codex.sh"
```

运行要几个小时，放在后台跑；远程启动时用进程号文件防止重复启动，停的时候按进程号停，
不要按命令行文字匹配进程（`--agent-cmd` 的参数里带着脚本路径，会误伤控制器）。
停要用 `kill -TERM`：后台启动的进程继承了"忽略 SIGINT"，`kill -INT` 不起作用。
SIGTERM 不会走清理，停完再按名字删服务容器：`docker rm -f rsi-svc-<端口>`。

## 2026-12-16 实测的测量条件

- 起一次服务 220–240 秒（加载权重 76 秒、即时编译约 60 秒、捕获 CUDA 图 19 秒），停 20–30 秒。
- 同一次启动里各组只差约 0.15%；重启一次整体偏约 1%。所以每组还是重启，但打开了 `share_starts`：
  一次启动把各负载都测完，主负载和守卫负载的比较共用这些启动。
- 逐个发请求的贪心解码逐位一致，跨启动也一致；同样的提示词拼成一批算，会在前两名几乎打平处分叉，
  分叉前 logprob 最多差约 0.5。正确性门槛 `tie_eps`、`drift_tol` 按这个量级定。
  这个门槛拦不住降低数值精度，那一条目前只靠任务书里的规则和人工检查改动。
- 一次运行里第一次起服务明显偏慢：第一次完整运行的第一轮 A/A，W0 前两个请求 5.7 s、4.9 s
  （正常约 4.33 s），这一轮差了 6.9%，其余轮都在 0.3% 以内；均方根算出来的容差因此从 1% 抬到约 4%。
  所以控制器先建正确性参照（两次启动只比输出不计时），再做标定；预热也从 1 个请求加到 2 个，
  因为其他启动的前 1–2 个请求也常慢 3–8%。
- 改了上面两处之后，第二次完整运行（`runs/20261216-153452-run`）的 A/A 容差更大了：W0 8.2%、W1 24%。
  慢的组出现在随机哪一次启动里，不只是第一次。原因是整台机器一直在换页：vLLM 按 0.80 占 97 GiB
  （权重 36.5、KV 缓存 24.2），每次启动又读一遍 36.5 GiB 权重进页缓存；sar 显示运行期间每秒换入约 700 页，
  一直有直接回收，PSI 的内存 full 五分钟均值 11.6%。被换出去的有 openclaw、searxng、收入费用系统，
  还有控制器自己（压测客户端就在里面）。上午探测时没碰上，当时内存压力小。现在：
  - 显存占用降到 0.70，KV 缓存还有约 12 GiB，几路并发的短请求远远用不完；
  - 服务就绪后执行 `drop-weights-cache.py`，丢掉权重文件的页缓存（`ready_cmd`）；
  - 每组请求前后读 `/proc/pressure/memory`，这一组期间内存卡顿超过 100 ms 就作废，换一批提示词在同一次启动里重测
    （`mem_stall_max_ms`），作废的组记在 `void.jsonl`，原始数据里每组带 `mem_stall_ms`。
- 同一次运行里 Agent 三个候选都改了 `low_latency_gemm.py` 里 SM103 的配置表，但 GB10 的计算能力是 (12, 1)，
  走的是 SM121 那张表，三个改动都不会执行（回放漂移为 0，判定是证据不足，没有误收）。
  `service_desc` 现在写明了 sm_121 和"只有 (12, 1) 那一支会执行"。另外工作区把 `__pycache__/`、`*.pyc`
  写进 `.git/info/exclude`，Agent 跑 Python 留下的字节码不再算改动。
- 第三次完整运行（`runs/20261216-205137-run`）改完内存之后，测过的 16 组请求期间内存卡顿都不到 1 ms，
  W0、W1 的 A/A 两轮都在 ±0.6% 以内；W2 有一轮差 4.9%，当时没有卡顿，是这个四路并发负载自己的波动。
  但第 7 次启动时 vLLM 自己没起来：GDN 预热内核报 `CUDA_LAUNCH_INVALID_CONFIG`，接着 Triton 报
  `operation not permitted`，前两次运行 58 次启动都没出过。控制器没有启动重试，整个运行在标定阶段崩了。
  现在 `start_retries = 2`：启动失败换个端口重起，失败记录写在该次启动的日志里。
  另外起服务读权重的那一两分钟仍在换页（pswpout 每秒一千多页），只是不再落在测量的时间段里。

## 2026-12-17 第四次完整运行（`runs/20261216-213411-run`）

12-16 21:34 开始，12-17 00:42 结束，总耗时 11286 秒。闭环完整跑完，没有候选被采纳，最佳版仍是基线
`2968eb766165`。

- 测量条件达标：基线回放两次逐位一致；A/A 6 轮，W0/W1/W3 的 e2e 3 轮容差都是 1.0%，W2 为 3.7%；
  16 组测量期间内存卡顿最大 2.6 ms，没有组作废。
- 候选 1 `qsa-sm121-tune-table`：把 `vllm/models/qwen4_exp/nvidia/ops/qsa.py` 的 `_is_sm120()`
  从 `get_device_capability() == (12, 0)` 改成 `is_device_capability_family(120)`，让 GB10/sm_121 走
  sm_12x 的 QSA 调参表。L1 无真实漂移（`identical 2 / tie_flips 4 / real 0`，`max_drift 0.32`）；
  主负载 W0 测 5 轮，e2e −0.0%（95% CI −0.5% ~ +0.4%），没越过 1.0% 容差，判证据不足。
- 候选 2 `agent-error-02`：Agent 命令退出码 124（1500 秒超时），拒收。
- 第 3 轮 Agent 主动不改（`no-change-round3`）：QSA 的 KV cache 在这台机器上是 bf16，预填充走
  FlashInfer C++ QSA，30 层 GDN、MoE（DeepGemm）和采样都在不可改的编译扩展里；可改的 `vllm/`
  Python 层没有找到值得做且低风险的 lever。闭环以“Agent 没有留下改动”结束。
- 时间账：服务启动 5409 s（48%）、Agent 3652 s（32%）、压测 1997 s（18%）、其他 188 s。
  4 小时预算扣掉约 80 分钟标定，只能完整测 2–3 个候选。下一个瓶颈是候选质量和验证成本，
  不是判定规则；需要先给 Agent 热点信息（或热重载验证）再继续跑。

## 2026-12-18 基线热点剖析

用 `prof/prof-serve.sh` 带 `--profiler-config.profiler=torch` 起基线版本，`prof/profile_client.py`
按 W0/W1/W2 各抓一段 trace，`prof/analyze_profile.py` 汇总 GPU kernel 时间（原始 trace 单文件 0.2–1.4 GB，
只保留汇总和脚本；trace 留在 e692 的 `~/rsi-dgx/profile/out`）。占比是 GPU kernel 时间份额：

| 热点 | W0 | W1 | W2 | 代码 |
|---|---|---|---|---|
| 未量化 bf16 线性层 → cuBLASLt（gemvx / cutlass_80_wmma / cutlass_80_tensorop / nvjet_sm121） | 59.5% | 42.3% | 50.0% | `F.linear` 回落；`skinny_gemm_plans.py`、`low_latency_gemm.py` 可改 |
| MoE 路由专家 FP8 grouped GEMM（DeepGEMM） | 17.2% | 22.2% | 30.7% | 编译内核；`deep_gemm_moe.py` / `deep_gemm_utils.py` 调 |
| HyperConnection（`hc_down_silu_fma`、`_hc_combine_norm`、`_hc_gate_mix`） | 9.0% | 11.9% | 4.7% | CuteDSL / Triton，可改 |
| 已走 `CuteSkinnyGemm` 的 out_proj/o_proj | 8.2% | 3.9% | 6.2% | `skinny_gemm.py`，可改 |
| MoE Triton 小算子（silu_mul_quant、ep_scatter/gather、quant、topk） | 3.3% | 7.4% | 4.1% | `fused_moe/`、`fp8_utils.py`，可改 |
| QSA Triton（splitk / merge / prepare / indexer） | 0.8% | 7.0% | 0.8% | `models/qwen4_exp/nvidia/ops/qsa*.py`，可改 |
| GDN（Triton decode / FlashInfer C++ prefill/conv） | 1.4% | 3.5% | 2.9% | `qwen_gdn_linear_attn.py` + 编译内核 |

关键发现：模型 hidden_size 是 2048，`QWEN4_EXP_SM121_GEMM_PLANS` 里的 17 个形状键与本模型权重匹配 0 个
（那些键对应 hidden=2560 的配置）；通用 `SM121_SKINNY_GEMM_PLANS` 只有 `(2048,4096)` 命中
（40 层 out_proj/o_proj + MTP），其余约 311 次/词元的 bf16 线性 GEMM 全部回退到 cuBLASLt。
运行时合并后的形状是：GDN in_proj_qkvz (12288,2048)、in_proj_ba (64,2048)、QSA qkv_proj (9856,2048)、
out_proj/o_proj (2048,4096)、HC up (8192,256)、router (256,2048)、shared gate_up (1024,2048)、
shared down (2048,512)、shared gate (1,2048)、lm_head (248320,2048)；按 checkpoint 拆开的形状配 plan 不会生效。
Run 4 候选 1 改的 QSA 调参表只影响 0.8%/7.0%/0.8% 的 Triton QSA，这解释了它为什么测不出差异。

`task.toml` 的 `service_desc` 已补上上述热点与形状表，下一轮 Agent 可以直接看到热点所在。
注意：torch profiler 下 kernel 总时间略高于实测 wall（W0 29.1 s vs 26.3 s），占比用于定位，不当性能结论。

## 2026-12-19 第五次完整运行：拿到端到端收益

`runs/20261219-010503-run`，总耗时 22444 秒，候选 4 个、改善 2 个，闭环因时间预算用尽结束，
最佳版提交 `531d592e72bd`。基线/最佳版按同样的复测协议实测（含独立 A/A、逐词元回放、消融）：

| 负载 | 指标 | 基线 | 最佳版 | 变化（95% CI） |
|---|---|---|---|---|
| W0 主负载 | 端到端 | 4366.14 ms | 3832.22 ms | **−12.2%（−12.8% ~ −11.7%）** |
| W0 主负载 | TPOT | 32.62 ms | 28.43 ms | −12.9%（−13.8% ~ −11.9%） |
| W0 主负载 | 吞吐 | 29 tok/s | 33 tok/s | +13.9% |
| W1 守卫（预填充为主） | 端到端 | 1154.89 ms | 1089.02 ms | −5.7%（−5.8% ~ −5.6%） |
| W2 守卫（四路并发解码） | 端到端 | 10489.58 ms | 10289.83 ms | −1.9%（−4.7% ~ +0.9%），无退化证据 |
| W3 留出（闭环里不出现） | 端到端 | 2801.58 ms | 2732.75 ms | −2.5%（−4.8% ~ −0.0%），证据不足但无退化证据 |

- 候选 3 `gb10-qwen4-input-gemm-plans-opb1`（GDN in_proj_qkvz `(12288,2048)` + QSA qkv_proj
  `(9856,2048)` 的 SM121 skinny GEMM 计划）：主负载 −8.4%，消融去掉后 +8.6%（有独立贡献）。
- 候选 4 `gb10-qwen4-lmhead-gemm-plan`（lm_head `(248320,2048)` 的 SM121 skinny GEMM 计划）：
  主负载再 −4.3%，消融去掉后 +4.4%（有独立贡献）。
- 候选 1 曾用 SM100 的 `outputs_per_block=4 / vector_width=8` 配置，logprob 漂移 0.53 被正确性拒收；
  改成 `outputs_per_block=1` + 低 `vector_width` 后才通过正确性并拿到收益。
- 候选 2 `gb10-hc-up-gate-mix-fusion` 单独测约 −1.0% 但未过 1% 容差；消融显示独立贡献不显著，
  仍包含在最佳版里（`final.diff`）。
- 最佳版完整差异已存为 `docs/dgx-gb10-qwen4-final-20261219.diff`，可打回 `workspace/engine` 复现。
- 之后按 48 小时预算续跑：候选 5 `outproj-m6-m8` 证据不足（+0.0%）、候选 6 `shared-gateup` −0.8% 证据不足、
  候选 7 `shared-down` 正确性拒收（漂移 0.80）、候选 8 Agent 无改动提前闭环。最终报告（16:03）
  仍是同一最佳版，W0 端到端 −12.2%，没有新增被采纳的改动。

## 2026-12-20 最佳版热点复查

对 `531d592` 重新用 `prof-serve.sh` / `profile_client.py` / `analyze_profile.py` 抓了一遍
（trace 留在 e692 的 `~/rsi-dgx/profile2/out`），对比基线，热点已经明显转移：

| 热点 | 基线 W0 | 最佳版 W0 | 最佳版 W1 | 最佳版 W2 |
|---|---|---|---|---|
| CuteDSL skinny GEMM（out_proj / GDN qkvz / QSA qkv / lm_head） | 8.2% | **45.5%** | 21.3% | 35.0% |
| DeepGEMM MoE grouped GEMM | 17.2% | 19.6% | 23.5% | 33.2% |
| HyperConnection（`hc_up_gate_mix_small_m` / `hc_down_silu_fma` / `_hc_combine_norm` / `_hc_gate_mix`） | 9.0% | 16.1% | 15.3% | 9.7% |
| 剩余走 cuBLASLt 的未量化 bf16 线性层 | 59.5% | 11.9% | 19.0% | 12.4% |
| MoE Triton 小算子 | 3.3% | 3.6% | 7.8% | 4.2% |
| QSA Triton | 0.8% | 0.9% | 7.4% | 0.9% |
| GDN 注意力 | 1.4% | 1.6% | 3.7% | 3.9% |

结论：两个被采纳的计划把 bf16 线性层从 59.5% 压到 11.9%（W0），现在最大块变成
CuteDSL skinny GEMM 本身（45.5% W0），其次是 MoE DeepGEMM（19.6%）和 HyperConnection（16.1%）。
`task.toml` 的 `service_desc` 已替换为这份当前最佳版热点，并写清剩余 cuBLAS 形状和之前失败/不足的尝试。
下一轮优先方向：调 skinny GEMM 的 `SkinnyGemmConfig`、优化 HC 的 `hc_combine_norm` / `hc_down_silu_fma`、
叠加之前 −0.8% 的 shared gate_up 计划并找其他小改动一起跨过 1% 阈值。
- `task.toml` 的四个负载现在都带 SLA（只用于报告，不参与判定）。`report.md` 和 h2h 的“分位数与 goodput”
  会给出合并逐请求记录后的 p50/p95/p99，以及满足 SLA 的 goodput 和达标率；文件末尾还留了 Poisson 到达的
  守卫负载示例（`arrival = "poisson"` + `request_rate`）。

## 2026-12-21 算子级优化闭环（P1 低 M FP8 MoE + P2v2 两阶段无损 lm_head）

在 `531d592` 基线（W0 3837.90 ms / TPOT 28.56 ms）上继续用 `rsi-infra-mini` 完整协议验收
（`~/rsi-dgx/op-opt/runs/20261221-005550-run`，总耗时 16136 s，A/A 6 轮：W0/W1/W3 e2e 容差 1.0%、W2 1.5%，
无作废组，基线回放两次逐位一致）。最终采纳 **P1 + P2v2**（`abe52d407600`）：

| 负载 | 指标 | `531d592` 基线 | 最佳版 (`P1 + P2v2`) | 增量变化（95% CI） | 相对原始 vLLM 累计 |
|---|---|---|---|---|---|
| W0 主负载 | 端到端 | 3837.90 ms | **3164.54 ms** | **−17.5%（−17.8% ~ −17.3%）** | **−27.5%**（vs 4366.14 ms） |
| W0 主负载 | TPOT | 28.56 ms | **23.21 ms** | **−18.7%（−19.4% ~ −18.1%）** | **−28.8%**（vs 32.62 ms） |
| W0 主负载 | 吞吐 | 33 tok/s | **40 tok/s** | **+21.3%** | **+37.9%**（vs 29 tok/s） |
| W1 守卫（预填充为主） | 端到端 | 1083.53 ms | **1005.04 ms** | **−7.2%（−8.7% ~ −5.8%）** | **−13.0%**（vs 1154.89 ms） |
| W2 守卫（四路并发） | 端到端 | 10349.12 ms | **9919.06 ms** | **−4.2%（−7.0% ~ −1.2%）** | **−5.4%**（vs 10489.58 ms） |
| W3 留出（双路并发） | 端到端 | 2739.83 ms | **2346.86 ms** | **−14.3%（−14.9% ~ −13.8%）** | **−16.2%**（vs 2801.58 ms） |

- **P1 `gb10_small_m_fp8_moe`**（`M <= 2` 2-kernel Triton FP8 融合 MoE，寄存器直解 UE8M0 `int32` packed scale，绕开 DeepGEMM 128 行对齐与 scatter/gather/quant 胶水）：
  `L1` 回放 `real=0, max_drift=0.320`；W0 −7.8%；消融去掉后 **+9.2%（+8.8% ~ +9.7%，有独立贡献）**。
- **P2v2 `two_stage_lm_head`**（`248320×2048` 对称 group=64 int4 离线影子副本 270 MB 粗筛 + top-512 原始 BF16 精确重算，`M <= 8`，并在 `prepare_lm_head_q4()` 中预热 `M in (1,2,3,4,6,8)` 消除首波 W2 JIT 尖峰）：
  `L1` 回放 `real=0, max_drift=0.320`；W0 再 −10.1%；W2 TTFT 从未预热时的 `1.70×` 降至 `0.96×`；消融去掉后 **+11.9%（+10.7% ~ +13.0%，有独立贡献）**。
- **P0 / P0clean**（小 BF16 GEMV / `_PREFETCH_TILES 2→4` + `hc` 标量 `inj` + `hc_down_silu` `split_k=2`）：均因 `L1` 回放出现 1 条实质分叉被拒收，未进入最佳版。
- 完整报告与差异已归档至 [`docs/dgx-gb10-qwen4-op-opt-report-20261221.md`](../../docs/dgx-gb10-qwen4-op-opt-report-20261221.md) 和 [`docs/dgx-gb10-qwen4-op-opt-final-20261221.diff`](../../docs/dgx-gb10-qwen4-op-opt-final-20261221.diff)。
- 部署、单测与完整闭环复现见使用文档 [`docs/dgx-gb10-op-opt-usage.md`](../../docs/dgx-gb10-op-opt-usage.md)。
