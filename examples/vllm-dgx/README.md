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

### 2026-12-21 `P1 + P2v2` 最佳版热点复查（`profile3`）

在 `spark-e692` 上对 `abe52d4`（`531d592 + P1 + P2v2`）重跑 `prof/prof-serve.sh` + `profile_client.py` + `analyze_profile.py`
（trace 与汇总留在 `~/rsi-dgx/profile3/`，日志确认 `rsi: 覆盖了 5 个文件`、零推理期 `jit_monitor` 告警）。
GPU kernel 总时间：W0 `25974.9 → 22756.0 ms`（`−12.4%`）、W1 `6828.2 → 6452.0 ms`（`−5.5%`）、W2 `23459.1 → 22797.3 ms`（`−2.8%`）。

| 热点 | `531d592` W0 | `P1+P2v2` W0（ms / %） | `P1+P2v2` W1（ms / %） | `P1+P2v2` W2（ms / %） |
|---|---|---|---|---|
| CuteDSL skinny GEMM（非 `lm_head` 为主） | 45.51% (11821.1 ms) | **38.04%** (8655.7 ms) | 15.90% (1026.1 ms) | 26.96% (6147.1 ms) |
| cuBLASLt / 回退 BF16 GEMM（`gemvx` / `cutlass_80` / `nvjet` / `splitKreduce`） | 11.85% (3078.4 ms) | **17.59%** (4003.7 ms) | **22.12%** (1427.2 ms) | 12.66% (2887.3 ms) |
| HyperConnection（`hc_up_gate_mix_small_m` / `hc_down_silu_fma` / `_hc_combine_norm` / `_hc_gate_mix`） | 16.11% (4184.2 ms) | **16.98%** (3863.7 ms) | 15.62% (1008.1 ms) | 9.97% (2272.7 ms) |
| `P1` GB10 低 M 融合 FP8 MoE（Triton） | 0.00% (0.0 ms) | **15.71%** (3575.1 ms) | 6.63% (427.9 ms) | 0.00% (0.0 ms) |
| DeepGEMM MoE grouped GEMM | 19.59% (5089.0 ms) | 2.49% (566.3 ms) | 16.77% (1082.1 ms) | **35.54%** (8102.1 ms) |
| `P2v2` 两阶段 `lm_head`（Triton） | 0.00% (0.0 ms) | 3.76% (855.6 ms) | 1.79% (115.6 ms) | 4.88% (1111.4 ms) |
| MoE Triton 胶水小算子 | 3.20% (831.4 ms) | 1.62% (369.5 ms) | 7.01% (452.5 ms) | 3.79% (863.3 ms) |
| GDN 注意力 | 1.40% (364.4 ms) | 1.59% (361.6 ms) | 2.95% (190.1 ms) | 3.84% (874.9 ms) |
| QSA Triton | 0.89% (232.2 ms) | 0.91% (207.2 ms) | 7.86% (507.2 ms) | 0.90% (204.1 ms) |
| 其他（norm / rope / act_and_mul 等） | 1.44% (374.3 ms) | 1.31% (297.8 ms) | 3.34% (215.4 ms) | 1.47% (334.3 ms) |

关键发现与下一轮优先级：
- `P2v2` 把 `lm_head`（768 次解码调用）从 `~4.46 s`（含少量 prefill skinny GEMM）压到 **`855.6 ms`**（`~1.11 ms`/次）；`P1` 把 W0 解码 DeepGEMM（`4.49 s`）清零，仅剩 prefill 240 次（`566.3 ms`）。
- **异常值得查**：调用次数完全相同（`84060`、`30480`、`31242`）的未改动 `gemvx` 在 `profile3` 中 W0 反而多了 **`+925.2 ms`**（其中 `30480` 次的 `float/float/float` `gemvx` 从 `126.9 ms` 涨到 `675.4 ms`，`84060` 次 `bf16` `gemvx` 从 `1226.0 ms` 涨到 `1678.5 ms`），同时 `splitKreduce` 降了 `−145.0 ms`；可能与 `P1` 后的 L2/内存状态或共享专家/router 调度有关。
- **下一轮四大高杠杆方向**：
  1. 非 `lm_head` 的 CuteDSL skinny GEMM（W0 **38.04% / 8.66 s**，单 `22860` 次 `219.3 us` 占 22.03%，`30480` 次 `75.4 us` 占 10.10%）：排查并定制 `SkinnyGemmConfig` 或融合量化/量化存储。
  2. 回退 cuBLASLt 的剩余小 BF16 `gemvx`（W0 **17.59% / 4.00 s**）：查清为何 `P1` 后 `gemvx` 变慢 `+925 ms`，以及把 `(64,2048)` / `(1024,2048)` / `(256,2048)` / `(1,2048)` 逐个独立验证（避开 `P0` 混改导致的回放分叉）。
  3. HyperConnection（W0 **16.98% / 3.86 s**）：`hc_up_gate_mix_small_m`（6.63%）、`hc_down_silu_fma`（5.48%）、`_hc_combine_norm_kernel`（4.70%）。
  4. `P1` MoE 扩展至 **`M <= 4`** 或优化 W0 的 `_gb10_fp8_moe_w1_silu_kernel`（10.70%）/ W2 的 DeepGEMM（**35.54% / 8.10 s**）。

## 2026-12-22 第二轮算子优化闭环（`P3` 共享专家 `gate_up` + 微型 `gemv`，累计 −28.5%）

基于 `profile3` 的 decode 关键路径与冷 L2 物理带宽剖析（整模型 `4.954 GB` 权重+状态，GB10 `250 GB/s` 实际持续带宽下限 `19.82 ms/tok`），在 `abe52d4`（`P1 + P2v2`）上继续用同一套 `rsi-infra-mini` 协议续跑验证（`~/rsi-dgx/op-opt/runs/20261222-p3v2-run`，复用 6 轮 A/A 标定，零作废组，`P1`/`P2v2`/`P3` 零推理期 JIT 告警）。最终采纳 **`P1 + P2v2 + P3`**（最佳提交 **`1269afc2a4cd`**）：

| 负载 | 指标 | `531d592` 基线 | 最佳版 (`P1+P2v2+P3`) | 相对 `531d592`（95% CI） | 相对原始 vLLM 累计 |
|---|---|---|---|---|---|
| W0 主负载（700/128, c=1） | 端到端 | 3837.83 ms | **3123.74 ms** | **−18.6%（−19.5% ~ −17.7%）** | **−28.5%**（vs 4366.14 ms） |
| W0 主负载（700/128, c=1） | TPOT | 28.50 ms | **22.89 ms** | **−19.7%（−20.6% ~ −18.7%）** | **−29.8%**（vs 32.62 ms） |
| W0 主负载（700/128, c=1） | 吞吐 | 33 tok/s | **41 tok/s** | **+22.9%** | **+41.4%**（vs 29 tok/s） |
| W1 守卫（3000/16, c=1） | 端到端 | 1087.22 ms | **994.02 ms** | **−8.6%（−10.2% ~ −6.9%）** | **−13.9%**（vs 1154.89 ms） |
| W2 守卫（150/256, c=4） | 端到端 | 10408.97 ms | **9940.23 ms** | **−4.5%（−7.5% ~ −1.4%）** | **−5.2%**（vs 10489.58 ms） |
| W3 留出（1500/64, c=2） | 端到端 | 2740.16 ms | **2330.79 ms** | **−14.9%（−17.4% ~ −12.5%）** | **−16.8%**（vs 2801.58 ms） |

- **候选 6 `P3-gb10-gateup-and-tiny-gemv`（采纳，`improve`）**：合并两处 L1 回放干净的纯无损改动——① 新增 `vllm/models/qwen4_exp/nvidia/ops/gb10_tiny_bf16_gemv.py`（`shared_expert_gate (1,2048)` 消除 40 次 `splitKreduce`，`GDN in_proj_ba (64,2048)` 在 `M=2/4` 提速 `4.0–4.4×`，加载期预热 `M ∈ {1,2,3,4,6,8}`）；② 为 `shared_expert gate_up_proj (1024,2048)` 补充冷 L2 验证的 SM121 `CuteSkinnyGemm` plan（`opb=1, vw=2`，`M=1: 27.71 → 16.64 us / 252.1 GB/s`）。`L1` 回放 `real=0, max_drift=0.323`；初判 3 轮 W0 **`−1.5%（−1.8% ~ −1.2%）`**，守卫 `W1 0.9954×`、`W2 1.0006×`；留一消融去掉后 **`+1.1%（+0.3% ~ +1.9%）`**（区间全正，因下界未越过 `1.0%` 容差保守标注「测不出差异」）。
- **已跳过/拒收**：`P4`（`hc_up_gate_mix_small_m`）冷 L2 仅快 `0.38 us`（`−0.03 ms/tok`）跳过；`P3b` 中 `shared_down (2048,512)` 与单独隔离的 `P3r`（`router (256,2048)`）及 `P5f`（`K=512` 2-pass `.cs` FP8 MoE）均因 `L1` 回放 `real=1` 被拒收，未污染最佳版。
- **物理带宽 Roofline**：`22.89 ms/tok` 对应整模型有效带宽 **`216.4 GB/s`**，已达 GB10 LPDDR5X 规格峰值（`273 GB/s`）的 **`79.3%`**、持续实际峰值（`250 GB/s`，`19.82 ms/tok`）的 **`86.6%`**。
- 完整报告与增量补丁已归档至 [`docs/dgx-gb10-qwen4-op-opt-r2-report-20261222.md`](../../docs/dgx-gb10-qwen4-op-opt-r2-report-20261222.md) 和 [`docs/dgx-gb10-qwen4-op-opt-r2-final-20261222.diff`](../../docs/dgx-gb10-qwen4-op-opt-r2-final-20261222.diff)。

### 2026-12-22 高并发实测（`c = 8 / 16 / 32`，原始镜像 vs `1269afc`）

在 `spark-e692` 上以同一 `serve-vllm.sh` 参数（`--gpu-memory-utilization 0.70`）串行实测 `prompt_len=256, max_tokens=128`（均零错误、零 KV 抢占、`PSI ≤ 0.26 ms`）：

| 负载 | 并发 / 请求数 | 原始 `tok/s` | `1269afc` `tok/s` | 吞吐变化 | 原始 `TPOT` | `1269afc` `TPOT` | `E2E` 变化 |
|---|---|---|---|---|---|---|---|
| `HC8` | `c=8 / 16` | `146.53` | `143.79` | **−1.9%** | `50.57 ms` | `51.60 ms` | **+1.9%** |
| `HC16` | `c=16 / 32` | `214.16` | `211.77` | −1.1% | `68.22 ms` | `68.76 ms` | +1.3% |
| `HC32` | `c=32 / 64` | `291.98` | `291.50` | −0.2% | `100.02 ms` | `100.19 ms` | +0.2% |

**根因定位（`bench_lmhead_crossover.py`）**：
- 当前 `P2v2`（`_lm_head_q4_coarse_kernel`）按 `M=2` 切块重复读取 270 MB int4 权重，导致耗时随 `M` 线性增长：
  - `M=1`: `1.245 ms` vs `cuBLASLt 5.747 ms`（**`4.62×`**）
  - `M=2`: `1.263 ms` vs `4.376 ms`（**`3.47×`**）
  - `M=4`: `2.209 ms` vs `4.403 ms`（**`1.99×`**）
  - `M=6`: `3.198 ms` vs `4.408 ms`（**`1.38×`**）
  - `M=8`: **`4.296 ms`** vs `4.419 ms`（仅 `1.03×`，实测等效读入 `1.08 GB` > 原始 BF16 `1.02 GB`，叠加 `topk`/重算导致 `HC8` 慢 **`+1.03 ms/tok`**）。
- 另在 `HC8/16/32` 运行期捕获 1 次 `_lm_head_q4_coarse_kernel` JIT 告警（`M=5` 或 `M=7` 未预热）。
- **高并发下一步最直接的修法**：将 `_lm_head_q4_coarse_kernel` 改为**权重单次流式加载复用全部 `M` 行**（覆盖 `M <= 32`，并补齐 `M=5/7` 预热），或短期先把 `_MAX_M` 收紧至 `6`；同时如需继续冲 `c=8..32` 大吞吐，核心是大头 `M=4..32` 专家聚合 FP8 MoE。

## 2026-12-24 第三轮：`P2v3` 高并发单次读取 Tensor-Core `lm_head`（`M <= 32` 全线翻正）

将 `two_stage_lm_head.py` 的 `3 <= M <= 32` 升级为 `_lm_head_q4_coarse_tc_topk_kernel`（Triton `tl.dot` Tensor Core，270 MB int4 影子权重仅读 **1 次**，仅编译 `BLOCK_M=16` 与 `BLOCK_M=32` 两档 tile，加载期预热 `M ∈ {1,2,4,16,24,32}` 覆盖 Triton `M % 16 == 0` 特化；`M=1,2` 保持原 SIMT 核不变），并同步将 `low_latency_gemm.py` 守卫扩至 `M <= 32`。

- **独立 GPU 单测**：`M=1..32` 全尺寸首次调用 `≤ 2.20 ms`（零 JIT 尖峰）、`argmax = 1.00`、`top2_err ≤ 0.00505`、CUDA Graph 一致、`M=33` 自动回退。
  - `M=4`: `4.386 → 1.403 ms`（`3.13×`，vs `P2v2 2.209 ms` 再快 `1.57×`）
  - `M=8`: `4.410 → 1.571 ms`（`2.81×`，vs `P2v2 4.296 ms` 再快 **`2.73×`**）
  - `M=16`: `4.475 → 1.689 ms`（`2.65×`）；`M=32`: `4.674 → 2.116 ms`（`2.21×`）
- **L1 64-token 贪心回放**：`identical=4, tie_flips=2, real=0, max_drift=0.323034, ok=True`；全部 6 次配对启动及 `HC8/16/32` 对 `P1`/`P2v3`/`P3` **零 `jit_monitor` 告警**。
- **`P6`（专家聚合 FP8 MoE）可行性结论**：`M=4` 下平均激活 `30.6` 个唯一专家（`96.1 MB`），理论 DRAM 下限就高达 `384.5 us/layer @250 GB/s`，而 DeepGEMM 已达 `412.9 us/layer`，物理空间不足 7%，按门控跳过。

**全并发实测汇总（`P1 + P2v3 + P3`，cum diff 已归档至 [`docs/dgx-gb10-qwen4-op-opt-r3-final-20261224.diff`](../../docs/dgx-gb10-qwen4-op-opt-r3-final-20261224.diff)）：**

| 并发负载 | 指标 | 原始 vLLM | `1269afc` (`P2v2`) | **`P2v3` (`P1+P2v3+P3`)** | **`P2v3` vs `P2v2`（3 轮配对 95% CI）** | **`P2v3` vs 原始** |
|---|---|---|---|---|---|---|
| `W0` (`c=1`, 700/128) | E2E / TPOT | `4366.14 / 32.62 ms` | `3127.15 / 22.86 ms` | **`3117.06 / 22.79 ms`** | `−0.32%` (`[−0.68%, +0.04%]`) | **`−28.6% / −30.1%`** |
| `W1` (`c=1`, 3000/16) | E2E | `1154.89 ms` | `1000.40 ms` | **`1000.84 ms`** | `+0.04%` (`[−0.27%, +0.36%]`) | **`−13.3%`** |
| `W2` (`c=4`, 150/256) | E2E / TPOT | `10489.58 / — ms` | `10257.56 / 39.18 ms` | **`9904.64 / 37.74 ms`** | **`−3.43%` (`[−5.77%, −1.04%]`)** | **`−5.6%`** |
| `W3` (`c=2`, 1500/64) | E2E / TPOT | `2801.58 / — ms` | `2351.50 / 28.40 ms` | **`2337.40 / 28.12 ms`** | `−0.60%` (`[−1.57%, +0.37%]`) | **`−16.6%`** |
| `HC8` (`c=8`, 256/128) | 吞吐 / TPOT | `146.53 tok/s / 50.57 ms` | `143.79 tok/s / 51.60 ms` | **`154.13 tok/s / 47.94 ms`** | **`+7.2%` 吞吐** | **`+5.2%` / `−5.2%`** |
| `HC16` (`c=16`, 256/128) | 吞吐 / TPOT | `214.16 tok/s / 68.22 ms` | `211.77 tok/s / 68.76 ms` | **`220.35 tok/s / 66.30 ms`** | **`+4.1%` 吞吐** | **`+2.9%` / `−2.8%`** |
| `HC32` (`c=32`, 256/128) | 吞吐 / TPOT | `291.98 tok/s / 100.02 ms` | `291.50 tok/s / 100.19 ms` | **`301.01 tok/s / 96.80 ms`** | **`+3.3%` 吞吐** | **`+3.1%` / `−3.2%`** |
