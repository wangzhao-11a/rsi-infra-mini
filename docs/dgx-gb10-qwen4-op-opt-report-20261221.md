# RSI-Infra-Mini 实验报告

- 时间：2026-12-21 11:30，总耗时 16136 秒
- 基线提交 `871d3f0bca9d`，最佳版提交 `abe52d407600`
- 目标指标：端到端；允许修改的路径：vllm/
- 候选 5 个，其中成为最佳版的 2 个；闭环结束的原因：已到候选上限 5 个

## 1　A/A 标定

同一份基线源码当作 A 和 B 走完整的比较流程。每轮噪声是各轮 log(B/A) 的均方根；容差是同版本做一次比较时比值偏离 1 的 95% 范围，按轮数折算，轮数越多越窄。

| 负载 | 输入 / 输出 | A/A 轮数 | 端到端每轮噪声 | TTFT 容差（3 轮） | TPOT 容差 | 端到端容差 | 端到端容差（5 轮） | 同版本差异超过 1% 的比例 | 新规则误判率（样本内） |
|---|---|---|---|---|---|---|---|---|---|
| W0 中等提示、单路解码（主） | 700 / 128 | 6 | 0.6% | 9.6% | 1.0% | 1.0% | 1.0% | 0% | 0% |
| W1 长提示、短输出（预填充为主）（守卫） | 3000 / 16 | 6 | 0.6% | 2.2% | 1.6% | 1.0% | — | 0% | 0% |
| W2 短提示、长输出、四路并发（守卫） | 150 / 256 | 6 | 1.1% | 12.2% | 1.3% | 1.5% | — | 0% | 0% |
| W3 较长提示、中等输出、两路并发（留出） | 1500 / 64 | 6 | 0.6% | 1.0% | 1.0% | 1.0% | — | 0% | 0% |

基线回放两次逐位一致。

## 2　基线与最佳版

| 负载 | 指标 | 基线（ms） | 最佳版（ms） | 变化 | 95% 区间 |
|---|---|---|---|---|---|
| W0（主） | TTFT | 211.31 | 217.29 | +3.0% | -14.1% 到 +23.5% |
| W0（主） | TPOT | 28.56 | 23.21 | -18.7% | -19.4% 到 -18.1% |
| W0（主） | 端到端 | 3837.90 | 3164.54 | -17.5% | -17.8% 到 -17.3% |
| W0（主） | 吞吐（词元/秒） | 33 | 40 | +21.3% | — |
| W1（守卫） | TTFT | 651.81 | 654.66 | +0.5% | -3.7% 到 +4.8% |
| W1（守卫） | TPOT | 28.78 | 23.36 | -18.8% | -20.8% 到 -16.8% |
| W1（守卫） | 端到端 | 1083.53 | 1005.04 | -7.2% | -8.7% 到 -5.8% |
| W1（守卫） | 吞吐（词元/秒） | 15 | 16 | +7.8% | — |
| W2（守卫） | TTFT | 254.09 | 263.39 | +4.0% | -27.6% 到 +49.6% |
| W2（守卫） | TPOT | 39.59 | 37.87 | -4.3% | -6.7% 到 -2.0% |
| W2（守卫） | 端到端 | 10349.12 | 9919.06 | -4.2% | -7.0% 到 -1.2% |
| W2（守卫） | 吞吐（词元/秒） | 99 | 103 | +4.3% | — |
| W3（留出） | TTFT | 555.28 | 553.74 | -0.3% | -0.8% 到 +0.2% |
| W3（留出） | TPOT | 34.67 | 28.46 | -17.9% | -18.5% 到 -17.3% |
| W3（留出） | 端到端 | 2739.83 | 2346.86 | -14.3% | -14.9% 到 -13.8% |
| W3（留出） | 吞吐（词元/秒） | 47 | 54 | +16.8% | — |

### 2.1　分位数与 goodput

分位数把多轮里的逐请求记录合并后计算，不是各轮均值的分位数。goodput 不参与判定，用来补充检查平均提速是否以一部分请求超过 SLA 为代价。

| 负载 | 指标 | 基线 p50 | 最佳版 p50 | 基线 p95 | 最佳版 p95 | 基线 p99 | 最佳版 p99 |
|---|---|---|---|---|---|---|---|
| W0（主） | TTFT | 210.41 | 218.22 | 233.56 | 225.43 | 252.98 | 229.05 |
| W0（主） | TPOT | 28.54 | 23.20 | 28.65 | 23.36 | 28.66 | 23.38 |
| W0（主） | 端到端 | 3836.11 | 3168.43 | 3856.66 | 3180.47 | 3884.09 | 3181.76 |
| W1（守卫） | TTFT | 654.93 | 653.92 | 665.59 | 663.90 | 666.80 | 665.81 |
| W1（守卫） | TPOT | 28.90 | 23.54 | 29.39 | 23.77 | 29.52 | 24.23 |
| W1（守卫） | 端到端 | 1085.69 | 1004.30 | 1098.32 | 1017.41 | 1101.48 | 1018.81 |
| W2（守卫） | TTFT | 237.07 | 303.63 | 340.06 | 325.27 | 340.33 | 326.04 |
| W2（守卫） | TPOT | 39.78 | 37.96 | 40.53 | 38.53 | 40.59 | 38.73 |
| W2（守卫） | 端到端 | 10422.10 | 9931.26 | 10554.72 | 10065.23 | 10559.87 | 10065.57 |
| W3（留出） | TTFT | 557.92 | 550.42 | 651.27 | 655.68 | 651.77 | 656.06 |
| W3（留出） | TPOT | 34.53 | 28.26 | 36.49 | 30.18 | 36.49 | 30.23 |
| W3（留出） | 端到端 | 2747.38 | 2353.56 | 2775.12 | 2384.43 | 2782.27 | 2385.03 |

goodput = 满足 SLA 的请求的输出词元吞吐（tok/s），括号里是达标请求占比。

| 负载 | SLA | 基线 goodput（达标率） | 最佳版 goodput（达标率） | 比值 |
|---|---|---|---|---|
| W0（主） | TTFT≤250ms、TPOT≤35ms、端到端≤4500ms | 31.5（94.4%） | 40.4（100.0%） | 1.284 |
| W1（守卫） | TTFT≤700ms、TPOT≤35ms、端到端≤1200ms | 14.8（100.0%） | 15.9（100.0%） | 1.078 |
| W2（守卫） | TTFT≤300ms、TPOT≤45ms、端到端≤11000ms | 53.6（54.2%） | 34.4（33.3%） | 0.642 |
| W3（留出） | TTFT≤600ms、TPOT≤38ms、端到端≤2900ms | 23.3（50.0%） | 27.2（50.0%） | 1.168 |


留出负载在闭环里没有出现过：任务书不写它，判定不用它，这里是第一次测。它用来检验优化是不是只对见过的负载有效。
- W3 较长提示、中等输出、两路并发（输入 1500、输出 64、并发 2）：改善

最佳版相对基线的全部源码差异在 `final.diff`。

## 3　候选清单

| # | 候选 | 假设 | Agent 的预期 | 改动文件 | 结论 | 判定环节 | 说明 | 主负载端到端变化（95% 区间） |
|---|---|---|---|---|---|---|---|---|
| 1 | P0-gb10-gemv-and-micro-wins | Pack validated micro-wins (_PREFETCH_TILES=4, hc_combine_norm scalar inj, hc_down_silu GB10 split_k=2) plus SM121 CuteSkinnyGemm plans for remaining small BF16 projections (1024,2048), (256,2048), (64,2048), (1,2048), dropping (2048,512). | W0 e2e/TPOT improves ~6-10% (eliminates cuBLASLt gemvx + splitKreduce overhead); W1/W2 do not regress; greedy replay passes within drift_tol=0.5. | vllm/models/qwen4_exp/nvidia/low_latency_gemm.py、vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py、vllm/models/qwen4_exp/nvidia/ops/hc.py | 拒收 | 正确性 | 1 条回放与基线实质分叉 | — |
| 2 | P1-gb10-lowm-fp8-moe | Replace DeepGEMM contiguous-padded MoE + ep_scatter/gather/silu_mul_quant glue with a 2-kernel fused Triton FP8 block-128x128 MoE on sm_121 for M <= 2 (decoding packed UE8M0 int32 weight scales directly in registers). | W0 decode MoE drops from ~7.21ms to ~4.39ms/tok (~-10% W0 e2e); W1 prefill and W2 (M=4) fall back to DeepGEMM with zero regression; exact bit-for-bit match vs dequantized FP32 reference. | vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py、vllm/model_executor/layers/fused_moe/experts/gb10_small_m_fp8_moe.py | 改善 | 主负载 | 端到端变为 0.92 倍（区间 0.92–0.93），守卫负载无退化 | -7.8%（-8.4% 到 -7.3%） |
| 3 | P2-gb10-two-stage-lmhead | Two-stage lossless lm_head (248320x2048) on sm_121 for M <= 8: offline symmetric group-64 int4 shadow copy (270MB) for coarse Pass 1 + top-512 exact original BF16 Pass 2 rescore. | lm_head drops from ~4.3ms to ~1.22ms at M=1 (3.5x faster, ~-11% W0 e2e) and ~2.19ms at M=4 (1.9x faster on W2); argmax exact and top-2 logprob error < 0.005. | vllm/models/qwen4_exp/nvidia/low_latency_gemm.py、vllm/models/qwen4_exp/nvidia/ops/two_stage_lm_head.py | 退化 | 守卫负载 | W2 的 ttft 变为 1.70 倍（区间 1.35–2.15） | -10.4%（-10.8% 到 -10.1%） |
| 4 | P2v2-gb10-two-stage-lmhead-prewarm | Two-stage lossless lm_head (248320x2048) on sm_121 for M <= 8 with M in (1,2,3,4,6,8) Triton kernel pre-warming inside prepare_lm_head_q4() to eliminate the W2 Wave-1 JIT compilation spike. | W0 e2e drops ~-10.4% (TPOT ~-10.8%), W1 e2e drops ~-4.9%, W2 TPOT drops ~-5.0% and W2 TTFT guard passes with zero JIT warning. | vllm/models/qwen4_exp/nvidia/low_latency_gemm.py、vllm/models/qwen4_exp/nvidia/ops/two_stage_lm_head.py | 改善 | 主负载 | 端到端变为 0.90 倍（区间 0.89–0.91），守卫负载无退化 | -10.1%（-10.8% 到 -9.3%） |
| 5 | P0clean-gb10-micro-wins | Three replay-verified micro-wins disjoint from low_latency_gemm.py: _skinny_gemm._PREFETCH_TILES 2->4, hc_combine_norm scalar inj load, and hc_down_silu GB10 split_k=2 for M=5..16. | W0 e2e/TPOT improves ~-1.8% to -2.5% with zero replay drift and zero guard regression. | vllm/model_executor/kernels/linear/cute_dsl/_skinny_gemm.py、vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py、vllm/models/qwen4_exp/nvidia/ops/hc.py | 拒收 | 正确性 | 1 条回放与基线实质分叉 | — |

每个候选的目录里有 `edit-changes.diff`（相对编辑起点）、`source-changes.diff`（相对基线）和 `result.json`。每一轮给 Agent 的任务书是 `agent-NN-brief.md`。

## 4　留一消融

从最佳版里单独回退每一处改动，在主负载上和最佳版比较。

| # | 改动 | 当初的结论 | 去掉后主负载端到端的变化（95% 区间） | 消融结论 |
|---|---|---|---|---|
| 2 | P1-gb10-lowm-fp8-moe | 改善 | +9.2%（+8.8% 到 +9.7%） | 有独立贡献 |
| 4 | P2v2-gb10-two-stage-lmhead-prewarm | 改善 | +11.9%（+10.7% 到 +13.0%） | 有独立贡献 |

## 5　时间账

| 环节 | 秒 | 占比 |
|---|---|---|
| 服务启动 | 11934.6 | 74% |
| 压测 | 3688.4 | 23% |
| 其他（git、统计、停服务） | 438.7 | 3% |
| 正确性检查 | 73.9 | 0% |
| Agent | 0.2 | 0% |

## 6　这个最小版没有做的

- L2 逐位置 logprob 对比（teacher forcing）和 L3 任务级精度评测
- 配置扫描基线（B1）、理论下界估算
- 经验库沉淀、跨任务学习曲线、面向 Agent 的已知答案任务集
- Agent 进程的独立用户隔离；Agent 不能自己跑剖析
- 吞吐只记录不参与判定；噪声只在基线版上标定一次；消融只看主负载
