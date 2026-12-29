# RSI-Infra-Mini 实验报告

- 时间：2026-12-22 15:07，总耗时 20512 秒
- 基线提交 `871d3f0bca9d`，最佳版提交 `1269afc2a4cd`
- 目标指标：端到端；允许修改的路径：vllm/
- 候选 8 个，其中成为最佳版的 3 个；闭环结束的原因：已到候选上限 8 个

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
| W0（主） | TTFT | 218.58 | 216.17 | -1.1% | -4.9% 到 +2.9% |
| W0（主） | TPOT | 28.50 | 22.89 | -19.7% | -20.6% 到 -18.7% |
| W0（主） | 端到端 | 3837.83 | 3123.74 | -18.6% | -19.5% 到 -17.7% |
| W0（主） | 吞吐（词元/秒） | 33 | 41 | +22.9% | — |
| W1（守卫） | TTFT | 656.86 | 650.05 | -1.0% | -3.6% 到 +1.5% |
| W1（守卫） | TPOT | 28.69 | 22.93 | -20.1% | -20.9% 到 -19.2% |
| W1（守卫） | 端到端 | 1087.22 | 994.02 | -8.6% | -10.2% 到 -6.9% |
| W1（守卫） | 吞吐（词元/秒） | 15 | 16 | +9.4% | — |
| W2（守卫） | TTFT | 272.12 | 263.83 | -3.0% | -20.0% 到 +17.5% |
| W2（守卫） | TPOT | 39.75 | 37.95 | -4.5% | -7.6% 到 -1.3% |
| W2（守卫） | 端到端 | 10408.97 | 9940.23 | -4.5% | -7.5% 到 -1.4% |
| W2（守卫） | 吞吐（词元/秒） | 98 | 103 | +4.7% | — |
| W3（留出） | TTFT | 560.12 | 549.59 | -1.9% | -3.7% 到 -0.0% |
| W3（留出） | TPOT | 34.60 | 28.27 | -18.3% | -20.8% 到 -15.7% |
| W3（留出） | 端到端 | 2740.16 | 2330.79 | -14.9% | -17.4% 到 -12.5% |
| W3（留出） | 吞吐（词元/秒） | 47 | 55 | +17.6% | — |

### 2.1　分位数与 goodput

分位数把多轮里的逐请求记录合并后计算，不是各轮均值的分位数。goodput 不参与判定，用来补充检查平均提速是否以一部分请求超过 SLA 为代价。

| 负载 | 指标 | 基线 p50 | 最佳版 p50 | 基线 p95 | 最佳版 p95 | 基线 p99 | 最佳版 p99 |
|---|---|---|---|---|---|---|---|
| W0（主） | TTFT | 217.30 | 216.93 | 232.88 | 236.99 | 257.38 | 268.15 |
| W0（主） | TPOT | 28.51 | 22.91 | 28.59 | 23.04 | 28.62 | 23.06 |
| W0（主） | 端到端 | 3832.11 | 3118.88 | 3858.00 | 3148.42 | 3884.61 | 3166.38 |
| W1（守卫） | TTFT | 657.72 | 649.84 | 668.84 | 661.27 | 669.75 | 663.07 |
| W1（守卫） | TPOT | 28.88 | 23.05 | 29.08 | 23.37 | 29.08 | 23.39 |
| W1（守卫） | 端到端 | 1087.15 | 994.60 | 1097.42 | 1002.09 | 1103.78 | 1004.22 |
| W2（守卫） | TTFT | 309.97 | 297.58 | 339.77 | 334.23 | 339.91 | 335.31 |
| W2（守卫） | TPOT | 39.92 | 37.79 | 40.46 | 39.08 | 40.53 | 39.54 |
| W2（守卫） | 端到端 | 10472.29 | 9869.31 | 10503.41 | 10290.02 | 10511.22 | 10290.25 |
| W3（留出） | TTFT | 560.10 | 545.77 | 662.94 | 650.77 | 663.32 | 651.96 |
| W3（留出） | TPOT | 34.49 | 28.26 | 36.48 | 30.06 | 36.51 | 30.27 |
| W3（留出） | 端到端 | 2752.47 | 2328.15 | 2779.59 | 2369.34 | 2792.40 | 2384.97 |

goodput = 满足 SLA 的请求的输出词元吞吐（tok/s），括号里是达标请求占比。

| 负载 | SLA | 基线 goodput（达标率） | 最佳版 goodput（达标率） | 比值 |
|---|---|---|---|---|
| W0（主） | TTFT≤250ms、TPOT≤35ms、端到端≤4500ms | 31.5（94.4%） | 38.7（94.4%） | 1.229 |
| W1（守卫） | TTFT≤700ms、TPOT≤35ms、端到端≤1200ms | 14.7（100.0%） | 16.1（100.0%） | 1.094 |
| W2（守卫） | TTFT≤300ms、TPOT≤45ms、端到端≤11000ms | 32.8（33.3%） | 60.1（58.3%） | 1.833 |
| W3（留出） | TTFT≤600ms、TPOT≤38ms、端到端≤2900ms | 23.3（50.0%） | 27.4（50.0%） | 1.176 |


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
| 6 | P3-gb10-gateup-and-tiny-gemv | Combine L1-verified FP32-accum tiny Triton BF16 GEMV for shared_expert_gate (1,2048) + in_proj_ba (64,2048) (pre-warmed M in 1,2,3,4,6,8) with cold-L2 verified SM121 CuteSkinnyGemm plan (opb=1, vw=2) for shared_expert gate_up_proj (1024,2048), dropping risky shared_down. | shared_gate_up 27.71->16.64us (252 GB/s, -0.44ms/tok), shared_gate 5.55->1.06us (eliminates 40 splitKreduce launches, -0.18ms/tok), in_proj_ba 4.0-4.4x at M=2/4; total ~-0.63ms/tok raw W0 (-2.0% to -2.7% W0/W2). | vllm/models/qwen4_exp/nvidia/low_latency_gemm.py、vllm/models/qwen4_exp/nvidia/ops/gb10_tiny_bf16_gemv.py | 改善 | 主负载 | 端到端变为 0.99 倍（区间 0.98–0.99），守卫负载无退化 | -1.5%（-1.8% 到 -1.2%） |
| 7 | P5f-gb10-fp8-moe-k512-cs | Upgrade GB10 low-M FP8 MoE (M<=2) to K=512 2-pass .cs streaming Triton kernels preserving all P1 invariants (int64 e_id, e<0 CUDA Graph dummy guard, real (E,N,K//512) UE8M0 scale indexing). | Real-layout cold-L2 verified 109.98->107.16us/layer at M=1 (228.8->234.8 GB/s, -0.113ms/tok) and exact parity at M=2; cos>=0.9999998 vs original P1. | vllm/model_executor/layers/fused_moe/experts/gb10_small_m_fp8_moe.py | 拒收 | 正确性 | 1 条回放与基线实质分叉 | — |
| 8 | P3r-gb10-router-skinny-plan | Isolated SM121 CuteSkinnyGemm plan (opb=1, vw=2) for MoE router gate (256,2048) across M in (1,2,4,6,8). | router 6.19->4.47us at M=1 (-0.07ms/tok) and 14.75->4.48us at M=2 (-0.41ms/tok on W3 holdout); isolated so any L1 drift rejects cleanly. | vllm/models/qwen4_exp/nvidia/low_latency_gemm.py | 拒收 | 正确性 | 1 条回放与基线实质分叉 | — |

每个候选的目录里有 `edit-changes.diff`（相对编辑起点）、`source-changes.diff`（相对基线）和 `result.json`。每一轮给 Agent 的任务书是 `agent-NN-brief.md`。

## 4　留一消融

从最佳版里单独回退每一处改动，在主负载上和最佳版比较。

| # | 改动 | 当初的结论 | 去掉后主负载端到端的变化（95% 区间） | 消融结论 |
|---|---|---|---|---|
| 2 | P1-gb10-lowm-fp8-moe | 改善 | +10.0%（+8.9% 到 +11.2%） | 有独立贡献 |
| 4 | P2v2-gb10-two-stage-lmhead-prewarm | 改善 | +12.6%（+12.2% 到 +13.0%） | 有独立贡献 |
| 6 | P3-gb10-gateup-and-tiny-gemv | 改善 | +1.1%（+0.3% 到 +1.9%） | 测不出差异，可以考虑去掉 |

## 5　时间账

| 环节 | 秒 | 占比 |
|---|---|---|
| 服务启动 | 15365.2 | 75% |
| 压测 | 4487.8 | 22% |
| 其他（git、统计、停服务） | 556.3 | 3% |
| 正确性检查 | 102.8 | 1% |
| Agent | 0.3 | 0% |

## 6　这个最小版没有做的

- L2 逐位置 logprob 对比（teacher forcing）和 L3 任务级精度评测
- 配置扫描基线（B1）、理论下界估算
- 经验库沉淀、跨任务学习曲线、面向 Agent 的已知答案任务集
- Agent 进程的独立用户隔离；Agent 不能自己跑剖析
- 吞吐只记录不参与判定；噪声只在基线版上标定一次；消融只看主负载
