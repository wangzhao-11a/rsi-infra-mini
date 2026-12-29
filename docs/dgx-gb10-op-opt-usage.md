# DGX Spark（GB10 / `sm_121`）Qwen4 算子级推理优化使用文档

本文说明如何在 NVIDIA DGX Spark（GB10，`sm_121`）上部署、验证和复现 `Qwen4-35B-A3B-FP8` 的算子级推理优化补丁（`531d592 + P1 + P2v2`），以及如何使用 `rsi-infra-mini` 复跑完整闭环、续跑新候选或做头对头对比。

| 平台 | 状态 | 说明 |
|---|---|---|
| NVIDIA DGX Spark（GB10 / `sm_121`） | ✅ 已验证 | `vllm/vllm-openai:qwen4` + `Qwen4-35B-A3B-FP8`（`P1+P2v3+P3`：W0 `−28.6%` / `22.79 ms/tok`，`HC8 +5.2%`，`HC16 +2.9%`，`HC32 +3.1%`） |
| 昇腾 Ascend 910B | 🟡 验证中 | CANN / `vllm-ascend` 算子级优化适配与实机验收进行中，暂未合入本补丁 |

---

## 1. 概述与架构说明

### 1.1 运行栈说明

本方案运行在原生 **`vllm serve`**（Docker 镜像 `vllm/vllm-openai:qwen4`，启用 `VLLM_USE_RUST_FRONTEND=1`）之上，通过 [`examples/vllm-dgx/serve-vllm.sh`](../examples/vllm-dgx/serve-vllm.sh) 在容器启动时将改动后的 Python 源码覆盖到 `/usr/local/lib/python3.14/dist-packages/vllm`；测量、逐 token 贪心回放验收、守卫校验和留一消融由 **`rsi-infra-mini`** 控制器编排。

> 注意：本方案**没有**使用 `RedRSI-Serve`，底层推理引擎就是镜像里的原生 vLLM。

### 1.2 两层补丁与改动文件

完整优化由两份依次叠加的补丁组成：

1. **基线加速补丁** [`docs/dgx-gb10-qwen4-final-20261219.diff`](dgx-gb10-qwen4-final-20261219.diff)（提交 `531d592e72bd`）
   - `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py`：为 `QWEN4_EXP_SM121_GEMM_PLANS` 补充 `H=2048` 实际运行时形状 `(12288, 2048)`（GDN `in_proj_qkvz`）、`(9856, 2048)`（QSA `qkv_proj`）、`(248320, 2048)`（`lm_head`），采用 GB10 上已验证稳定的 `outputs_per_block=1` + 低 `vector_width` 配置。
   - `vllm/models/qwen4_exp/nvidia/hyperconnection.py`：放宽 `GatedResidual` 小 M 分支条件，使 SM121/GB10（`(12, 1)`）命中 `hc_up_gate_mix_small_m`（长预填充 Triton 分支仍限定精确 SM90）。
2. **算子优化补丁（增量叠加在 `20261219.diff` 之上）**
   - 第一轮（`P1 + P2v2`，提交 `abe52d407600`）：[`docs/dgx-gb10-qwen4-op-opt-final-20261221.diff`](dgx-gb10-qwen4-op-opt-final-20261221.diff)
   - 第二轮（`P1 + P2v2 + P3`，提交 `1269afc2a4cd`）：[`docs/dgx-gb10-qwen4-op-opt-r2-final-20261222.diff`](dgx-gb10-qwen4-op-opt-r2-final-20261222.diff)（报告 [`docs/dgx-gb10-qwen4-op-opt-r2-report-20261222.md`](dgx-gb10-qwen4-op-opt-r2-report-20261222.md)）
   - **最新推荐：第三轮（`P1 + P2v3 + P3`，`M <= 32` 全并发翻正）**：[`docs/dgx-gb10-qwen4-op-opt-r3-final-20261224.diff`](dgx-gb10-qwen4-op-opt-r3-final-20261224.diff)
     - 将 `two_stage_lm_head.py` 的 `3 <= M <= 32` 升级为单次权重复用 Tensor-Core `tl.dot` 核（`BLOCK_M ∈ {16, 32}`，预热 `M ∈ {1,2,4,16,24,32}` 覆盖 `M % 16 == 0` 特化，零 JIT 告警），修复 `P2v2` 在 `c=8` 退化问题并将 `c=4/8/16/32` 全部翻正。
   - 在 `P1 + P2v2` 基础上新增 **`P3`**：
     - `vllm/models/qwen4_exp/nvidia/ops/gb10_tiny_bf16_gemv.py`（新增）：FP32 累加微型 Triton BF16 GEMV（`shared_expert_gate (1,2048)` + `GDN in_proj_ba (64,2048)`，`M <= 8`，加载期预热 `M ∈ {1,2,3,4,6,8}`）。
     - `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py`：补充 `shared_expert gate_up_proj (1024,2048)` 的 SM121 `CuteSkinnyGemm` plan（`opb=1, vw=2`，`M ∈ {1,2,4,6,8}`）。
   - 最新 r2 补丁叠加 `20261219.diff` 后共涉及 **6 个唯一文件**：`hyperconnection.py`、`low_latency_gemm.py`、`deep_gemm_moe.py`、`gb10_small_m_fp8_moe.py`、`two_stage_lm_head.py`、`gb10_tiny_bf16_gemv.py`。
   - **P1 低 M 融合 FP8 MoE**：
     - `vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py`
     - `vllm/model_executor/layers/fused_moe/experts/gb10_small_m_fp8_moe.py`（新增）
     - 触发条件：`get_device_capability() == (12, 1)` 且 `can_use_gb10_small_m_fp8_moe(...)` 为真，其中 **`GB10_SMALL_M_CUTOFF = 2`**（`0 < M <= 2`）、`float8_e4m3fn` 权重/激活、`int32` UE8M0 打包 scale、`K % 512 == 0`、`I % 512 == 0`、无 `expert_map` / `mxfp8` / `clamp_limit`、激活为 `SILU`、`alpha=1.0, beta=0.0`。
     - 原理：2 个融合 Triton kernel 直接在寄存器内解包 UE8M0 `int32` scale，绕开 DeepGEMM 的 128 行对齐 padding 以及 `ep_scatter` / `silu_mul_quant` / `ep_gather` 胶水开销；`M > 2` 或不满足布局时自动回退 DeepGEMM。
   - **P2v2 两阶段无损 `lm_head`**：
     - `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py`
     - `vllm/models/qwen4_exp/nvidia/ops/two_stage_lm_head.py`（新增）
     - 触发条件：`get_device_capability() == (12, 1)`、`bias is None`、未开 `VLLM_BATCH_INVARIANT`、`x.dim() == 2`、**`0 < x.shape[0] <= 8`**（`_MAX_M = 8`）、权重形状 **`(248320, 2048)`**、CUDA BF16。
     - 原理：在 `Qwen4ExpLowLatencyEmbeddingMethod.process_weights_after_loading()` 中离线打包对称无符号 nibble int4（`zp=8`，`_GROUP_SIZE = 64`）影子副本，额外占显存约 **270 MB**（`w_q4` `254.3 MB uint8` + `w_scale` `15.9 MB bf16`），并在 `prepare_lm_head_q4()` 中预先预热 `M in (1, 2, 3, 4, 6, 8)` 的 Triton kernel（加载期多约 **2.65 s**，消除推理期首波 JIT 尖峰）。推理时 Pass 1 扫描 int4 影子副本粗筛 `_NUM_CANDS = 512` 个候选词元，Pass 2 对 top-512 原始 BF16 行精确重算。

两份补丁合并后（`low_latency_gemm.py` 重叠），共涉及 **5 个唯一文件**：
`hyperconnection.py`、`low_latency_gemm.py`、`deep_gemm_moe.py`、`gb10_small_m_fp8_moe.py`、`two_stage_lm_head.py`。

### 1.3 实测收益基准（`runs/20261221-005550-run`）

完整实验报告见 [`docs/dgx-gb10-qwen4-op-opt-report-20261221.md`](dgx-gb10-qwen4-op-opt-report-20261221.md)。

| 负载 | 指标 | `531d592` 基线 | `P1 + P2v2` 最佳版 | 增量变化（95% CI） | 相对原始 vLLM 累计 |
|---|---|---|---|---|---|
| W0 主负载（700/128, c=1） | 端到端 | 3837.90 ms | **3164.54 ms** | **−17.5%（−17.8% ~ −17.3%）** | **−27.5%**（vs 4366.14 ms） |
| W0 主负载（700/128, c=1） | TPOT | 28.56 ms | **23.21 ms** | **−18.7%（−19.4% ~ −18.1%）** | **−28.8%**（vs 32.62 ms） |
| W0 主负载（700/128, c=1） | 吞吐 | 33 tok/s | **40 tok/s** | **+21.3%** | **+37.9%**（vs 29 tok/s） |
| W1 守卫（3000/16, c=1） | 端到端 | 1083.53 ms | **1005.04 ms** | **−7.2%（−8.7% ~ −5.8%）** | **−13.0%**（vs 1154.89 ms） |
| W2 守卫（150/256, c=4） | 端到端 | 10349.12 ms | **9919.06 ms** | **−4.2%（−7.0% ~ −1.2%）** | **−5.4%**（vs 10489.58 ms） |
| W3 留出（1500/64, c=2） | 端到端 | 2739.83 ms | **2346.86 ms** | **−14.3%（−14.9% ~ −13.8%）** | **−16.2%**（vs 2801.58 ms） |

**留一消融（在最佳版上单独回退）：**

| 回退项 | W0 端到端变化（95% CI） | 结论 |
|---|---|---|
| 去掉 P1 (`gb10_small_m_fp8_moe`) | **+9.2%（+8.8% ~ +9.7%）** | 有独立贡献 |
| 去掉 P2v2 (`two_stage_lm_head`) | **+11.9%（+10.7% ~ +13.0%）** | 有独立贡献 |

---

## 2. 硬件与环境前置条件

- **硬件**：NVIDIA DGX Spark（GB10，计算能力 `(12, 1)` / `sm_121`，121 GiB 统一内存）。
- **Docker 镜像**：`vllm/vllm-openai:qwen4`（Python 3.14、PyTorch 2.14+cu132、Triton 3.8）。
- **模型权重**：`/home/admin/models/Qwen4-35B-A3B-FP8`（可通过环境变量 `RSI_MODELS` 覆盖模型根目录）。
- **单 GPU 容器约束**：GB10 为 121 GiB 统一内存，**禁止同时运行两个 GPU 容器**（包括同时跑独立单测和 `vllm serve`）。启动前用 `docker ps` 确认无占用显存的容器。
- **昇腾 910B（🟡 验证中）**：CANN / `vllm-ascend` 路径仍在验证中；当前文档中的补丁与命令仅适用于 DGX Spark（GB10 / `sm_121`）。

---

## 3. 快速部署：直接启动优化版 `vllm serve`

适合只想直接把优化版推理服务跑起来的使用场景（无需启动 `rsi` 控制器）。

### 3.1 提取模板并叠加两份补丁

```bash
REPO=/home/admin/rsi-dgx/rsi-infra-mini   # 改成你的仓库路径
WORK=~/vllm-qwen4-opt

# 1. 从镜像里提取 vllm Python 源码模板到 examples/vllm-dgx/tpl/
bash "$REPO/examples/vllm-dgx/make-template.sh"

# 2. 复制模板到独立工作目录
rm -rf "$WORK" && cp -r "$REPO/examples/vllm-dgx/tpl" "$WORK"
cd "$WORK"

# 3. 依次应用两份补丁（务必用 git apply，不要用 patch -p1）
git apply --check "$REPO/docs/dgx-gb10-qwen4-final-20261219.diff"
git apply "$REPO/docs/dgx-gb10-qwen4-final-20261219.diff"

git apply --check "$REPO/docs/dgx-gb10-qwen4-op-opt-r3-final-20261224.diff"
git apply "$REPO/docs/dgx-gb10-qwen4-op-opt-r3-final-20261224.diff"
```

> **提示**：`docs/dgx-gb10-qwen4-final-20261219.diff` 文件末尾没有换行符（`(no newline at end of file)`），使用 GNU `patch -p1` 可能会在 hunk #2 报错；请统一使用 `git apply`。

### 3.2 启动服务并释放权重页缓存

在 `$WORK` 目录下调用 `serve-vllm.sh`（默认监听 `127.0.0.1:<端口>`、显存占比 `0.70`、模型名 `qwen4`）：

```bash
cd "$WORK"
# 如需自定义镜像或权重根目录，可前置环境变量：
#   RSI_VLLM_IMAGE=vllm/vllm-openai:qwen4 RSI_MODELS=/home/admin/models
nohup bash "$REPO/examples/vllm-dgx/serve-vllm.sh" 8000 > ~/vllm-qwen4-opt.log 2>&1 &
```

启动通常耗时 **220–240 秒**（权重加载 + JIT 编译 + CUDA 图捕获 + `P2v2` 预热约 2.65 s）。

等待就绪后，**建议立即丢掉权重文件的页缓存**，避免 36+ GiB 页缓存把其他进程挤入 swap：

```bash
# 确认服务就绪
curl -sf http://127.0.0.1:8000/health && echo "READY"

# 释放权重页缓存（不依赖 root，不影响已加载到 GPU 内存的服务）
python3 "$REPO/examples/vllm-dgx/drop-weights-cache.py" /home/admin/models/Qwen4-35B-A3B-FP8
```

> 如果需要**跨机器远程访问**服务，`serve-vllm.sh` 默认写死了 `--host 127.0.0.1`，请复制一份脚本或将其中 `--host 127.0.0.1` 改为 `--host 0.0.0.0`（或使用 SSH 端口转发）。

### 3.3 检查覆盖文件与冒烟测试

```bash
# 1. 应看到 "rsi: 覆盖了 6 个文件" 且无推理期 JIT 告警（若用第一轮 20261221.diff 则为 5 个文件）
grep -E "rsi: 覆盖了|jit_monitor" ~/vllm-qwen4-opt.log

# 2. 发送一条测试请求
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4",
    "messages": [{"role": "user", "content": "请用一句话解释什么是 KV 缓存。"}],
    "max_tokens": 64,
    "temperature": 0
  }' | python3 -m json.tool
```

正常停止服务（会释放统一内存）：

```bash
docker rm -f rsi-svc-8000
```

### 3.4 （可选）构建固化镜像，免去每次启动覆盖

如果需要把优化固化进一个独立 Docker 镜像，可以在 `$WORK` 下放一个 `Dockerfile`：

```dockerfile
FROM vllm/vllm-openai:qwen4
COPY vllm/models/qwen4_exp/nvidia/hyperconnection.py \
     /usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/hyperconnection.py
COPY vllm/models/qwen4_exp/nvidia/low_latency_gemm.py \
     /usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/low_latency_gemm.py
COPY vllm/models/qwen4_exp/nvidia/ops/two_stage_lm_head.py \
     /usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/two_stage_lm_head.py
COPY vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py \
     /usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py
COPY vllm/model_executor/layers/fused_moe/experts/gb10_small_m_fp8_moe.py \
     /usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/fused_moe/experts/gb10_small_m_fp8_moe.py
```

在 `$WORK` 目录执行 `docker build -t vllm-qwen4-gb10-opt:20261221 .` 即可直接以原生 `vllm serve` 命令启动（记得保持 `--gpu-memory-utilization 0.70 --disable-flashinfer-autotune --attention-config.indexer_kv_dtype fp8`）。

---

## 4. 独立算子单测与微基准验证

在 `spark-e692` 上，独立的算子级验证脚本位于 `/home/admin/rsi-dgx/op-opt/bench/`，无需启动完整 vLLM 服务即可在秒级内验证精度、边界守卫和首次延迟。

> **注意事项**：
> - 先停掉正在占 GPU 的 `vllm serve` 容器，避免并发占用统一内存。
> - 调用 `docker run` 执行脚本时请通过 `-v` 挂载 `.py` 文件，不要在 `docker run`（未加 `-i`）里用 heredoc 喂 `python3 -`，否则 stdin 会被吞掉。

```bash
# 验证 P1：相对反量化 FP32 参考的精度（cos=1.0000000, maxd=0.000000）、CUDA Graph 安全 replay 及 M=4 回退守卫
docker run --rm --gpus all --ipc=host \
  -v /home/admin/rsi-dgx/op-opt:/work \
  --entrypoint python3 vllm/vllm-openai:qwen4 \
  /work/bench/verify_p1.py

# 验证 P2v2：M in (1,2,3,4,6,8) 预热、推理期零 JIT 尖峰、argmax 50/50 及 top-2 logprob 误差（< 0.005）
docker run --rm --gpus all --ipc=host \
  -v /home/admin/rsi-dgx/op-opt:/work \
  --entrypoint python3 vllm/vllm-openai:qwen4 \
  /work/bench/verify_p2v2_and_p0clean.py
```

其他可参考微基准脚本（均在 `/home/admin/rsi-dgx/op-opt/bench/`）：`bench_p1_clean.py`、`bench_p2_lm_head.py`、`verify_p2.py`。

---

## 5. 使用 `rsi-infra-mini` 复现闭环、续跑与头对头对比

### 5.1 准备宿主机虚拟环境

```bash
cd /home/admin/rsi-dgx/rsi-infra-mini
python3 -m venv --system-site-packages ~/rsi-dgx/venv
~/rsi-dgx/venv/bin/pip install -r requirements.txt
source ~/rsi-dgx/venv/bin/activate
```

### 5.2 常用 CLI 命令

以下命令参数均以 [`rsi/cli.py`](../rsi/cli.py) 为准：

1. **仅做 A/A 标定（体检测量环境噪声）**

   ```bash
   python -m rsi aa --config examples/vllm-dgx/task.toml
   ```

2. **跑完整闭环（自动 Agent，如 Codex）**

   ```bash
   python -m rsi run --config examples/vllm-dgx/task.toml \
     --agent-cmd "bash $PWD/examples/vllm-dgx/agent-codex.sh"
   ```

3. **跑手工算子补丁队列（确定性验收模式）**

   如果需要用同一套 A/A + 64-token 贪心回放 + W0/W1/W2 守卫 + W3 留出 + 留一消融协议来验收手工编写的补丁队列，可把一个按顺序 `git apply` 补丁的脚本（例如 `spark-e692` 上 `/home/admin/rsi-dgx/op-opt/` 使用的 `apply_next_patch.py`）传给 `--agent-cmd`：

   ```bash
   python -m rsi run --config /path/to/task.toml \
     --max-candidates 5 \
     --agent-cmd "python3 /path/to/apply_next_patch.py"
   ```

4. **中断续跑 / 增量加测新候选（复用已有 A/A 标定，省约 80 分钟）**

   ```bash
   python -m rsi run --resume /path/to/runs/<RUN_DIR> \
     --max-candidates 6 \
     --time-budget 28800 \
     --agent-cmd "python3 /path/to/apply_next_patch.py"
   ```

5. **头对头对比两次运行各自的最佳版**

   ```bash
   python -m rsi h2h runs/<RUN_A> runs/<RUN_B> --labels baseline opt --rounds 6
   ```

### 5.3 后台运行与安全停止

完整闭环通常耗时数小时，建议后台运行并记录 PID：

```bash
nohup python -m rsi run --config examples/vllm-dgx/task.toml \
  --agent-cmd "..." > ~/rsi-run.log 2>&1 &
echo $! > ~/rsi-run.pid
```

- **停止必须用 `kill -TERM $(cat ~/rsi-run.pid)`**：后台进程继承了忽略 `SIGINT`，`kill -INT` 无效；也不要用 `pkill -f`，因为 `--agent-cmd` 参数里带脚本路径可能误伤。
- `SIGTERM` 不会走 Python 清理钩子，停完后务必手动清理服务容器：

  ```bash
  docker rm -f rsi-svc-<端口>
  ```

### 5.4 `task.toml` 关键配置说明

详见 [`examples/vllm-dgx/task.toml`](../examples/vllm-dgx/task.toml)：

| 参数 | 当前值 | 作用 |
|---|---|---|
| `share_starts` | `true` | 单次启动内依次测完所有负载，避免频繁 4 分钟重启 |
| `ready_cmd` | `drop-weights-cache.py ...` | 就绪后释放权重页缓存，防止统一内存换页抖动 |
| `mem_stall_max_ms` | `100` | 单组压测期间 PSI 内存卡顿超 100 ms 自动作废重测 |
| `start_retries` | `2` | 偶发启动 CUDA 异常时自动换端口重试 |
| `warmup` | `2` | 每个负载先丢弃 2 个请求，避开首请求冷抖动 |
| `replay_tokens` / `tie_eps` / `drift_tol` | `64` / `0.5` / `0.5` | 64-token 贪心回放门槛；允许批处理级正常数值 tie flip，拦截实质分叉 |

---

## 6. 常见踩坑、边界条件与设计决策

1. **硬件与形状硬守卫（非 GB10 / 非 Qwen4 自动回退）**
   - `P1` 硬检查 `get_device_capability() == (12, 1)`、`M <= 2` 及 UE8M0 `int32` scale 布局；`M >= 3`（如 W2 的 `M=4` 与 prefill）自动回退 DeepGEMM。
   - `P2v2` 硬检查 `get_device_capability() == (12, 1)`、权重形状 `(248320, 2048)` 且 `M <= 8`；更大 batch 或其他词表自动回退原路径。
   - 因此打在其它卡型（如 SM90/SM100）或其他模型上不会报错，但也不会触发本加速路径。

2. **推理期 Triton JIT 尖峰排查**
   - 初版 `P2`（未预热）在 W2 守卫上触发了 `TTFT 1.70×` 退化，日志出现 `WARNING [jit_monitor.py:143] Triton kernel JIT compilation during inference: _lm_head_q4_coarse_kernel`（首次 `M=4` 编译耗时落在 Wave 1）。
   - `P2v2` 在 `prepare_lm_head_q4()` 中预先预热 `M in (1, 2, 3, 4, 6, 8)` 后，警告彻底消失，W2 TTFT 恢复至 `0.96×`。
   - **经验**：新增任何按 `M` 特化的 Triton 算子时，务必在模型加载期预热所有常见 decode / 并发 batch size，并检查服务日志中的 `jit_monitor.py` 警告。

3. **统一内存换页与测量失真**
   - 保持 `--gpu-memory-utilization 0.70` 并执行 `drop-weights-cache.py`；若同机存在其他常驻服务（如 `openclaw`、`searxng` 等）导致可用内存吃紧，关注 `void.jsonl` 中的内存卡顿作废记录（`mem_stall_ms`）。

4. **为什么未合入 `P0` 和 `P0clean`**
   - 尝试过的 `_skinny_gemm._PREFETCH_TILES` 从 `2` 改为 `4`、`hc_combine_norm` 标量 `inj` 读取、`hc_down_silu` GB10 `split_k=2`（`P0` 与 `P0clean`）均在 64-token 贪心回放中出现 **`real=1`（实质分叉）**（`max_drift` 分别为 `0.331` 与 `0.443`），被裁判正常拒收，未进入最终补丁。
   - 后续继续挖潜时，不要盲目修改累加顺序或 `split_k` 切分参数而不经逐 token 回放验收。

5. **`20261219.diff` 末尾无换行符**
   - 必须使用 `git apply` 应用，避免 GNU `patch -p1` 报错。

6. **分支与远端存档位置**
   - 本地仓库分支：`feat/dgx-gb10-op-opt`（包含本使用文档、报告与两份 diff）。
   - `spark-e692` 实验目录：`/home/admin/rsi-dgx/op-opt/`（分支 `op-opt/p2-warmup-and-p0-clean`，含 `bench/` 单测脚本、`patches/` 单独补丁与 `runs/20261221-005550-run/` 完整结果）。
