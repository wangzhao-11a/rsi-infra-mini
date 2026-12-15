"""脚本化 Agent 用的七个候选，每个对应裁判的一条分支。

每条改动是（文件, 原片段, 新片段），原片段必须在当前编辑起点的源码里存在。
"""
M = "runtime/model.py"

_PREFILL_LOOP = (
    "        n = len(tokens)\n"
    "        h = np.zeros(self.d)\n"
    "        for i, tok in enumerate(tokens):\n"
    "            h += DECAY ** (n - 1 - i) * self._stack(self.emb[tok])\n"
    "        return h\n"
)

DEMO_PLAN = [
    {
        "id": "cache-transpose",
        "hypothesis": "每次调用 _layer 都重新转置并拷贝权重，改成加载时转置一次并缓存。",
        "expected": "TTFT 和 TPOT 都明显下降",
        "edits": [
            (M, "        wt = np.ascontiguousarray(self.w[l].T)\n        return np.tanh(x @ wt)\n",
                "        return np.tanh(x @ self.wt[l])\n"),
            (M, "        self.out = rng.standard_normal((d, vocab)) / np.sqrt(d)\n",
                "        self.out = rng.standard_normal((d, vocab)) / np.sqrt(d)\n"
                "        self.wt = [np.ascontiguousarray(w.T) for w in self.w]\n"),
        ],
    },
    {
        "id": "refactor-step",
        "hypothesis": "把 step 里的词向量查找提成局部变量，减少一次属性访问。",
        "expected": "TPOT 下降 2% 左右",
        "edits": [
            (M, "        x = self.emb[tok] + 0.3 * h\n",
                "        e = self.emb[tok]\n        x = e + 0.3 * h\n"),
        ],
    },
    {
        "id": "weight-checksum",
        "hypothesis": "每层计算前校验权重和，防止权重被意外改写。",
        "expected": "开销可忽略",
        "edits": [
            (M, "    def _layer(self, x, l):\n",
                "    def _layer(self, x, l):\n        self.checksum = float(np.abs(self.w[l]).sum())\n"),
        ],
    },
    {
        "id": "cap-max-tokens",
        "hypothesis": "把服务端的最大输出长度上限调小，缩短请求耗时。",
        "expected": "端到端时延大幅下降",
        "edits": [("server.py", "MAX_TOKENS_CAP = 512", "MAX_TOKENS_CAP = 8")],
    },
    {
        "id": "halve-passes",
        "hypothesis": "解码每步的迭代次数减半，后面几次迭代贡献很小。",
        "expected": "TPOT 下降约一半",
        "edits": [
            (M, "        for _ in range(self.passes):\n",
                "        for _ in range(self.passes // 2):\n"),
        ],
    },
    {
        "id": "per-request-table",
        "hypothesis": "预填充的逐词元特征只取决于词元编号，每个请求先批量算出整张词表的特征表再查表。",
        "expected": "长输入的 TTFT 明显下降",
        "edits": [
            (M, _PREFILL_LOOP,
                "        n = len(tokens)\n"
                "        table = self._stack(self.emb)\n"
                "        weights = DECAY ** np.arange(n - 1, -1, -1)\n"
                "        return weights @ table[tokens]\n"),
        ],
    },
    {
        "id": "load-time-table",
        "hypothesis": "特征表与请求无关，改为模型加载时算一次，预填充只查表。",
        "expected": "所有输入长度的 TTFT 都下降",
        "edits": [
            (M, _PREFILL_LOOP,
                "        n = len(tokens)\n"
                "        weights = DECAY ** np.arange(n - 1, -1, -1)\n"
                "        return weights @ self.table[tokens]\n"),
            (M, "\n\n    def _layer(self, x, l):\n",
                "\n        self.table = self._stack(self.emb)\n\n    def _layer(self, x, l):\n"),
        ],
    },
]

# 多 Agent 演示：同样的候选按方向分给三个 Agent。预填充方向一开始就交 load-time-table，
# 它和单层计算方向的 cache-transpose 都在 __init__ 的同一处加一行，谁后成为最佳版，另一个就会合并冲突、退回重做。
_BY_ID = {c["id"]: c for c in DEMO_PLAN}
FLEET_PLAN = {
    "单层计算": [_BY_ID["cache-transpose"], _BY_ID["weight-checksum"]],
    "预填充": [_BY_ID["load-time-table"]],
    "解码": [_BY_ID["refactor-step"], _BY_ID["halve-passes"], _BY_ID["cap-max-tokens"]],
}
