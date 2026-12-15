"""玩具推理引擎的运行时。这是 Agent 被授权修改的唯一目录。

模型本身没有意义，只是一段确定性的 numpy 计算，里面故意留了几处低效写法，
让"分析 → 改源码 → 实测 → 选版"的闭环有真实的东西可以优化。
"""
import numpy as np

DECAY = 0.97


class ToyModel:
    def __init__(self, seed=0, d=192, layers=4, passes=4, vocab=256):
        rng = np.random.default_rng(seed)
        self.d, self.layers, self.passes, self.vocab = d, layers, passes, vocab
        self.emb = rng.standard_normal((vocab, d)) * 0.5
        self.w = [rng.standard_normal((d, d)) * (1.2 / np.sqrt(d)) for _ in range(layers)]
        self.out = rng.standard_normal((d, vocab)) / np.sqrt(d)

    def _layer(self, x, l):
        wt = np.ascontiguousarray(self.w[l].T)
        return np.tanh(x @ wt)

    def _stack(self, x):
        for l in range(self.layers):
            x = self._layer(x, l)
        return x

    def prefill(self, tokens):
        n = len(tokens)
        h = np.zeros(self.d)
        for i, tok in enumerate(tokens):
            h += DECAY ** (n - 1 - i) * self._stack(self.emb[tok])
        return h

    def step(self, h, tok):
        x = self.emb[tok] + 0.3 * h
        for _ in range(self.passes):
            x = self._stack(x)
        h = 0.6 * h + 0.4 * x
        logits = h @ self.out
        logits = logits - logits.max()
        logp = logits - np.log(np.exp(logits).sum())
        return h, logp
