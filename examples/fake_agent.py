"""外部 Agent 的最小示例，演示 --agent-cmd 的约定。

裁判在引擎工作区目录里运行这条命令，约定只有三条：
  1. 读环境变量 RSI_BRIEF 指向的任务书（给模型看的文字），或者 RSI_CONTEXT 指向的 JSON（给程序看的）：
     当前轮次、最佳版、编辑起点、允许修改的路径、台账位置；
  2. 直接改工作区里的文件；
  3. 可选：把假设卡写到 RSI_CARD 指向的路径。
命令没有留下任何改动时，闭环结束。

这个示例在第 1 轮缓存转置后的权重，之后不再改动。
真实使用时把它换成 codex exec 之类的命令；claude 命令行已经内置，用 --agent claude。
"""
import json
import os
from pathlib import Path

ctx = json.loads(Path(os.environ["RSI_CONTEXT"]).read_text(encoding="utf-8"))

if ctx["round"] == 1:
    path = Path("runtime/model.py")
    src = path.read_bytes().decode("utf-8")
    src = src.replace(
        "        wt = np.ascontiguousarray(self.w[l].T)\n        return np.tanh(x @ wt)\n",
        "        return np.tanh(x @ self.wt[l])\n",
    ).replace(
        "        self.out = rng.standard_normal((d, vocab)) / np.sqrt(d)\n",
        "        self.out = rng.standard_normal((d, vocab)) / np.sqrt(d)\n"
        "        self.wt = [np.ascontiguousarray(w.T) for w in self.w]\n",
    )
    path.write_bytes(src.encode("utf-8"))
    card = {
        "id": "cache-transpose",
        "hypothesis": "每次调用 _layer 都重新转置并拷贝权重，改成加载时转置一次并缓存。",
        "expected": "TTFT 和 TPOT 都明显下降",
    }
    Path(os.environ["RSI_CARD"]).write_text(json.dumps(card, ensure_ascii=False), encoding="utf-8")
