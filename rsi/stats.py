"""判定用的统计：配对比值的置信区间、三态结论、A/A 容差。"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats as sps

METRICS = ("ttft", "tpot", "e2e")  # 都是越小越好


@dataclass
class CI:
    ratio: float  # B / A 的几何均值
    lo: float
    hi: float
    n: int

    def as_dict(self) -> dict:
        return asdict(self)


def ratio_ci(a: list[float], b: list[float], level: float = 0.95) -> CI:
    """第 i 轮的 A、B 配成一对，对 log(B/A) 做 t 区间。

    轮数只有个位数时 bootstrap 的区间偏窄，t 区间更保守，所以这里用 t。
    """
    logs = np.log(np.asarray(b, dtype=float) / np.asarray(a, dtype=float))
    k = len(logs)
    mean = float(logs.mean())
    if k < 2:
        return CI(float(np.exp(mean)), 0.0, float("inf"), k)
    half = float(sps.t.ppf(0.5 + level / 2, k - 1) * logs.std(ddof=1) / np.sqrt(k))
    return CI(float(np.exp(mean)), float(np.exp(mean - half)), float(np.exp(mean + half)), k)


def cis_from_rounds(rounds: list[dict]) -> dict[str, CI]:
    return {m: ratio_ci([r["a"][m] for r in rounds], [r["b"][m] for r in rounds]) for m in METRICS}


def judge(cis: dict[str, CI], tol: dict[str, float], targets: list[str]) -> str:
    """improve / regress / insufficient。

    任一指标的区间整体高于 1 + 容差，判退化；
    否则至少一个目标指标的区间整体低于 1 − 容差，判改善；其余算证据不足。
    """
    if any(ci.lo > 1 + tol[m] for m, ci in cis.items()):
        return "regress"
    if any(cis[m].hi < 1 - tol[m] for m in targets):
        return "improve"
    return "insufficient"


def noise_from_aa(round_ratios: list[float]) -> float:
    """A/A 各轮 log(B/A) 的均方根。同版本的真值是 0，所以不减均值。"""
    logs = np.log(np.asarray(round_ratios, dtype=float))
    return float(np.sqrt(np.mean(logs ** 2)))


def tolerance(rms: float, n_obs: int, rounds: int, floor: float, level: float = 0.95) -> float:
    """同版本做一次 rounds 轮的比较，比值偏离 1 的 95% 范围，不低于 floor。

    用全部 A/A 轮合并估计每轮的噪声，再按轮数折算。比"每次比较取一个比值再求 P95"多用三倍的数据；
    后者在只有几次比较时实际取的是最大值，系统性偏小。轮数加多，容差随之收窄。
    """
    half = sps.t.ppf(0.5 + level / 2, n_obs) * rms / np.sqrt(rounds)
    return float(max(np.expm1(half), floor))
