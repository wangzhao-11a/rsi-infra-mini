"""L1 正确性闸门：固定提示词的贪心解码回放，和基线逐词元比较。"""
from __future__ import annotations

from .config import Config
from .loadgen import make_prompt, run_requests


def replay(port: int, cfg: Config) -> list[dict]:
    """回放不加盐的固定提示词，返回每条的词元序列和每个位置的前两名 logprob。"""
    prompts = cfg.replay_texts or [make_prompt("replay", 64, i, words=cfg.api == "openai")
                                   for i in range(cfg.replay_prompts)]
    recs, _ = run_requests(port, prompts, cfg.replay_tokens, keep_tokens=True, api=cfg.api_spec,
                           timeout=cfg.request_timeout_s)
    return [{"tokens": r["tokens"], "tops": r["tops"]} for r in recs]


def check(ref: list[dict], cand: list[dict], tie_eps: float, drift_tol: float) -> dict:
    """出现差异本身不算失败，要看首次分叉位置上基线前两名的 logprob 差。

    差值小于 tie_eps 是并列翻转，合法；否则是实质分叉。
    分叉之后两条序列不再可比，所以每条提示词只看到首次分叉为止。
    """
    identical = tie_flips = 0
    real: list[dict] = []
    drift = 0.0
    for i, (r, c) in enumerate(zip(ref, cand)):
        if len(r["tokens"]) != len(c["tokens"]):
            real.append({"prompt": i, "pos": None, "why": "输出长度不同"})
            continue
        for p, (rt, ct) in enumerate(zip(r["tokens"], c["tokens"])):
            if rt != ct:
                gap = r["tops"][p][0][1] - r["tops"][p][1][1]
                if gap < tie_eps:
                    tie_flips += 1
                else:
                    real.append({"prompt": i, "pos": p, "gap": gap})
                break
            drift = max(drift, abs(r["tops"][p][0][1] - c["tops"][p][0][1]))
        else:
            identical += 1
    return {
        "ok": not real and drift <= drift_tol,
        "identical": identical,
        "tie_flips": tie_flips,
        "real": real,
        "max_drift": drift,
    }
