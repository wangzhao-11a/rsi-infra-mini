"""压测客户端：asyncio 加 aiohttp 的流式请求，逐请求记录 TTFT、TPOT 和端到端时延。"""
from __future__ import annotations

import asyncio
import json
import random
import string
from time import perf_counter

import aiohttp

ALPHABET = string.ascii_lowercase + " "
REQUEST_TIMEOUT_S = 60


class InvalidMeasurement(RuntimeError):
    """这一组测量不能用：请求失败、超时、响应格式不对，或者输出词元数与请求不符。"""


def make_prompt(workload: str, prompt_len: int, index: int, salt: str = "") -> str:
    """同一负载、同一序号的正文固定；开头的随机盐每轮不同，长度分布不变。"""
    rng = random.Random(f"{workload}:{index}")
    body = "".join(rng.choices(ALPHABET, k=prompt_len))
    k = min(len(salt), prompt_len // 2)
    return salt[:k] + body[k:]


def make_salt(rng: random.Random) -> str:
    return "".join(rng.choices(ALPHABET, k=8))


async def _request(session, url, prompt, max_tokens, keep_tokens):
    t0 = perf_counter()
    t_first = t_last = None
    tokens, tops, usage = [], [], None
    async with session.post(url, json={"prompt": prompt, "max_tokens": max_tokens, "stream": True}) as r:
        r.raise_for_status()
        async for raw in r.content:
            line = raw.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            obj = json.loads(data)
            if "usage" in obj:
                usage = obj["usage"]
                continue
            t_last = perf_counter()
            if t_first is None:
                t_first = t_last
            choice = obj["choices"][0]
            tokens.append(choice["token_id"])
            tops.append(choice["top_logprobs"])
    t_end = perf_counter()
    n = len(tokens)
    rec = {
        "ttft": (t_first - t0) if n else float("nan"),
        "tpot": (t_last - t_first) / (n - 1) if n > 1 else 0.0,
        "e2e": t_end - t0,
        "n_out": n,
        "usage_out": usage["completion_tokens"] if usage else -1,
    }
    if keep_tokens:
        rec["tokens"], rec["tops"] = tokens, tops
    return rec


async def _run(port, prompts, max_tokens, concurrency, warmup, keep_tokens):
    url = f"http://127.0.0.1:{port}/v1/completions"
    sem = asyncio.Semaphore(concurrency)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_S)) as session:
        for p in warmup:
            await _request(session, url, p, max_tokens, False)

        async def one(p):
            async with sem:
                return await _request(session, url, p, max_tokens, keep_tokens)

        t0 = perf_counter()
        recs = await asyncio.gather(*(one(p) for p in prompts))
        return list(recs), perf_counter() - t0


def run_requests(port, prompts, max_tokens, concurrency=1, warmup=(), keep_tokens=False):
    """返回（逐请求记录, 墙钟秒数）。预热请求不计入记录。

    候选把服务改坏时，请求会中途断开、超时或者返回残缺的数据。这些都归成 InvalidMeasurement，
    由裁判按"拒收"处理，不能让它把裁判自己带崩。
    """
    try:
        return asyncio.run(_run(port, prompts, max_tokens, concurrency, list(warmup), keep_tokens))
    except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, LookupError, TypeError) as ex:
        raise InvalidMeasurement(f"请求失败：{type(ex).__name__} {ex}".strip()) from None
