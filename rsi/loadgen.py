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
# 真实分词器下的提示词用常见英文单词拼，每个词大约一个词元，提示词长度就近似等于词数
WORDS = ("the of and to in is that for it as was with on be by this are from at or an but not which have "
         "system model data value time result process request server memory token batch layer cache").split()


class InvalidMeasurement(RuntimeError):
    """这一组测量不能用：请求失败、超时、响应格式不对，或者输出词元数与请求不符。"""


def make_prompt(workload: str, prompt_len: int, index: int, salt: str = "", words: bool = False) -> str:
    """同一负载、同一序号的正文固定；开头的随机盐每轮不同，长度分布不变。

    words：用单词拼，给真实分词器用。盐放在最前面，前缀缓存就命中不了。"""
    rng = random.Random(f"{workload}:{index}")
    if words:
        body = " ".join(rng.choices(WORDS, k=prompt_len))
        return f"{salt} {body}" if salt else body
    body = "".join(rng.choices(ALPHABET, k=prompt_len))
    k = min(len(salt), prompt_len // 2)
    return salt[:k] + body[k:]


def make_salt(rng: random.Random) -> str:
    return "".join(rng.choices(ALPHABET, k=8))


def _body(api: dict | None, prompt: str, max_tokens: int, keep_tokens: bool) -> dict:
    if not api:
        return {"prompt": prompt, "max_tokens": max_tokens, "stream": True}
    # OpenAI 兼容接口（vLLM、SGLang）：贪心解码，忽略结束符保证输出正好 max_tokens 个词元
    body = {"model": api["model"], "prompt": prompt, "max_tokens": max_tokens, "stream": True,
            "temperature": 0, "ignore_eos": True, "stream_options": {"include_usage": True}}
    if keep_tokens:
        body.update(logprobs=2, return_tokens_as_token_ids=True)
    return body


def _tid(t):
    return int(t.split(":", 1)[1]) if isinstance(t, str) and t.startswith("token_id:") else t


def consume(api: dict | None, obj: dict, tokens: list, tops: list) -> int:
    """处理流里的一个数据块，返回这个块带来了几个词元。

    玩具引擎每块一个词元，带词元编号和前两名 logprob。OpenAI 接口的词元编号只在要了 logprobs 时才有，
    压测时不要（会拖慢服务），所以只记有没有新内容，词元数最后看 usage。"""
    if not api:
        choice = obj["choices"][0]
        tokens.append(choice["token_id"])
        tops.append(choice["top_logprobs"])
        return 1
    got = 0
    for ch in obj.get("choices") or []:
        lp = ch.get("logprobs") or {}
        ids = lp.get("tokens") or []
        tokens += [_tid(t) for t in ids]
        tops += [sorted(([_tid(k), v] for k, v in d.items()), key=lambda kv: -kv[1])
                 for d in lp.get("top_logprobs") or []]
        got += len(ids) or bool(ch.get("text"))
    return got


async def _request(session, url, prompt, max_tokens, keep_tokens, api=None):
    t0 = perf_counter()
    t_first = t_last = None
    tokens, tops, usage, seen = [], [], None, 0
    async with session.post(url, json=_body(api, prompt, max_tokens, keep_tokens)) as r:
        r.raise_for_status()
        async for raw in r.content:
            line = raw.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            if not obj.get("choices"):
                continue
            if consume(api, obj, tokens, tops):
                seen += 1
                t_last = perf_counter()
                if t_first is None:
                    t_first = t_last
    t_end = perf_counter()
    n = len(tokens) if not api else (usage["completion_tokens"] if usage else (len(tokens) or seen))
    rec = {
        "ttft": (t_first - t0) if t_first is not None else float("nan"),
        "tpot": (t_last - t_first) / (n - 1) if n > 1 and t_first is not None else 0.0,
        "e2e": t_end - t0,
        "n_out": n,
        "usage_out": usage["completion_tokens"] if usage else -1,
    }
    if keep_tokens:
        rec["tokens"], rec["tops"] = tokens, tops
    return rec


async def _run(port, prompts, max_tokens, concurrency, warmup, keep_tokens, api, timeout,
               arrival="constant", request_rate=None):
    if arrival == "poisson" and not request_rate:
        raise ValueError("poisson arrival requires request_rate")
    url = f"http://127.0.0.1:{port}/v1/completions"
    sem = asyncio.Semaphore(concurrency)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout)) as session:
        for p in warmup:
            await _request(session, url, p, max_tokens, False, api)

        async def one(p, delay):
            # 到达节拍和并发上限分开：先按 Poisson 的时刻表等待，再抢并发名额。
            if delay > 0:
                await asyncio.sleep(delay)
            async with sem:
                return await _request(session, url, p, max_tokens, keep_tokens, api)

        t0 = perf_counter()
        rng = random.Random(20261219)
        target = 0.0
        jobs = []
        for p in prompts:
            delay = 0.0
            if arrival == "poisson":
                target += rng.expovariate(request_rate)
                delay = max(0.0, target - (perf_counter() - t0))
            jobs.append(one(p, delay))
        recs = await asyncio.gather(*jobs)
        return list(recs), perf_counter() - t0


def run_requests(port, prompts, max_tokens, concurrency=1, warmup=(), keep_tokens=False, api=None,
                 timeout=REQUEST_TIMEOUT_S, arrival="constant", request_rate=None):
    """返回（逐请求记录, 墙钟秒数）。预热请求不计入记录。api 为 None 是玩具引擎的格式，
    否则是 OpenAI 兼容接口，{"model": 请求里的模型名}。

    候选把服务改坏时，请求会中途断开、超时或者返回残缺的数据。这些都归成 InvalidMeasurement，
    由裁判按"拒收"处理，不能让它把裁判自己带崩。
    """
    try:
        return asyncio.run(_run(port, prompts, max_tokens, concurrency, list(warmup), keep_tokens, api, timeout,
                                arrival, request_rate))
    except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, LookupError, TypeError) as ex:
        raise InvalidMeasurement(f"请求失败：{type(ex).__name__} {ex}".strip()) from None
