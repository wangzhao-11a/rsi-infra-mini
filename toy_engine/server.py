"""玩具推理服务：OpenAI 风格的流式 /v1/completions。

这个文件不在 Agent 的授权修改范围内，改它的候选会在提交时被拒收。
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

import numpy as np
from aiohttp import web

sys.path.insert(0, str(Path(__file__).parent))
from runtime.model import ToyModel  # noqa: E402

MAX_TOKENS_CAP = 512


async def health(request):
    return web.json_response({"status": "ok"})


async def completions(request):
    body = await request.json()
    model = request.app["model"]
    tokens = list(body["prompt"].encode("utf-8"))  # 一个字节算一个词元
    max_tokens = min(int(body.get("max_tokens", 16)), MAX_TOKENS_CAP)

    resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await resp.prepare(request)
    h = model.prefill(tokens)
    tok = tokens[-1]
    for _ in range(max_tokens):
        h, logp = model.step(h, tok)
        top = np.argsort(logp)[-2:][::-1]
        tok = int(top[0])
        chunk = {"choices": [{"token_id": tok, "top_logprobs": [[int(i), float(logp[i])] for i in top]}]}
        await resp.write(f"data: {json.dumps(chunk)}\n\n".encode())
        # 计算是同步的，会占住事件循环。让出两次，这个词元才会在算下一个之前真正发出去。
        await asyncio.sleep(0)
        await asyncio.sleep(0)
    usage ={"usage": {"prompt_tokens": len(tokens), "completion_tokens": max_tokens}}
    await resp.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())
    await resp.write_eof()
    return resp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    args = ap.parse_args()
    app = web.Application()
    app["model"] = ToyModel()
    app.router.add_get("/health", health)
    app.router.add_post("/v1/completions", completions)
    web.run_app(app, host="127.0.0.1", port=args.port, print=None, access_log=None)


if __name__ == "__main__":
    main()
