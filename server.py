"""A streaming HTTP server around the engine. One process: the engine runs in its own thread.

  POST /generate  {"prompt": "...", "adapter": "sql", "max_new": 128}
                  answers with one JSON line per token, then {"done": true, "text": "..."}
  GET  /health    what is loaded, and whether the engine is idle
  GET  /stats     how long the engine's steps took since the last call
"""
import argparse
import asyncio
import json
import statistics as st
import threading
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request as HttpRequest
from fastapi.responses import JSONResponse, StreamingResponse
from transformers import AutoTokenizer

from engine import Engine, Request
from model import load_model
from multi import MultiLoRA
from train import prompt_ids

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--adapters", nargs="+", default=["adapters/intent", "adapters/sql", "adapters/summary"])
p.add_argument("--mode", choices=["continuous", "static"], default="continuous")
p.add_argument("--rows", type=int, default=32)
p.add_argument("--max-len", type=int, default=2048)
p.add_argument("--port", type=int, default=8100)
p.add_argument("--device", default="cuda")
a = p.parse_args()

tok = AutoTokenizer.from_pretrained(a.model)
model = load_model(a.model, a.device)
lora = MultiLoRA(model, slots=len(a.adapters), max_rank=16)
slot_of = {"base": 0}
for i, path in enumerate(a.adapters, 1):
    lora.load(i, path)
    slot_of[path.rstrip("/").split("/")[-1]] = i
stop = {tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")}
engine = Engine(model, lora, a.rows, a.max_len, stop, static=a.mode == "static")

for i in range(a.rows):                             # warm-up: the first GPU calls are always slow
    engine.submit(Request([1] * 100, i % (len(a.adapters) + 1), 4))
while engine.busy():
    engine.step()
engine.log.clear()

work = threading.Event()                            # set when there may be something to do
failed = []


def engine_loop(loop):
    def deliver(events):                            # runs in the web server's thread
        for req, token, finished in events:
            req.queue.put_nowait((token, finished))
    try:
        while True:
            if engine.busy():
                events = engine.step()
                if events:
                    loop.call_soon_threadsafe(deliver, events)      # one wake-up per step, not per token
            else:
                work.wait(timeout=1)
                work.clear()
    except Exception as e:                          # e.g. out of GPU memory: report it instead of hanging
        failed.append(repr(e))
        raise


@asynccontextmanager
async def lifespan(app):
    threading.Thread(target=engine_loop, args=(asyncio.get_running_loop(),), daemon=True).start()
    yield


app = FastAPI(lifespan=lifespan)


@app.post("/generate")
async def generate(http: HttpRequest):
    body = await http.json()
    if body.get("adapter", "base") not in slot_of:
        return JSONResponse({"error": f"unknown adapter, have {list(slot_of)}"}, 404)
    req = Request(prompt_ids(tok, body["prompt"]), slot_of[body.get("adapter", "base")], body.get("max_new", 256))
    req.queue = asyncio.Queue()
    try:
        engine.submit(req)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, 400)
    work.set()

    async def stream():
        try:
            finished = False
            while not finished:
                token, finished = await req.queue.get()
                if token is not None:
                    yield json.dumps({"token": token}) + "\n"
            yield json.dumps({"done": True, "text": tok.decode(req.out)}) + "\n"
        finally:
            req.cancelled = True                    # if the user hung up, the engine frees the row
    return StreamingResponse(stream(), media_type="application/x-ndjson")


@app.get("/health")
async def health():
    if failed:
        return JSONResponse({"error": failed[0]}, 500)
    return {"mode": a.mode, "rows": a.rows, "adapters": list(slot_of), "idle": not engine.busy()}


@app.get("/stats")
async def stats():
    log, engine.log = engine.log, []
    out = {}
    for kind in ("join", "decode"):
        ms = [m for k, m, _ in log if k == kind]
        n = [c for k, _, c in log if k == kind]
        out[kind] = {"count": len(ms), "median_ms": st.median(ms), "max_ms": max(ms),
                     "total_ms": sum(ms), "average_requests": st.mean(n)} if ms else None
    return out


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")
