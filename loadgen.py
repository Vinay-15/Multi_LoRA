"""Send realistic traffic to the server and measure what users would feel.

  python loadgen.py bench --model $MODEL_DIR      latency as the request rate rises, static and continuous
  python loadgen.py demo  --model $MODEL_DIR      five requests, with a timeline of who starts and finishes when

Requests go out at random (Poisson) times fixed in advance, whether or not earlier ones have finished.
Latency counts from the time a request SHOULD have gone out.
"""
import argparse
import asyncio
import json
import os
import random
import statistics as st
import subprocess
import sys
import time
import urllib.request

import aiohttp

from train import read_jsonl

# share of traffic, adapter, data file, most new tokens
MIX = [(0.3, "intent", "intent", 24), (0.3, "sql", "sql", 128), (0.3, "summary", "summary", 128),
       (0.1, "base", "summary", 256)]           # the long ones: the base model writes a story
STORY = "Continue this conversation as a long, detailed story.\n\n"


def make_trace(rate, seconds, seed, data):
    """The same seed always gives the same requests at the same times."""
    rng = random.Random(f"{rate}-{seed}")
    rows = {name: read_jsonl(f"{data}/{name}/eval.jsonl") for name in ("intent", "sql", "summary")}
    t, trace = rng.expovariate(rate), []
    while t < seconds:
        _, adapter, source, max_new = rng.choices(MIX, [m[0] for m in MIX])[0]
        prompt = rng.choice(rows[source])["prompt"]
        if adapter == "base":
            prompt = STORY + prompt.split("\n\n", 1)[-1]
        trace.append({"t": t, "adapter": adapter, "prompt": prompt, "max_new": max_new})
        t += rng.expovariate(rate)              # Poisson traffic: random gaps, 1 / rate on average
    return trace


async def send(session, url, item, start):
    due = start + item["t"]
    await asyncio.sleep(max(0, due - time.perf_counter()))
    rec = {"adapter": item["adapter"], "due": item["t"], "late_ms": 1000 * (time.perf_counter() - due), "times": []}
    body = {k: item[k] for k in ("adapter", "prompt", "max_new")}
    async with session.post(url + "/generate", json=body) as resp:
        if resp.status != 200:
            rec["error"] = await resp.text()
            return rec
        async for line in resp.content:
            msg = json.loads(line)
            if "token" in msg:
                rec["times"].append(time.perf_counter() - start)
            else:
                rec["text"], rec["end"] = msg["text"], time.perf_counter() - start
    return rec


async def replay(url, trace, seconds, drain):
    """Returns the finished records and how many were still unfinished when the last request arrived."""
    limits = aiohttp.ClientTimeout(total=None)
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), timeout=limits) as session:
        start = time.perf_counter() + 0.1
        tasks = [asyncio.create_task(send(session, url, item, start)) for item in trace]
        await asyncio.sleep(max(0, start + seconds - time.perf_counter()))
        unfinished = sum(not t.done() for t in tasks)
        done, late = await asyncio.wait(tasks, timeout=drain)
        for t in late:
            t.cancel()
        await asyncio.gather(*late, return_exceptions=True)
    return [t.result() for t in done], unfinished


def get(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read())


class Server:
    """Starts server.py, waits until it is ready, and stops it at the end."""

    def __init__(self, a, mode):
        self.url = f"http://127.0.0.1:{a.port}"
        self.cmd = [sys.executable, "server.py", "--model", a.model, "--mode", mode, "--port", str(a.port),
                    "--rows", str(a.rows), "--device", a.device]

    def __enter__(self):
        self.proc = subprocess.Popen(self.cmd)
        for _ in range(600):
            if self.proc.poll() is not None:
                raise SystemExit("server.py stopped while starting; its error is printed above")
            try:
                get(self.url + "/health")
                return self.url
            except OSError:
                time.sleep(0.5)
        self.proc.kill()
        raise SystemExit("server.py was not ready after 5 minutes")

    def __exit__(self, *_):
        self.proc.terminate()
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def wait_idle(url):
    while not get(url + "/health")["idle"]:
        time.sleep(0.1)


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q / 100 * len(values)))]


def summarize(recs, unfinished, seconds, rows):
    ok = [r for r in recs if r["times"]]
    ttft = [1000 * (r["times"][0] - r["due"]) for r in ok]
    tpot = [1000 * (r["times"][-1] - r["times"][0]) / (len(r["times"]) - 1) for r in ok if len(r["times"]) > 1]
    total = [r["end"] - r["due"] for r in ok]
    out = {"n": len(recs), "errors": sum("error" in r for r in recs), "unfinished": unfinished,
           # A whole extra batch still queueing at the end means the queue was growing
           "overloaded": unfinished > 2 * rows,
           "tokens_per_s": sum(t < seconds for r in ok for t in r["times"]) / seconds,
           "sender_late_ms_p99": pct([r["late_ms"] for r in recs], 99)}
    for name, values in [("ttft_ms", ttft), ("tpot_ms", tpot), ("total_s", total)]:
        for q in (50, 95):
            out[f"{name}_p{q}"] = pct(values, q)
    return out, {"ttft_ms": ttft, "tpot_ms": tpot, "total_s": total}


def bench(a):
    print(f"{a.seconds:.0f} s of traffic per run, {a.seeds} runs per rate. Medians of the runs.\n"
          f"p99 pools the runs, and shows only with 1,000 requests or more.")
    for mode in a.modes:
        res = {"args": vars(a), "mode": mode, "runs": [], "table": []}
        print(f"\n===== {mode} batching, {a.rows} rows")
        print("  req/s  tokens/s |  TTFT ms: p50    p95    p99 |  TPOT ms: p50   p95 |  total s: p50   p95   p99 "
              "| step ms  rows busy")
        with Server(a, mode) as url:
            for rate in a.rates:
                runs, pool = [], {"ttft_ms": [], "total_s": []}
                for seed in range(a.seeds):
                    trace = make_trace(rate, a.seconds, seed, a.data)
                    get(url + "/stats")                                     # reset
                    recs, unfinished = asyncio.run(replay(url, trace, a.seconds, a.drain))
                    run, raw = summarize(recs, unfinished, a.seconds, a.rows)
                    wait_idle(url)
                    runs.append({"rate": rate, "seed": seed, **run, "engine": get(url + "/stats")})
                    for k in pool:
                        pool[k] += raw[k]
                med = lambda k: st.median(r[k] for r in runs)
                p99 = {k: pct(v, 99) if len(v) >= 1000 else None for k, v in pool.items()}
                over = sum(r["overloaded"] for r in runs) * 2 > len(runs)
                dec = [r["engine"]["decode"] for r in runs]
                row = {"rate": rate, "overloaded": over, "p99": p99, "tokens_per_s": med("tokens_per_s"),
                       "step_ms": st.median(d["median_ms"] for d in dec),
                       "rows_busy": st.median(d["average_requests"] for d in dec),
                       **{k: med(k) for k in runs[0] if k.endswith(("_p50", "_p95"))}}
                res["runs"] += runs
                res["table"].append(row)
                f = lambda v, w, d=0: f"{v:{w}.{d}f}" if v is not None else " " * (w - 1) + "-"
                print(f"  {rate:5g} {row['tokens_per_s']:9.0f} | {f(row['ttft_ms_p50'], 13)} "
                      f"{f(row['ttft_ms_p95'], 6)} {f(p99['ttft_ms'], 6)} | {f(row['tpot_ms_p50'], 13, 1)} "
                      f"{f(row['tpot_ms_p95'], 5, 1)} | {f(row['total_s_p50'], 13, 2)} {f(row['total_s_p95'], 5, 2)} "
                      f"{f(p99['total_s'], 5, 2)} | {row['step_ms']:7.1f} {row['rows_busy']:10.1f}"
                      + ("   OVERLOADED" if over else ""), flush=True)
                bad = sum(r["errors"] for r in runs)
                late = max(r["sender_late_ms_p99"] for r in runs)
                if bad:
                    print(f"         {bad} requests were refused")
                if late > 20:
                    print(f"         careful: the load generator itself ran up to {late:.0f} ms late")
                if over:
                    print("         The queue kept growing, so its latency only reflects the length of the run. "
                          "Higher rates skipped.")
                    break
        os.makedirs("results", exist_ok=True)
        with open(f"results/phase4_{mode}.json", "w") as out:
            json.dump(res, out, indent=2)
        print(f"  Saved results/phase4_{mode}.json")


def demo(a):
    """A long request first, then short ones. With 2 rows, someone has to wait."""
    rows = {n: read_jsonl(f"{a.data}/{n}/eval.jsonl")[0]["prompt"] for n in ("intent", "sql", "summary")}
    trace = [{"t": 0.0, "adapter": "base", "prompt": STORY + rows["summary"].split("\n\n", 1)[-1], "max_new": 100}]
    trace += [{"t": 0.1 * i, "adapter": n, "prompt": rows[n], "max_new": 128}
              for i, n in enumerate(("sql", "intent", "sql", "intent"), 1)]
    a.rows = 2
    for mode in a.modes:
        with Server(a, mode) as url:
            recs, _ = asyncio.run(replay(url, trace, 1, 120))
        print(f"\n===== {mode} batching with only 2 rows (seconds)")
        print("  request   arrives   first token   finished   tokens   answer")
        for r in sorted(recs, key=lambda r: r["due"]):
            first = f"{r['times'][0]:11.2f}" if r["times"] else " " * 10 + "-"
            print(f"  {r['adapter']:8s} {r['due']:8.2f} {first} {r['end']:12.2f} {len(r['times']):8d}   {r['text'][:60]!r}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["bench", "demo"])
    p.add_argument("--model", required=True)
    p.add_argument("--modes", nargs="+", default=["static", "continuous"])
    p.add_argument("--rates", type=float, nargs="+", default=[2, 4, 8, 12, 16, 20, 24, 28])
    p.add_argument("--seconds", type=float, default=40)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--drain", type=float, default=30, help="how long to wait for stragglers")
    p.add_argument("--rows", type=int, default=32)
    p.add_argument("--data", default="data")
    p.add_argument("--port", type=int, default=random.randint(20000, 40000))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    bench(a) if a.what == "bench" else demo(a)
