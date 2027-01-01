"""Measure time to first token for the segment path against the text path.

Starts its own sidecar on a free port, runs the measurement over HTTP and
stops it. Run from runtime/:

    .venv/bin/python bench/ttft.py [--sizes 20,200] [--runs 3] [--json out.json]

For each context size it reports, as measured inside the sidecar:

  warm   generate by key with every segment already held
  cold   load every stored segment over HTTP, then generate by key
  text   generate from the record texts (the baseline)

and the bytes per token a segment takes on the wire.
"""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import os
import secrets
import socket
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engram_runtime import wire  # noqa: E402

NAMES = ["Asha", "Ravi", "Meera", "Kabir", "Farah", "Dev", "Nila", "Omar", "Tara", "Vikram",
         "Leela", "Arjun", "Sana", "Imran", "Gita", "Rohan", "Zoya", "Manu", "Priya", "Yusuf"]
SURNAMES = ["Rao", "Shah", "Iyer", "Khan", "Das", "Nair", "Bose", "Jain", "Sen", "Gill"]


def records(n: int) -> list[str]:
    out = []
    for i in range(n):
        name = f"{NAMES[i % len(NAMES)]} {SURNAMES[(i // len(NAMES)) % len(SURNAMES)]}"
        out.append(f"Record {i + 1}: {name}'s account limit is {1000 + 37 * i} rupees.")
    return out


class Client:
    def __init__(self, port: int, token: str):
        self.port = port
        self.auth = "Bearer " + token

    def call(self, method, path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=3600)
        try:
            t = time.perf_counter_ns()
            headers = {"Authorization": self.auth}
            if method == "POST":
                headers["Content-Type"] = (
                    "application/vnd.engram.load" if path == "/v1/load" else "application/json")
            conn.request(method, path, body=body, headers=headers)
            resp = conn.getresponse()
            data = resp.read()
            wall = time.perf_counter_ns() - t
        finally:
            conn.close()
        if resp.status != 200:
            raise RuntimeError(f"{path}: {resp.status} {data[:300]!r}")
        return data, wall

    def json(self, path, obj):
        data, wall = self.call("POST", path, json.dumps(obj))
        return json.loads(data), wall


def start_sidecar():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    token = secrets.token_hex(24)  # for this run only
    env = dict(os.environ, ENGRAM_PORT=str(port), HF_HUB_OFFLINE="1",
               ENGRAM_SIDECAR_TOKEN=token)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    proc = subprocess.Popen([sys.executable, "-m", "engram_runtime"], cwd=root, env=env,
                            stdout=subprocess.DEVNULL)
    client = Client(port, token)
    for _ in range(1200):
        if proc.poll() is not None:
            raise RuntimeError("sidecar exited before it was ready")
        try:
            client.call("GET", "/healthz")
            return proc, client
        except OSError:
            time.sleep(0.25)
    proc.terminate()
    raise RuntimeError("sidecar did not come up")


def ms(ns: float) -> float:
    return round(ns / 1e6, 1)


def measure(client: Client, fp: dict, n: int, runs: int, text_runs: int) -> dict:
    recs = records(n)
    target = n // 2
    name = recs[target].split(": ")[1].split("'s")[0]
    want = str(1000 + 37 * target)
    query = f"What is {name}'s account limit? Answer with the number only."

    def key(tag, i):
        return {"id": base64.b64encode(f"{tag}-{n}-{i}".encode()).decode(), "seq": 1,
                "fingerprint": fp["key"]}

    # build: encode every record once, keep the frames as the stored copies
    frames, encode_ns = [], 0
    warm_keys = [key("warm", i) for i in range(n)]
    for k, r in zip(warm_keys, recs):
        frame, wall = client.call("POST", "/v1/encode", json.dumps({"key": k, "text": r}))
        frames.append(frame)
        encode_ns += wall
    tokens = sum(int.from_bytes(f[20:24], "little") for f in frames)
    f32_bytes = sum(len(f) for f in frames)

    def gen(**ctx):
        out, wall = client.json("/v1/generate", {"query": query, "max_tokens": 12, **ctx})
        out["wall_ns"] = wall
        return out

    gen(segments=warm_keys[:1])  # first call after load pays one-time costs
    warm = [gen(segments=warm_keys) for _ in range(runs)]

    def cold(dtype):
        res = []
        for run in range(runs):
            keys = [key(f"cold-{dtype}-{run}", i) for i in range(n)]
            load_ns = sent = 0
            for k, f in zip(keys, frames):
                if dtype == wire.DTYPE_F16:
                    seg, _ = wire.decode_segment(
                        f, 0, wire.Shape(fp["layers"], fp["kv_heads"], fp["head_dim"]), 1 << 20)
                    f = wire.encode_segment(seg, wire.DTYPE_F16)
                body = wire.encode_load({"key": k}, f)
                _, wall = client.call("POST", "/v1/load", body)
                load_ns += wall
                sent += len(f)
            g = gen(segments=keys)
            res.append({"load_ns": load_ns, "gen": g, "bytes": sent})
        return res

    cold32 = cold(wire.DTYPE_F32)
    cold16 = cold(wire.DTYPE_F16)
    text = [gen(texts=recs) for _ in range(text_runs)]

    med = lambda xs: statistics.median(xs)  # noqa: E731
    row = {
        "records": n,
        "record_tokens": tokens,
        "context_tokens": warm[0]["context_tokens"],
        "encode_all_ms": ms(encode_ns),
        "warm_first_token_ms": ms(med([w["first_token_ns"] for w in warm])),
        "warm_compose_ms": ms(med([w["compose_ns"] for w in warm])),
        "warm_total_ms": ms(med([w["total_ns"] for w in warm])),
        "cold_load_ms": ms(med([c["load_ns"] for c in cold32])),
        "cold_first_token_ms": ms(med([c["load_ns"] + c["gen"]["first_token_ns"] for c in cold32])),
        "cold_f16_load_ms": ms(med([c["load_ns"] for c in cold16])),
        "cold_f16_first_token_ms": ms(
            med([c["load_ns"] + c["gen"]["first_token_ns"] for c in cold16])),
        "text_first_token_ms": ms(med([t["first_token_ns"] for t in text])),
        "text_total_ms": ms(med([t["total_ns"] for t in text])),
        "bytes_f32": f32_bytes,
        "bytes_f16": cold16[0]["bytes"],
        "bytes_per_token_f32": round(f32_bytes / tokens),
        "bytes_per_token_f16": round(cold16[0]["bytes"] / tokens),
        "text_bytes": sum(len(r.encode()) + 1 for r in recs),
        "want": want,
        "answer_warm": warm[0]["text"],
        "answer_cold": cold32[0]["gen"]["text"],
        "answer_cold_f16": cold16[0]["gen"]["text"],
        "answer_text": text[0]["text"],
    }
    row["warm_speedup"] = round(row["text_first_token_ms"] / row["warm_first_token_ms"], 2)
    row["cold_speedup"] = round(row["text_first_token_ms"] / row["cold_first_token_ms"], 2)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="20,200")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--text-runs", type=int, default=2)
    ap.add_argument("--json")
    args = ap.parse_args()

    proc, client = start_sidecar()
    try:
        fp = json.loads(client.call("GET", "/v1/fingerprint")[0])
        rows = [measure(client, fp, int(n), args.runs, args.text_runs)
                for n in args.sizes.split(",")]
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
    print(f"model {fp['model']} @ {fp['revision'][:12]}  dtype {fp['dtype']}")
    for r in rows:
        print()
        for k, v in r.items():
            print(f"  {k:26} {v}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"fingerprint": fp, "rows": rows}, f, indent=2)


if __name__ == "__main__":
    main()
