#!/usr/bin/env python3
"""Noise-controlled interleaved A/B benchmark harness for Qwen3.8-Flash-Next Q4 on Metal (ds4)."""
import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

DS4_DIR = Path("/Users/enzo/Code/plank/refs/ds4")
MODEL = "/Users/enzo/.plank/models/Qwen3.8-Flash-Next-Q4.gguf"
TUNE_DIR = Path("/Users/enzo/Code/plank/qwen38-tune")
LEDGER = TUNE_DIR / "ledger.jsonl"

PROMPTS = [
    ("code_rbtree", "Write a complete, self-contained C99 implementation of a red-black tree with insert, search, and in-order traversal."),
    ("code_json", "Write a concise Rust recursive-descent JSON parser supporting objects, arrays, strings, numbers, booleans, and null."),
    ("code_sql", "Write a Python script using sqlite3 to create an event log table, insert 5 sample events, and query daily counts."),
    ("prose_os", "Explain how virtual memory, page tables, TLBs, and page faults work together in a modern 64-bit operating system."),
    ("prose_net", "Compare TCP congestion control algorithms: Reno, CUBIC, and BBR, focusing on how each reacts to packet loss and RTT."),
    ("reason_math", "Prove that there are infinitely many prime numbers of the form 4k + 3, explaining each step clearly."),
]


def gpu_util_pct():
    out = subprocess.check_output(["ioreg", "-l", "-w0"], text=True, errors="ignore")
    m = re.search(r'"Device Utilization %"=(\d+)', out)
    return int(m.group(1)) if m else 0


def wait_gpu_idle(max_util=12, timeout_s=30):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        u = gpu_util_pct()
        if u <= max_util:
            return u
        time.sleep(1.0)
    return gpu_util_pct()


def check_env():
    batt = subprocess.check_output(["pmset", "-g", "batt"], text=True)
    if "AC Power" not in batt:
        raise RuntimeError(f"Not on AC Power:\n{batt}")
    ps = subprocess.check_output(["ps", "aux"], text=True)
    for line in ps.splitlines():
        if any(k in line for k in ("ds4-bench", "ds4-server", "llama-server", "inkling")):
            if "bench.py" not in line and "grep" not in line:
                raise RuntimeError(f"Competing GPU process detected:\n{line}")
    wait_gpu_idle()


def run_ds4_bench(env_extra, gen_tokens=128):
    env = os.environ.copy()
    env.update(env_extra)
    cmd = [
        "./ds4-bench",
        "--model", MODEL,
        "--prompt-file", "speed-bench/promessi_sposi.txt",
        "--ctx-start", "2048",
        "--ctx-max", "8192",
        "--step-incr", "6144",
        "--gen-tokens", str(gen_tokens),
        "--teacher-forced-decode",
    ]
    t0 = time.monotonic()
    p = subprocess.run(cmd, cwd=DS4_DIR, env=env, capture_output=True, text=True, check=True)
    wall = time.monotonic() - t0
    out = p.stdout + "\n" + p.stderr
    m_res = re.search(r"residency requested in ([0-9.]+) ms", out)
    res_ms = float(m_res.group(1)) if m_res else None
    rows = {}
    for line in p.stdout.splitlines():
        parts = line.strip().split(",")
        if len(parts) == 9 and parts[0].isdigit():
            ctx = int(parts[0])
            rows[ctx] = {
                "prefill_tokens": int(parts[1]),
                "prefill_tps": float(parts[2]),
                "gen_tps": float(parts[4]),
                "gen_first_ms": float(parts[5]),
                "gen_steady_tps": float(parts[7]),
            }
    return {
        "residency_ms": res_ms,
        "wall_s": round(wall, 2),
        "p2048_tps": rows[2048]["prefill_tps"],
        "p6144_tps": rows[8192]["prefill_tps"],
        "d2048_tps": rows[2048]["gen_steady_tps"],
        "d8192_tps": rows[8192]["gen_steady_tps"],
    }


def run_one_mtp(prompt, env_extra, extra_flags=(), n_tokens=128):
    env = os.environ.copy()
    env.update(env_extra)
    cmd = [
        "./ds4",
        "--model", MODEL,
        "--ctx", "4096",
        "--temp", "0",
        "--nothink",
        "--mtp",
        "-n", str(n_tokens),
        *extra_flags,
        "-p", prompt,
    ]
    p = subprocess.run(cmd, cwd=DS4_DIR, env=env, capture_output=True, text=True, check=True)
    m = re.search(r"prefill:\s*([0-9.]+)\s*t/s,\s*generation:\s*([0-9.]+)\s*t/s", p.stderr)
    if not m:
        raise RuntimeError(f"Missing stats:\n{p.stderr[-400:]}")
    return float(m.group(2)), hashlib.sha256(p.stdout.encode("utf-8")).hexdigest()[:12]


def run_ab_bench(base_env, cand_env, cooldown=3.0):
    c1 = run_ds4_bench(base_env)
    time.sleep(cooldown)
    cand = run_ds4_bench(cand_env)
    time.sleep(cooldown)
    c2 = run_ds4_bench(base_env)
    ratios = {}
    for k in ("p2048_tps", "p6144_tps", "d2048_tps", "d8192_tps"):
        ctrl_avg = 0.5 * (c1[k] + c2[k])
        ratios[k] = round((cand[k] / ctrl_avg - 1.0) * 100.0, 2)
    return {"ctrl1": c1, "cand": cand, "ctrl2": c2, "delta_pct": ratios}


def run_ab_mtp(base_env, cand_env, base_flags=(), cand_flags=(), n_tokens=128, prompts=PROMPTS, cooldown=1.0):
    base_tps, cand_tps, ratios = [], [], []
    hash_match = True
    details = []
    for i, (name, prompt) in enumerate(prompts):
        # Alternate A,B vs B,A across prompts to cancel any drift
        if i % 2 == 0:
            tb, hb = run_one_mtp(prompt, base_env, base_flags, n_tokens)
            time.sleep(cooldown)
            tc, hc = run_one_mtp(prompt, cand_env, cand_flags, n_tokens)
        else:
            tc, hc = run_one_mtp(prompt, cand_env, cand_flags, n_tokens)
            time.sleep(cooldown)
            tb, hb = run_one_mtp(prompt, base_env, base_flags, n_tokens)
        time.sleep(cooldown)
        base_tps.append(tb)
        cand_tps.append(tc)
        ratios.append((tc / tb - 1.0) * 100.0)
        if hb != hc:
            hash_match = False
        details.append({"prompt": name, "base": tb, "cand": tc, "pct": round((tc / tb - 1.0) * 100.0, 2), "eq": hb == hc})
    return {
        "base_median_tps": round(statistics.median(base_tps), 2),
        "cand_median_tps": round(statistics.median(cand_tps), 2),
        "median_delta_pct": round(statistics.median(ratios), 2),
        "mean_delta_pct": round(statistics.mean(ratios), 2),
        "all_hashes_match": hash_match,
        "details": details,
    }


def parse_kv(items):
    d = {}
    for kv in items:
        k, v = kv.split("=", 1)
        d[k] = v
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--mode", choices=["ab-bench", "ab-mtp", "bench", "mtp"], required=True)
    ap.add_argument("--base-env", action="append", default=[])
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--cand-flag", action="append", default=[])
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    check_env()
    base_env = parse_kv(args.base_env)
    cand_env = dict(base_env)
    cand_env.update(parse_kv(args.env))

    rec = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "exp": args.exp,
        "base_env": base_env,
        "cand_env": cand_env,
        "cand_flags": args.cand_flag,
        "note": args.note,
    }
    if args.mode == "ab-bench":
        rec.update(run_ab_bench(base_env, cand_env))
    elif args.mode == "ab-mtp":
        rec.update(run_ab_mtp(base_env, cand_env, cand_flags=tuple(args.cand_flag)))
    elif args.mode == "bench":
        rec.update(run_ds4_bench(cand_env))
    elif args.mode == "mtp":
        # standalone mtp
        samples = []
        hashes = {}
        for name, prompt in PROMPTS:
            t, h = run_one_mtp(prompt, cand_env, tuple(args.cand_flag))
            samples.append(t)
            hashes[name] = h
            time.sleep(1.0)
        rec.update({
            "mtp_samples": [round(s, 2) for s in samples],
            "mtp_median_tps": round(statistics.median(samples), 2),
            "output_hashes": hashes,
        })

    with open(LEDGER, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
