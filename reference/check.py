"""Validate and summarize the predeclared 15-block experiment."""
import argparse
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean, median, stdev

from capture import (ARGS, BLOCKS, CELLS, COMMIT, FIXTURES, FLAGS, HERE, MODEL,
                     MODEL_SHA, RESULTS, SEEDS, frozen_digest, protocol_matches, schedule, sha)

T95 = 2.1447866879  # t(0.975, 14) for the fixed 15-block design
FLOOR = 0.90
SETTINGS = dict(
    build_commit=COMMIT[:7], build_number=1, cpu_info="Apple M4", gpu_info="", backends="CPU",
    model_filename=str(MODEL), model_type="qwen3 0.6B Q8_0", model_size=633495552,
    model_n_params=596049920, n_batch=2048, n_ubatch=512, cpu_mask="0x0", cpu_strict=False,
    poll=50, type_k="f16", type_v="f16", n_gpu_layers=0, n_cpu_moe=0, split_mode="layer",
    main_gpu=0, no_kv_offload=False, flash_attn=0, devices="auto", tensor_split="0.00",
    tensor_buft_overrides="none", load_mode="auto", lazy_mode="auto", embeddings=False,
    no_op_offload=0, no_host=False, repack=True, fit_target=0, fit_min_ctx=0,
    n_prompt=0, n_gen=128, stddev_ns=0, stddev_ts=0.0,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def expect(record, **fields):
    for key, value in fields.items():
        require(type(record[key]) is type(value) and record[key] == value, f"unexpected {key}")


def snapshot_time(snapshot):
    for key in ("source", "thermal"):
        require(isinstance(snapshot[key], str) and snapshot[key], f"missing {key}")
    require(isinstance(snapshot["modes"], list) and snapshot["modes"], "missing power settings")
    return datetime.fromisoformat(snapshot["time"])


def duration(row, depth, threads):
    expect(row, **SETTINGS, n_depth=depth, n_threads=threads)
    for key in ("samples_ns", "samples_ts"):
        require(isinstance(row[key], list) and len(row[key]) == 1, f"expected one {key} sample")
    ns, = row["samples_ns"]
    speed, = row["samples_ts"]
    require(type(ns) is int and ns > 0, "invalid nanoseconds")
    expect(row, avg_ns=ns)
    # The JSON printer rounds samples_ts to six significant digits.
    for rate, tolerance in [(speed, 6e-6), (row["avg_ts"], 6e-7)]:
        require(type(rate) in (int, float) and math.isclose(rate, 128e9 / ns, rel_tol=tolerance),
                "inconsistent rate")
    return ns / 1e9


def read_session(path, role, baseline=None):
    lines = path.read_text().splitlines()
    require(len(lines) == 2 + BLOCKS * len(CELLS), f"{path}: incomplete or extra records")
    header, *entries, footer = map(json.loads, lines)
    expect(header, role=role, seed=SEEDS[role], baseline=baseline, fixtures=FIXTURES)
    require(protocol_matches(header["protocol"], sha(HERE / "PROTOCOL.md")), "unexpected protocol")
    require(re.fullmatch("[0-9a-f]{64}", header["binary"]), "invalid binary hash")
    require(isinstance(header["python"], str) and header["python"], "missing Python version")
    env = header["environment"]
    expect(env, commit=COMMIT, model_sha256=MODEL_SHA, args=ARGS, flags=FLAGS,
           build_script_sha256=sha(HERE / "build.sh"))
    for key in ("hardware", "macos", "compiler", "cmake", "ninja"):
        require(isinstance(env[key], str) and env[key], f"missing {key}")
    require("Apple M4" in env["hardware"] and env["native"] and
            all("-mcpu=" in s for s in env["native"]), "unexpected hardware or flags")

    previous = snapshot_time(header["start"])
    times = {cell: [] for cell in CELLS}
    for entry, (block, pos, depth, threads) in zip(entries, schedule(role)):
        try:
            expect(entry, block=block, position=pos)
            row = entry["row"]
            seconds = duration(row, depth, threads)
            start = datetime.fromisoformat(entry["start"])
            end = datetime.fromisoformat(entry["end"])
            # llama-bench timestamps its test at whole-second precision.
            stamp = datetime.strptime(row["test_time"], "%Y-%m-%dT%H:%M:%S%z")
            require(previous <= start and start.replace(microsecond=0) <= stamp <= end
                    and (end - start).total_seconds() >= seconds, "inconsistent times")
            previous = end
            times[depth, threads].append(seconds)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path} block {block} position {pos}: {exc}") from exc
    end = snapshot_time(footer["end"])
    require(previous <= end, "invalid session end")
    return times, header, footer["end"]


def cv(values):
    return stdev(values) / mean(values)


def throughput(seconds):
    rates = [128 / d for d in seconds]
    center = mean(seconds)
    half = T95 * stdev(seconds) / math.sqrt(len(seconds))
    return (128 / center, 128 / (center + half),
            128 / (center - half) if center > half else math.inf,
            median(rates), stdev(rates), cv(rates))


def speedup(one, four):
    require(len(one) == len(four), "unpaired speedup")
    logs = [math.log(x / y) for x, y in zip(one, four)]
    center = mean(logs)
    half = T95 * stdev(logs) / math.sqrt(len(logs))
    return math.exp(center), math.exp(center - half), math.exp(center + half)


def compare(base, verification):
    ratio = mean(base) / mean(verification)
    se = math.sqrt(cv(base)**2 / len(base) + cv(verification)**2 / len(verification))
    factor = math.exp(T95 * se)
    low, high = ratio / factor, ratio * factor
    verdict = "pass" if low > FLOOR else "regression" if high < FLOOR else "inconclusive"
    return ratio, low, high, verdict


def report(times, header, end):
    print(f"\n{header['role']}   {BLOCKS} blocks   {header['start']['time']} to {end['time']}")
    for field in ("source", "modes", "thermal"):
        print(field, header["start"][field])
        if end[field] != header["start"][field]:
            print("changed at end", end[field])
    print("depth threads   tok/s     95% CI       median     SD     CV")
    for (depth, threads), samples in times.items():
        rate, low, high, med, sd, variation = throughput(samples)
        print(f"{depth:5} {threads:7} {rate:7.2f} [{low:6.2f}, {high:6.2f}]"
              f" {med:7.2f} {sd:6.2f} {variation:6.2%}")
    for depth in (128, 2048):
        ratio, low, high = speedup(times[depth, 1], times[depth, 4])
        print(f"{depth:5} paired 4/1 speedup {ratio:.3f}x [{low:.3f}, {high:.3f}]")


def evaluate(base, verification):
    print("\ndepth threads   verification / baseline [95% CI]   verdict")
    results = []
    for depth, threads in CELLS:
        ratio, low, high, verdict = compare(base[depth, threads], verification[depth, threads])
        results.append(verdict)
        print(f"{depth:5} {threads:7}   {ratio:.4f} [{low:.4f}, {high:.4f}]   {verdict}")
    overall = "regression" if "regression" in results else (
        "inconclusive" if "inconclusive" in results else "pass")
    print("Overall", overall)
    return {"pass": 0, "regression": 1, "inconclusive": 2}[overall]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--baseline", type=Path, help="summarize a new baseline only")
    group.add_argument("--verification", type=Path, help="compare a fresh session to the frozen baseline")
    args = parser.parse_args()
    for name, expected in FIXTURES.items():
        require(sha(RESULTS / name) == expected, f"damaged fixture {name}")
    path = args.baseline or RESULTS / "baseline.jsonl"
    base, header, end = read_session(path, "baseline")
    report(base, header, end)
    if args.baseline:
        return 0
    digest = frozen_digest()
    candidate = args.verification or RESULTS / "verification.jsonl"
    samples, other, finish = read_session(candidate, "verification", digest)
    require(snapshot_time(end) < snapshot_time(other["start"]), "sessions overlap")
    require(header["environment"] == other["environment"], "environment mismatch")
    if header["binary"] != other["binary"]:
        print("Warning: different binary hashes with matching recorded build settings")
    report(samples, other, finish)
    return evaluate(base, samples)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
        print(f"Invalid experiment: {error}", file=sys.stderr)
        sys.exit(3)
