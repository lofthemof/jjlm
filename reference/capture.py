"""One append-only session. Run via capture.sh from the project root."""
import hashlib
import json
import platform
import random
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
BUILD = Path(".reference/build")
MODEL = Path(".reference/Qwen3-0.6B-Q8_0.gguf")
COMMIT = "26c4f74c721af944961d61e71f27a9ad41021027"
MODEL_SHA = "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"
FIXTURES = {
    "logits-1.f32": "909eac354cb4592cfb9a0ac05c3e011101d76cc220bb302f278ffd472cb8bdd8",
    "tokens-1.csv": "fbcff4d26aa85f01e1026f622f11baeebe59a4eaee9d90418b937456681dc6c1",
}
FLAGS = dict(CMAKE_BUILD_TYPE="Release", BUILD_SHARED_LIBS="OFF", GGML_NATIVE="ON",
             GGML_METAL="OFF", GGML_BLAS="OFF", GGML_ACCELERATE="ON",
             GGML_OPENMP="OFF", GGML_CPU_REPACK="ON")
BENCH = BUILD / "bin/llama-bench"
ARGS = [str(BENCH), "-m", str(MODEL), "-ngl", "0", "-ctk", "f16", "-ctv", "f16",
        "-fa", "off", "-p", "0", "-n", "128", "-r", "1", "-o", "json"]
SEEDS = {"baseline": 1729, "verification": 2718}
BLOCKS = 15
CELLS = [(128, 1), (128, 4), (2048, 1), (2048, 4)]


def schedule(role):
    rng = random.Random(SEEDS[role])
    for block in range(1, BLOCKS + 1):
        order = CELLS.copy()
        rng.shuffle(order)
        for position, (depth, threads) in enumerate(order, 1):
            yield block, position, depth, threads


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def protocol_matches(recorded, current):
    # Only the title changed after collection. Keep the original session bytes intact.
    original = "b58b942ffa4697a6f905137fc03539aaf587f37c0c6addd96d06ee555655a3d4"
    retitled = "288294e7cb0246fdf3e7b1c0614d8c3c0f8794dc7684481d6f8846c13962de14"
    return recorded == current or (recorded == original and current == retitled)


def frozen_digest():
    digest = sha(RESULTS / "baseline.jsonl")
    if digest != (RESULTS / "baseline.sha256").read_text().strip():
        raise ValueError("Frozen baseline checksum mismatch")
    return digest


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def environment():
    git = ["git", "-C", ".reference/llama.cpp"]
    if output(*git, "rev-parse", "HEAD") != COMMIT or output(*git, "status", "--porcelain"):
        raise ValueError("Expected clean pinned checkout")
    if sha(MODEL) != MODEL_SHA:
        raise ValueError("Model checksum mismatch")
    cache = dict(re.findall(r"^(\w+):\w+=(.*)$", (BUILD / "CMakeCache.txt").read_text(), re.M))
    flags = {key: cache[key] for key in FLAGS}
    if flags != FLAGS:
        raise ValueError(f"Unexpected build settings {flags}")
    native = sorted({line.split(" = ")[1] for line in (BUILD / "build.ninja").read_text().splitlines()
                     if line.startswith("  FLAGS = ") and "-mcpu=" in line})
    return dict(commit=COMMIT, model_sha256=MODEL_SHA, args=ARGS, flags=flags, native=native,
                hardware=output("sysctl", "hw.model", "hw.memsize", "hw.perflevel0.physicalcpu",
                                "hw.perflevel1.physicalcpu", "machdep.cpu.brand_string"),
                macos=output("sw_vers"), compiler=output(cache["CMAKE_CXX_COMPILER"], "--version").splitlines()[0],
                cmake=output("cmake", "--version").splitlines()[0], ninja=output("ninja", "--version"),
                build_script_sha256=sha(HERE / "build.sh"))


def snapshot():
    modes = [s.strip() for s in output("pmset", "-g", "custom").splitlines()
             if re.match(r"^\S.*Power:|^\s*(lowpowermode|highpowermode|powermode)\s", s)]
    return dict(time=utc(), source=output("pmset", "-g", "batt").splitlines()[0],
                modes=modes, thermal=output("pmset", "-g", "therm"))


def fixtures(out):
    for name, expected in FIXTURES.items():
        if sha(RESULTS / name) != expected:
            raise ValueError(f"Original fixture changed: {name}")
    for run in (1, 2):
        logits = out / f"logits-{run}.f32"
        csv = out / f"tokens-{run}.csv"
        with csv.open("xb") as stdout, (out / f"runtime-{run}.log").open("xb") as stderr:
            subprocess.run([BUILD / "bin/reference-logits", MODEL, logits],
                           stdout=stdout, stderr=stderr, check=True)
        for path, original in [(logits, "logits-1.f32"), (csv, "tokens-1.csv")]:
            if path.read_bytes() != (RESULTS / original).read_bytes():
                raise ValueError(f"Fixture mismatch: {path}")


def collect(role, out):
    baseline = frozen_digest() if role == "verification" else None
    protocol = sha(HERE / "PROTOCOL.md")
    env = environment()
    if baseline:
        with (RESULTS / "baseline.jsonl").open() as f:
            frozen = json.loads(f.readline())
        if not protocol_matches(frozen["protocol"], protocol) or frozen["environment"] != env:
            raise ValueError("Protocol or build environment differs from frozen baseline")
    fixtures(out)
    with (out / "session.jsonl").open("x", buffering=1) as f:
        header = dict(role=role, seed=SEEDS[role], protocol=protocol,
                      baseline=baseline, environment=env, python=platform.python_version(),
                      binary=sha(BENCH), fixtures=FIXTURES, start=snapshot())
        print(json.dumps(header), file=f)
        for block, position, depth, threads in schedule(role):
            start = utc()
            raw = out / f"{block:02}-{position}.json"
            with raw.open("xb") as stdout:
                subprocess.run(ARGS + ["-d", str(depth), "-t", str(threads)], stdout=stdout, check=True)
            end = utc()
            row, = json.loads(raw.read_text())
            entry = dict(block=block, position=position, start=start, end=end, row=row)
            print(json.dumps(entry, allow_nan=False), file=f)
            if position == len(CELLS):
                print(f"{end}  {role} block {block}/{BLOCKS}", flush=True)
        print(json.dumps(dict(end=snapshot())), file=f)


if __name__ == "__main__":
    collect(sys.argv[1], Path(sys.argv[2]))
