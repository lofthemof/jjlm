"""Standard-library tests for the fixed protocol. No model or build required."""
import contextlib
import io
import json
import math
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import check
from capture import (ARGS, CELLS, COMMIT, FIXTURES, FLAGS, HERE, MODEL_SHA,
                     RESULTS, SEEDS, protocol_matches, schedule, sha)


class Statistics(unittest.TestCase):
    def test_rate_is_not_mean_of_rates(self):
        times = [1] * 7 + [2] + [3] * 7  # mean 2, sample SD 1
        rate, low, high, median, sd, cv = check.throughput(times)
        self.assertEqual(rate, 64)
        self.assertEqual(median, 64)
        margin = 2.1447866879 / math.sqrt(15)
        self.assertAlmostEqual(low, 128 / (2 + margin))
        self.assertAlmostEqual(high, 128 / (2 - margin))
        average = (7 * 128 + 64 + 7 * 128/3) / 15
        squares = 7 * 128**2 + 64**2 + 7 * (128/3)**2
        self.assertAlmostEqual(sd, math.sqrt((squares - 15 * average**2) / 14))
        self.assertAlmostEqual(cv, sd / average)

    def test_paired_scaling(self):
        four = list(range(1, 16))
        one = [2 * d for d in four]
        self.assertEqual(check.speedup(one, four), (2, 2, 2))
        ratio, low, high = check.speedup(one, four[::-1])
        self.assertAlmostEqual(ratio, 2)
        self.assertLess(low, ratio)
        self.assertGreater(high, ratio)
        with self.assertRaises(ValueError):
            check.speedup(one, four[:-1])

    def test_margin(self):
        for ratio, expected in [(0.8, "regression"), (0.9, "inconclusive"),
                                (0.95, "pass"), (1.2, "pass")]:
            with self.subTest(ratio=ratio):
                self.assertEqual(check.compare([ratio]*15, [1]*15)[3], expected)

    def test_variance_in_either_session(self):
        noisy = [1, 3] * 7 + [2]
        fixed = [2] * 15
        for base, other in [(noisy, fixed), (fixed, noisy)]:
            ratio, low, high, result = check.compare(base, other)
            self.assertEqual(result, "inconclusive")
            self.assertEqual(ratio, 1)
            self.assertAlmostEqual(high, math.exp(2.1447866879 / (2 * math.sqrt(15))))
            self.assertAlmostEqual(low, 1 / high)
        self.assertAlmostEqual(check.compare(noisy, noisy)[2],
                               math.exp(2.1447866879 / math.sqrt(30)))

    def test_overall(self):
        base = {cell: [2]*15 for cell in CELLS}
        other = base.copy()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(check.evaluate(base, other), 0)
            other[128, 4] = [1, 3]*7 + [2]
            self.assertEqual(check.evaluate(base, other), 2)
            other[2048, 1] = [3]*15
            self.assertEqual(check.evaluate(base, other), 1)


class Validation(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "synthetic.jsonl"
        now = datetime(2026, 1, 1, tzinfo=timezone.utc)
        snapshot = dict(source="AC", thermal="unknown", modes=["lowpowermode 0"])
        env = dict(commit=COMMIT, model_sha256=MODEL_SHA, args=ARGS, flags=FLAGS,
                   hardware="Apple M4", native=["-mcpu=native"], macos="15",
                   compiler="clang", cmake="4", ninja="1", build_script_sha256=sha(HERE / "build.sh"))
        self.records = [dict(role="baseline", seed=SEEDS["baseline"], baseline=None,
                             protocol=sha(HERE / "PROTOCOL.md"), fixtures=FIXTURES,
                             environment=env, python="3.14", binary="0"*64,
                             start=dict(snapshot, time=now.isoformat()))]
        for block, position, depth, threads in schedule("baseline"):
            start = now.isoformat()
            row = dict(check.SETTINGS, n_depth=depth, n_threads=threads, test_time=start,
                       avg_ns=2000000000, samples_ns=[2000000000], samples_ts=[64], avg_ts=64)
            now += timedelta(seconds=3)
            self.records.append(dict(block=block, position=position, start=start, end=now.isoformat(), row=row))
        self.records.append(dict(end=dict(snapshot, time=now.isoformat())))
        self.row = self.records[1]["row"]

    def read(self):
        self.path.write_text("".join(json.dumps(record) + "\n" for record in self.records))
        return check.read_session(self.path, "baseline")[0]

    def test_schedule(self):
        self.assertEqual(self.read(), {key: [2]*15 for key in CELLS})
        self.assertNotEqual(list(schedule("baseline")), list(schedule("verification")))
        for role in SEEDS:
            trials = list(schedule(role))
            self.assertEqual(len(trials), 60)
            for b in range(1, 16):
                self.assertCountEqual([(d, t) for block, _, d, t in trials if block == b], CELLS)

    def test_incomplete(self):
        del self.records[6]
        with self.assertRaises(ValueError):
            self.read()

    def test_wrong_seed(self):
        self.records[0]["seed"] = SEEDS["verification"]
        with self.assertRaisesRegex(ValueError, "seed"):
            self.read()

    def test_protocol_title_change(self):
        with (RESULTS / "baseline.jsonl").open() as saved:
            original = json.loads(saved.readline())["protocol"]
        current = self.records[0]["protocol"]
        self.assertTrue(protocol_matches(original, current))
        self.assertFalse(protocol_matches(original, "0"*64))
        self.records[0]["protocol"] = "0"*64
        with self.assertRaisesRegex(ValueError, "protocol"):
            self.read()

    def test_wrong_baseline(self):
        self.records[0]["baseline"] = "0"*64
        with self.assertRaisesRegex(ValueError, "baseline"):
            self.read()

    def test_overlapping_processes(self):
        self.records[2]["start"] = self.records[1]["start"]
        with self.assertRaisesRegex(ValueError, "times"):
            self.read()

    def test_bad_json(self):
        self.read()
        lines = self.path.read_text().splitlines()
        lines[3] = "{"
        self.path.write_text("\n".join(lines))
        with self.assertRaises(json.JSONDecodeError):
            check.read_session(self.path, "baseline")

    def test_duplicate(self):
        self.records[2] = self.records[1]
        with self.assertRaises(ValueError):
            self.read()

    def test_malformed(self):
        for field, value in [("samples_ns", []), ("samples_ns", [1, 2]), ("samples_ns", [0]),
                             ("samples_ns", [True]), ("samples_ns", [-1]), ("avg_ns", 3),
                             ("samples_ts", [float("nan")]), ("avg_ts", 0), ("type_k", "q8_0"),
                             ("n_threads", 8), ("n_depth", 129), ("n_gen", 129), ("backends", "Metal"),
                             ("n_gpu_layers", 1), ("flash_attn", False), ("build_commit", "invalid")]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                check.duration(dict(self.row, **{field: value}), 2048, 4)
        del self.row["samples_ns"]
        with self.assertRaises(ValueError):
            self.read()

    def test_mismatch(self):
        self.records[0]["environment"]["flags"] = dict(FLAGS, GGML_METAL="ON")
        with self.assertRaises(ValueError):
            self.read()

    def test_swapped_order(self):
        self.records[1]["row"], self.records[2]["row"] = self.records[2]["row"], self.row
        with self.assertRaises(ValueError):
            self.read()


if __name__ == "__main__":
    unittest.main()
