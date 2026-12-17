# Qwen3-0.6B CPU reference

This benchmark measures single-stream **whole-run decode throughput** and
checks six fixed logit rows. The [frozen protocol](PROTOCOL.md) defines the
experiment, inference and decision rule. Read the [baseline](results/baseline.jsonl)
and [independent verification](results/verification.jsonl) directly or run the
checker with Python 3.9+ from the repository root.

```sh
python3 -B reference/check.py
python3 -B -m unittest discover -s reference -v
```

## Reproduce on this Mac

Requires Xcode Command Line Tools, Git, CMake, Ninja, OpenSSL 3, curl and Python.
Prepare once to fetch the shallow checkout and 639,446,688-byte model, verify
the commit, clean tree and model SHA-256, and build both programs.

```sh
bash reference/prepare.sh
```

Collect a fresh baseline with the original randomization.

```sh
bash reference/capture.sh baseline
```

Run a new, separate verification against the **saved** baseline.

```sh
bash reference/capture.sh verification
```

Allow about ten minutes per session. Each command prints a new directory
under `.reference/` with per-process JSON, fixture files, logs and
`session.jsonl`. Neither command overwrites the saved results. The checker
also accepts `--baseline PATH` to summarize one new baseline or
`--verification PATH` to recheck a verification JSONL file. Verification
requires comparable hardware, software and build flags. An incompatible
capture cannot establish a regression. Keep the raw files even on failure.
The checker exits 0 for success, 1 for regression, 2 for inconclusive
verification and 3 for invalid experiment data.

The [baseline checksum](results/baseline.sha256) was saved after validating
all 60 records, before verification began. The verification header names
that exact baseline by hash. Both saved sessions record the same protocol
hash. The protocol title changed after collection. The [validator](capture.py)
accepts the original hash only for that exact retitled document. New sessions
record the current file hash.
A new baseline capture is for inspection only. The scripts never promote it
or incorporate verification observations into the reference.

## Workload and analysis

- One session has 15 complete blocks. Independently shuffle the four
  depth/thread pairs inside each block using seed 1729 for baseline and
  2718 for verification. Run sequentially, varying only depth and threads.
  This spreads time and order effects across configurations and permits
  paired comparisons within a block. Position counts can still be uneven.
- Each process has one timed trial (`-r 1`). The [pinned timing loop](https://github.com/ggml-org/llama.cpp/blob/26c4f74c721af944961d61e71f27a9ad41021027/tools/llama-bench/llama-bench.cpp#L2402-L2501)
  warms up one generation step, clears sequence memory, prefills the depth
  and saves state outside the timer. Each new process starts without a saved
  sequence to restore. The timer covers 128 synchronized single-token steps
  and stock loop bookkeeping. Inputs are synthetic and separate from the
  correctness fixture. The order seed controls scheduling of trials only.
- Each JSONL header records settings, hashes and initial observations. The
  next 60 lines contain the complete llama-bench rows in execution order,
  with block, position and UTC process boundaries. The footer records final
  observations. The checker reconstructs the schedule and checks timestamps,
  workload metadata, CPU and cache settings, sample counts, positive integer
  durations and rate consistency. Process wall times include setup and are
  excluded from throughput.
- Per cell, divide 1,920 tokens by total timed seconds. Invert a 95% Student
  interval on the mean of 15 block durations for the throughput interval.
  Median, sample SD and CV describe the 15 individual rates. Paired scaling
  is the geometric mean of the 15 within-block four-thread / one-thread rate
  ratios, with a t interval on their logs. Pairing can absorb shared block
  variation. Ratios of pooled rates answer a different question.
- Verification uses an independent-samples log ratio interval with uncertainty
  from both sessions. A 10% rate loss adds 11.1% to elapsed decode time for
  the same work. Require a lower 95% limit above 0.90 in **every** cell.
  An upper limit below 0.90 flags a practical regression. Touching or spanning
  0.90 is inconclusive. Statistical separation from 1 alone does not determine
  acceptance. See the [protocol](PROTOCOL.md) for the formula and assumptions.
- One 128-step duration reveals only an average cost per step. It cannot
  recover the distribution of step times or identify a tail stall. Computing
  per-token p50 and p95 requires timing each decode step individually.

## Pinned environment

- [llama.cpp 26c4f74c721af944961d61e71f27a9ad41021027](https://github.com/ggml-org/llama.cpp/tree/26c4f74c721af944961d61e71f27a9ad41021027), shallow checkout.
- [Qwen3-0.6B-Q8_0.gguf at 23749fefcc72300e3a2ad315e1317431b06b590a](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/blob/23749fefcc72300e3a2ad315e1317431b06b590a/Qwen3-0.6B-Q8_0.gguf). SHA-256 `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031`.
- Apple M4, 24 GiB unified memory, four performance and six efficiency cores. macOS 15.7.3 (24G419), Apple Clang 17.0.0 (clang-1700.0.13.5), CMake 4.4.3, Ninja 1.13.2, OpenSSL 3.6.2. macOS scheduled threads freely. Core placement was unobserved.
- [Build flags](build.sh) select static Release libraries with native ARM CPU kernels (`-mcpu=native+dotprod+i8mm+nosve+sme`), Accelerate enabled, Metal, BLAS backend and OpenMP disabled. CPU repacking enabled. Both programs use zero GPU layers, FP16 keys and values, and disabled flash attention.
- Every raw benchmark row reports `backends=CPU`, empty GPU info and zero offloaded layers. [Fixture log excerpt](results/cpu.log) shows CPU model, KV and compute buffers.

The session headers include the effective CMake settings, native kernel flags,
compiler and benchmark executable hash. Power source and mode come from
`pmset -g batt` and `pmset -g custom`. Thermal observations come from
`pmset -g therm`. Snapshots at the boundaries cannot establish conditions
throughout a run. No power settings, priorities or core affinities were changed.
Scheduling across heterogeneous cores, background load, frequency scaling,
temperature and cache residency could vary. Sequential blocks can share drift.
These are pointwise, approximate intervals on one Mac.

## Measurements

**All four configurations passed.** Both sessions ran on 17 December 2026 UTC.
The baseline took 600 s and verification took 601 s. The same executable
ran all 120 trials. Both start and end snapshots in both sessions showed
AC power and Low Power Mode off. macOS reported no recorded thermal or
performance warning level and no CPU power status. These observations
provide no temperature or sustained clock measurements.

Rates, medians and sample SDs are in tokens/s. Brackets show 95% intervals.

| Session | Depth | Threads | Aggregate [95% CI] | Median | SD | CV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 128 | 1 | 76.47 [74.65, 78.37] | 76.65 | 3.21 | 4.19% |
| Baseline | 128 | 4 | 95.59 [92.78, 98.57] | 97.39 | 4.82 | 5.03% |
| Baseline | 2,048 | 1 | 34.95 [34.37, 35.55] | 35.39 | 1.05 | 3.00% |
| Baseline | 2,048 | 4 | 59.43 [57.71, 61.24] | 59.10 | 3.13 | 5.26% |
| Verification | 128 | 1 | 77.87 [76.33, 79.46] | 78.51 | 2.71 | 3.47% |
| Verification | 128 | 4 | 98.42 [97.68, 99.16] | 98.73 | 1.32 | 1.34% |
| Verification | 2,048 | 1 | 35.06 [34.56, 35.57] | 35.58 | 0.90 | 2.56% |
| Verification | 2,048 | 4 | 61.74 [60.60, 62.93] | 62.33 | 2.04 | 3.30% |

| Depth | Baseline paired speedup | Verification paired speedup |
| ---: | ---: | ---: |
| 128 | 1.251× [1.205, 1.298] | 1.263× [1.236, 1.291] |
| 2,048 | 1.702× [1.647, 1.759] | 1.762× [1.722, 1.802] |

| Depth | Threads | Verification / baseline [95% CI] | Decision |
| ---: | ---: | ---: | --- |
| 128 | 1 | 1.0183 [0.9867, 1.0509] | Pass |
| 128 | 4 | 1.0296 [0.9980, 1.0622] | Pass |
| 2,048 | 1 | 1.0032 [0.9812, 1.0256] | Pass |
| 2,048 | 4 | 1.0390 [1.0031, 1.0761] | Pass |

Four threads improved throughput at both depths. Scaling was larger at 2,048,
where absolute throughput was lower. These data do not identify a bottleneck.
The last interval narrowly excludes 1 despite identical code, illustrating
why a nominal statistical difference alone is weak evidence of an optimization.

The sessions began about ten minutes apart. As an exploratory check, at
depth 128 on one thread verification averaged 79.45 tok/s in blocks 1–5
and 75.81 in blocks 11–15. Order was also uneven. For example, the 2,048
four-thread job ran second in 10 verification blocks. Neither observation
establishes the cause of variation. The intervals assume approximate
independence and could understate uncertainty if conditions persist across
blocks. All observations remain in the analysis.

## Exploratory history

The original fixed order tied each workload to a particular stage of the run.
The five repetitions in each process shared setup and state. Comparing a replay
aggregate to extremes of individual trials mixed units of analysis and let
a single stall widen the acceptance range. The third run exceeded earlier
one-thread maxima and was then included in the reference, making that range
data-dependent. All five original matrices remain separate from the new data.

| Depth | Threads | [1](results/bench-1.json) | [2](results/bench-2.json) | [3](results/bench-3.json) | [Replay](results/replay.json) | [Additional local replay](results/exploratory-extra.json) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 1 | 71.84 | 72.93 | 80.82 | 67.77 | 78.62 |
| 128 | 4 | 99.01 | 98.77 | 98.47 | 98.53 | 99.11 |
| 2,048 | 1 | 32.21 | 34.91 | 35.98 | 34.39 | 36.17 |
| 2,048 | 4 | 57.75 | 61.97 | 61.66 | 61.00 | 61.89 |

Each value is 640 tokens divided by summed timed seconds for that cell.
The last file preserves the distinct matrix found in `.reference/replay/bench.json`.

## Logit fixture

[Token rows](results/tokens-1.csv) map one-to-one to [binary rows](results/logits-1.f32). Each row contains 151,936 little-endian float32 next-token logits in vocabulary order without a header or softmax. Row `i` starts at byte `i * 151936 * 4`. The CSV records zero-based absolute position, input ID, index within the batch, vocabulary size and greedy next ID.

[Generator](logits.cpp) uses a single thread for both phases and a 256-token context. It processes IDs `[9707, 11, 1879, 0]` in one prompt batch, then feeds `198` and `151645` individually into the same sequence with its KV cache intact. No tokenizer, inserted special tokens or sampling. The original logits have SHA-256 `909eac354cb4592cfb9a0ac05c3e011101d76cc220bb302f278ffd472cb8bdd8`. Exact equality applies to regenerating this reference on the pinned setup. For other implementations, measure numerical error against these rows.

The noncopyable backend guard is constructed first. On return or exception,
the batch, context and model release in reverse declaration order through
their existing unique pointers, then the backend shuts down. Each borrowed
logit row is consumed before the next decode. Explicit stream close reports
buffered write errors. Both fresh processes in each session must match the
original binary and token CSV exactly before benchmarking begins.
