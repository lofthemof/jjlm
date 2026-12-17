# Qwen3-0.6B CPU reference protocol v1

Specified before collection. Both sessions save the SHA-256 of this file. Freeze
the baseline file hash before starting verification. Keep the previous fixed-order
runs as exploratory data only. Never pool verification into the baseline, trim
outliers, retry for a pass or change the decision rule in response to the data.
Retain partial sessions on error and reject incomplete or incompatible inputs.

## Collection

1. Use the pinned clean shallow checkout, model hash and static Release CPU build
   in prepare.sh and build.sh on the M4. Compare both fresh fixture generations
   per session byte for byte to the original logits and CSV. Record machine, OS,
   compiler, build settings and power and thermal observations. Leave macOS
   scheduling and power management alone. Run sequentially without other
   deliberate load tests. No required cooldown or intervention between blocks.
2. Baseline seed 1729, verification seed 2718. For each session use one Python
   random.Random(seed) and shuffle a fresh [(128,1),(128,4),(2048,1),(2048,4)]
   list 15 times, once per block. Execute each permutation in order. Record actual
   block, position, times and raw output. No concurrent trials or early stopping.
3. One fresh llama-bench process per cell with the same arguments except depth
   and threads. Use -ngl 0 -ctk f16 -ctv f16 -fa off -p 0 -n 128 -r 1 -o json.
   Keep the default one-step warmup. Clear sequence memory and prefill from
   scratch before timing. Measure the stock synchronized generation loop,
   including its synthetic ID and batch bookkeeping. Exclude startup, loading,
   warmup, depth processing and state saving. No nested repeats or cross-trial
   cache restores. Use samples_ns, never wall time, for throughput.
4. Finish and validate all 60 baseline observations before a separate session
   of 60 new processes. Match hardware, OS, compiler, build settings and
   workload. Report environmental differences. Sessions are unpaired.

## Estimates and frozen decision

Each configuration has 15 block observations of duration D in seconds. Report
128 / mean(D), equivalently total tokens divided by total timed seconds.
Invert the endpoints of the two-sided 95% Student interval for mean(D), in
reverse order, scaling by 128. A nonpositive lower time limit gives an
unbounded upper rate. Also report median, sample SD and CV (SD / arithmetic
mean) of the 15 individual rates. For each depth, average log(D1 / D4)
within-session across matched blocks and exponentiate that mean and its
two-sided 95% t limits for a geometric mean speedup. Pairing retains common
block effects. No token-level inference.

For each configuration compare aggregate throughput via R = mean(D_baseline)
 / mean(D_verification). Use an approximate two-sided 95% log ratio interval
R × exp(±t × sqrt(CVb²/15 + CVv²/15)), where these CVs use **durations**.
This first-order delta approximation allows unequal variances and includes
uncertainty in both samples. Use t(0.975,14) = 2.1447866879 throughout.
For the comparison 14 is the conservative lower bound on Welch degrees of
freedom for two groups of 15. No distribution package or fitted noise cutoff.

- **Pass** if the entire interval is above 0.90.
- **Regression** if the entire interval is below 0.90.
- **Inconclusive** otherwise, including equality. Compare unrounded limits.
- Overall pass requires all four passes. Any regression takes priority,
  otherwise any unresolved cell makes the overall result inconclusive.
  Preserve and investigate adverse outcomes separately.

This is a one-direction practical noninferiority check. A 10% throughput drop
costs 11.1% more time for equal work, roughly 0.14–0.42 s per 128 steps at
exploratory speeds. That is worth investigating for this coarse reference.
Faster is acceptable. Excluding 1 indicates a nominal statistical difference,
which can be too small to matter. With 5% duration CV in each group, 15+15
blocks give about ±4% on the log scale, enough to resolve the margin near
parity. At 15% CV expect about ±12% and potentially no verdict.

Intervals assume approximately independent, stationary blocks and reasonably
well-behaved sample means (log ratios for scaling). Student intervals account
for estimating spread at small n. Skew, large stalls and serial thermal drift
can impair coverage, particularly for the delta approximation. Random order
reduces systematic order bias but cannot establish independence. Intervals
are pointwise. Requiring every cell to pass is an intersection test. Any
individual regression flag merits investigation given multiple comparisons.
Two sessions on one machine cannot estimate between-day or between-host noise.
