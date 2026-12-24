# AverageField project status and GPU optimization roadmap

Updated 2026-12-21 · RTX 5090 · Spectrum M4i.2212-x8 · MeasurementPC

[Release work](#release-work) · [Benchmark record](#benchmark-record) · [Earlier baselines](#earlier-baselines) · [Completed milestones](#completed-milestones) · [Verification and handoff](#verification-and-handoff) · [Original measurements](#original-measurements)

## Current state

**Next deliverable — a qualified native release for triggered Mollow measurements.**
The December 8 M1–M15 benchmark record is preserved below. Its local artifacts,
then-current defaults and statements about remaining work describe that campaign.
M17 passed synthetic verification on the local candidate. M18 found that
one cumulative 2^28-segment G1 run exceeded the weak-signal test tolerance.
Independent 2^22-segment blocks passed. Validate the block approach on the
actual matrix workload next. M16 and M18–M20 remain open.
A completed optimization experiment may have resulted in retaining the baseline.

Source inspected at `c1b7918` on `dev` includes the G1/G2 delay modes and both
Welch estimators. In separate import checks, the local Release module exposed
acquisition statistics, graph controls, delay getters and Welch methods. The
QO copy still exposed the older API. No new hardware benchmark, binary promotion
or source-to-artifact certification is implied by these checks.

The paired documents in the sibling checkout are
[QO master plan](https://github.com/Focix/QO-measurements/blob/dev/PLAN.md) and
[AverageField contract v1.0](https://github.com/Focix/QO-measurements/blob/dev/docs/averagefield-contract.md).
Use the local paths `../QO-measurements-dev/PLAN.md` and
`../QO-measurements-dev/docs/averagefield-contract.md` on MeasurementPC.
The sibling `../QO-measurements` currently tracks `main`. Pin the
contract revision and QO commit for each release. QO owns experiment semantics,
instrument configuration, calibration policy, datasets, retries and gate decisions.
AverageField owns native correctness, resource ownership, numerical limits,
performance evidence and the versioned binary. Coordinate interface changes
before either side depends on them.

## Release work

| Milestone | Prerequisite | Evidence delivered to QO |
|---|---|---|
| M16 · continuous order and triggered limits | Known analog input for order tests, independent edges for trigger tests | Separate qualifications for each workload. Extend rates as needed |
| M17 · Welch verification | Release candidate and CPU fixtures | Two estimator reports and a same-segment matrix comparison |
| M18 · production profiles | Defined QO workload, M17 for Welch profiles | Measured operating envelopes for each acquisition configuration |
| M19 · release handoff | M18 for each supported profile | Manifest, tested binary, rollback artifact and reproducible test reports |
| M20 · deployed qualification | M19 and QO deployment | Joint engineering, physics and production evidence by profile |

Run M18–M20 incrementally. Qualify the matrix path first without changing the
scientific estimator. Follow with paired and Welch-only profiles. Keep optional
G2 and continuous work independent of the initial triggered deployment. The
M16 analog sequence is required before claiming gapless samples. Any extension
beyond measured trigger limits needs new counted validation.

### [x] M17. Benchmark and verify the two Welch estimators

The December 16 change adds an optional Welch estimator alongside any
two-field mode. See [the estimator definitions](README.md) and
[the native binding](binding.cpp). Only one Welch configuration is active.
Use ordinary submission first. Configure before graph replay and verify both paths.

- Field CSD uses conj(FFT(w A)) FFT(w B) after template subtraction. Use a
  steady-state interval, periodic Hann and detrend off by default. Check
  complex128 mV²/Hz, ascending Hz and phase with deliberately unequal channels.
- Cross-power PSD uses the squared FFT magnitude of windowed conj(A) B,
  detrended by default. Check float64 mV⁴/Hz and opposite-phase segments.
  Keep this fourth-order diagnostic separate from fluorescence.
- Extend the existing smoke fixtures with independent NumPy references for
  odd/even widths, overlap, partial trailing windows, DC, known phase/delay,
  large dynamic range, cropped bounds, subtraction, reset and readback after
  multiple chunks. Check rejected layouts and configuration changes.
- For QO `both`, enable field Welch on `average_g1`. Reproduce the same
  windowed CSD from the G1 matrix using its conjugation convention. Separately
  compare the QO lag-FFT estimator's integrated power, peak positions and
  widths on matched bands. Specify tolerances and frequency resolution first.
- Time matrix-only, Welch-only and simultaneous acquisition on identical
  inputs. Record repeats through GPU completion, final readback, memory and
  numerical error. Retain the benchmark harness, command lines and output
  hashes. Do not reuse the M9 or delay-only rates as Welch results.

#### M17 synthetic results · 2026-12-20

QO GPU6, contract 1.0, local `dev` at `0ce70bc` with working-tree plan
updates. The first release still uses the matrix estimator. No instrument,
consumer binary, experiment setting or QO gate changed.

The native reference is `c1b7918` in `build/m17-qom`. The candidate in
`build/m17-split` adds the working-tree [Welch reduction](dsp.cu)
(Git blob `1697b2d868c15359b4afff6119525972e1b4c2f3`). Both are fresh
`windows-qom-ninja` Release builds with four streams, native RTX 5090,
driver 580.97, CUDA 13.0.48, MSVC 19.44.35215, qom CPython 3.13.13,
NumPy 2.4.5 and pybind11 3.0.4. The local binary SHA-256 values are

- Reference `18ec7c949f81a09fa3192144d792c02b13f34de04e5c5a4c655a508ce6e34a4f`
- Candidate `85bedb9880e47fb00f77b1ca93c65ebae893ae143564df31ee06c05520e7af2b`

Nsight Systems 2025.3.2 showed a serial loop over every trigger per bin.
The candidate splits each batch into up to 256 contiguous groups, writes
disjoint double-precision partials and combines them in fixed order per
stream. Batches through 64 keep one pass. Scratch is allocated only with
Welch and reused across windows. At batch 8,192 the 1,500-bin CSD uses
11.72 MiB of extra scratch across four streams. The summed reduction time
for eight warmed batches fell from 56.12 to 3.00 ms for field CSD and
375.72 to 10.49 ms for cross-power PSD. Kernel durations overlap across
streams. See local `build/m17-trace-{field,field2,psd2,psd3}.sqlite`.

The table gives median raw-input MiB/s over three runs of 1,048,576 segments
after eight warm-up batches. Four int8 channels, nominal 1.25 GS/s each,
1,600 samples, factor 1, identical repeated pinned input, identity
calibration and filter, 128 mV range, zero IF and template. Times include
H2D and wall time through GPU completion. Readbacks are separate. Memory
is the candidate's sampled device usage increase before readback, subject
to other device activity and missing transient peaks.

| Output | Batch | Reference | Candidate | Candidate graphs | Candidate segments/s, ordinary | Device MiB, ordinary |
|---|---:|---:|---:|---:|---:|---:|
| Matrix | 1,024 | 10,024 | 10,016 | 10,021 | 1,640,972 | 408 |
| Matrix | 8,192 | 9,606 | 9,615 | 9,569 | 1,575,283 | 2,114 |
| Field Welch | 1,024 | 20,119 | 23,089 | 25,284 | 3,782,966 | 392 |
| Field Welch | 8,192 | 13,417 | 20,934 | 20,942 | 3,429,762 | 2,770 |
| Both | 1,024 | 8,835 | 9,730 | 9,735 | 1,594,143 | 496 |
| Both | 8,192 | 7,518 | 8,594 | 8,580 | 1,408,026 | 2,882 |
| Cross-power PSD | 1,024 | 3,775 | 11,327 | 22,550 | 1,855,745 | 304 |
| Cross-power PSD | 8,192 | 3,778 | 17,639 | 18,295 | 2,889,960 | 2,068 |

At 8,192 ordinary, median main G1 readback was 4.93 ms for matrix and
5.04 ms for both. The paired CSD took another 0.084 ms. Welch-only CSD
took 0.204 ms and cross-power PSD 0.049 ms. Field Welch used one periodic
Hann over [63, 1563), no detrending. PSD used 11 complete detrended
256-sample windows at hop 128. Maximum absolute density errors versus
NumPy across candidate runs were 2.82e-13 mV²/Hz and 1.75e-11 mV⁴/Hz,
respectively, both below 3.86e-7 of the corresponding peak. The regrouped
double sums change low bits. Candidate ordinary and graph density hashes
matched at each batch. Average field and G1 hashes matched the reference.
Existing S21 float atomic reductions can vary in summation order. In 50
reads of one completed batch-8,192 paired run, S21 differed from the first
read by at most 3.08e-8 mV and from the CPU mean by at most 3.78e-8 mV.

#### Same-segment QO comparison

[The integration check](tools/check_mollow_welch.py) calls QO's Gaussian
filter, coherent template, steady-state bounds and symmetrized rectangular
lag analysis. Eight distinct synthetic batches per stage (65,536 segments)
use a 200 mV range, −0.1 GHz IF, −180 to −20 MHz mask, 60 MHz sigma,
unequal sidebands and a coherent carrier. Both submission paths passed.
Maximum complex CSD error relative to peak was 3.77e-6 against the NumPy
signal chain and 1.63e-7 against the matching Hann quadratic sum from
unsymmetrized G1. The checks use (relative tolerance, absolute tolerance
as a fraction of peak) of (1e-4, 1e-5) and (3e-5, 2e-6), respectively.

For the distinct lag analysis, use the real part after phase alignment and
divide the unscaled lag FFT by Fs for integration. The synthetic channels
are phase aligned. For lines at −50, 0 and +50 MHz, integrated powers
within ±10 MHz differed by at most 0.17% (3% test limit). Peak offsets
were at most 16.7 kHz. Interpolated FWHM was 1.111 MHz for field Welch
and 0.417–0.419 MHz for the lag FFT. Both differences fit the one-bin
test allowance of 0.833 MHz (lag spacing 0.417 MHz). The windows resolve
narrow lines differently. Physical linewidth and science acceptance remain
with QO. The [smoke suite](tools/smoke_measure_test.py) separately checks
nonzero phase, delay, uneven batches, cancellation, detrending and resets.

#### Reproduction

Use the prepared shell from [README_BUILD.md](README_BUILD.md). Choose a
fresh build directory for each revision. Use the same validation scripts on
both binaries. Run the three benchmark commands again with `--cuda-graphs`
and distinct filenames for replay. Local reports are
`build/m17-{ref,new,graph}-{matrix,field,power}.json` and
`build/m17-{qom,split}-mollow.json`, including array SHA-256 values.

```bat
set B=build/m17-repro
cmake --preset windows-qom-ninja -B %B%
cmake --build %B%
ctest --test-dir %B% -L smoke --output-on-failure
python tools/smoke_measure_test.py --build-dir %B% --cuda-graphs
python tools/check_mollow_welch.py --build-dir %B% --qo-dir ../QO-measurements-dev --output %B%/mollow.json
set OPTS=--build-dir %B% --segments 1600 --layouts two_complex --oversampling 1 --pinned-input --skip-copy --batches 1024 8192 --averages 1048576 --repeats 3
python tools/benchmark_pipeline.py %OPTS% --modes average_g1 --output %B%/matrix.json
python tools/benchmark_pipeline.py %OPTS% --modes average average_g1 --field-welch 63 1563 --output %B%/field.json
python tools/benchmark_pipeline.py %OPTS% --modes average --cross-power-welch --output %B%/power.json
```

### [ ] M18. Establish acquisition profiles for actual experiments

Start with the QO Mollow workload. The December notebook requested four int8
channels at 1.25 GS/s each, 1,300 ns, a 1,800 ns plateau, no extra padding,
90 ns digitizer delay, batch 8,192, 2^26 template and 2^28 signal averages.
For 1,600 raw samples after rounding and a 1.8 µs period, the input budget is
about 3,391 MiB/s. This exceeds the earlier ~3,290 MiB/s stable triggered
observation. Verify actual segment length and clocks. Treat this as a test
case requiring preflight, never a certified operating point.

1. Agree required observables, error tolerances, duration and readback needs
   with QO. Test representative stages separately, including template,
   reference, signal and independent checkpoint blocks. Include `matrix`,
   `both` and `welch`. Add delay or G2 profiles when requested.
2. Vary batch, independent FIFO depth, graph replay, polling and block length.
   Keep the scientific workload fixed. Baseline is four streams, ordinary
   submission, fused kernels, existing FFT plans and synchronous readback.
   Test optional stream builds as separate artifacts. Check free memory,
   notification alignment, divisibility and sustained backlog.
3. Compare cumulative output with independent blocks combined in complex128,
   using actual counts and the weak-signal subtraction workload. Compare
   native double Welch reductions at checkpoint intervals. Document the
   maximum averaging depth actually tested. A fast batch can fail accuracy.
4. Use triggered bursts with independently known edge counts and representative
   readback beyond onboard buffering. Record programmed edges, card counter,
   completed segments, actual duty, errors, fill trend and worst stalls.
   Time GPU completion separately from acquisition calls. Verify reset and
   prefix semantics after interrupted capture on an operator-controlled rig.
5. Export each tested profile with the contract's hardware, release, workload,
   effective parameters, validated limits, headroom and evidence. QO handles
   selection, explicit overrides and physical timing changes. Never silently
   lower sampling, discard observables, decimate or extend the period.

#### M18 matrix accuracy · 2026-12-21

For GPU4 and D11, test 64 independent blocks of 4,194,304 segments as the
first long-run candidate. Keep the existing matrix estimator. The single
2^28-segment accumulation failed the existing engineering check. No
production profile has been approved.

[The numerical harness](tools/check_batch_numerics.py) replayed the same
268,435,456 segments on the M17 candidate in two ways. The input uses
three intervals in proportions 1:2:1, with opposite variations around an
int8 background. The template leaves approximately 0.001 + 0.002i mV.
Settings were four channels, 1,600 samples, batch 8,192, factor 1, ordinary
submission, 128 mV range, zero IF, identity filter and calibration. The
reference computes the field and the mean of same-segment outer products
in complex128. The engineering threshold is `rtol=3e-5, atol=3e-4` per entry.

| Accumulation | Max field error (mV) | Max G1 error (mV²) | Field / G1 |
|---|---:|---:|---|
| One cumulative output | 6.680e-5 | 6.516e-3 | Pass / fail |
| 64 independent outputs, complex128 host merge | 4.487e-5 | 2.181e-4 | Pass / pass |

Reset outputs between blocks, retain the template, verify completed counts
and weight each independent mean once. A second test at batches 1,024 and
8,192 passed with unequal blocks of 49,152, 49,152 and 32,768 segments.
The full comparison deliberately returns nonzero for the cumulative failure
after writing both results. Use fresh output filenames.

```bat
python tools/check_batch_numerics.py --build-dir %B% --segment 1600 --averages 268435456 --batches 8192 --block-averages 4194304 --output %B%/full.json
python tools/check_batch_numerics.py --build-dir %B% --segment 1600 --averages 131072 --batches 1024 8192 --block-averages 49152 --output %B%/tail.json
python tools/transfer_budget.py --segment-samples 1600 --n-seg 8192 --channels 4 --period-ns 1800 --fifo-mib-s 3290 --safety-margin 0
```

Local reports are `build/m18-full.json` (SHA-256
`c017f857c120e3623086e60678f3a8048a2caf6857c2dff1f679d7d4fd195cc0`)
and `build/m18-final-tail.json`. These pageable synthetic tests isolate
rounding. The two timers cover different readback and host work. Repeat
with real template, signal and reference settings, calibrated receivers,
polling, restart and counted triggers. Verify actual timing before arming.
At 1.8 µs period the estimate is 3,390.8 MiB/s (50 MiB notification,
200 MiB default ring), 3% beyond the historical 3,290 MiB/s comparison
even without a safety margin. Keep QO's default overload rejection.

### [ ] M19. Package a reproducible native release

Build with [README_BUILD.md](README_BUILD.md) and [CMakePresets.json](CMakePresets.json).
Record the exact source revision and build state, Python ABI, compiler, CUDA
toolkit and target, flags, DLL dependencies, stream count, contract version,
supported features, profile IDs and binary SHA-256. Include import, CPU reference,
CUDA smoke, reset/reuse, numerical regression and failure-path reports.
Repeat on the exact artifact offered for deployment. Make the release and
evidence retrievable independently of ignored local build folders. Keep the
prior consumer artifact for rollback. Exclude diagnostic and profiling builds.
Automatic tests must never configure live instruments.

### [ ] M20. Qualify the deployed engine through QO

- **3a engineering.** QO verifies the loaded path and hash in a fresh process,
  runs typed wrapper and simulated-backend checks, then a triggered matrix
  measurement with both receiver calibrations, counts, timing, plots and a
  reopened dataset. Exercise rollback before relying on the release.
- **3b scientific.** Validate the physical triplet and splitting versus drive
  with unpumped receivers. Collect same-segment comparisons, original complex
  spectra, calibration identities, phase residuals and background conditions.
- **3c production.** Require accepted estimator comparisons, sustained
  stability with representative polling, independently weighted blocks,
  interruption and restart tests, correctly deduplicated results and
  verified cleanup. Verify the Welch-only profile before production use.

For each stage link QO run IDs, profile, artifact and source hashes, raw reports,
tolerances, deviations and outstanding limitations. A new build or material
workload change reopens affected checks. Keep deployment and qualification
status separate from the benchmark record.

## Benchmark record

The following sections retain the December 8 results and historical handoff
instructions. M17–M20 above define the additional release work.

**Milestone 15 is benchmarked. Keep the existing FFT plans and fused kernels.**
cuFFT callbacks improved short-trace ordinary submission on synthetic
input, and the batch-64 FIFO runs still accumulated backlog.

Keep synchronous readback for the M14 workload.
At 2,048 samples and 625 MS/s per channel, polling every 64 batches matched
final-only throughput over 8.39 million segments. Polling every 32 batches
built FIFO backlog. M13 retained Cgemm3m for long traces.

Four CUDA processing streams remain the default.
Two streams use less memory and keep up in the tested batch-64 FIFO workloads
with graph replay. Opt-in CUDA Graph replay kept up
at batch 64 in the original workloads. The highest counted external-trigger
rate with steadily low FIFO fill was 657,894.74/s. Ordinary submission remains
the default. For long weak-signal measurements, batch selection must also
account for accumulation error. Continuous sample order still needs a known
analog input sequence.

The original baseline is `687dab5a275fdd8bb6c2539c0fe0361a4f12d409`. Use
`build/roadmap-m9-filter-window` as the local Release comparison build and record
the module hash and source changes for each candidate. The consumer extension
in QO-measurements has not been updated by this work.

### What the measurements establish

Unless specified, the reference workload uses four int8 channels, 1,248 samples
per segment, batch 1,024, factor 1 and all correlators. Rates count raw input bytes.

| Measurement | Result | Interpretation |
|---|---|---|
| Synthetic processing through GPU completion | 3,578 → 6,729 MiB/s from M1 to M9 | 1.88× throughput for this workload |
| Sampled device allocation before readback | 690 → 434 MiB | 37% lower at that sampling point |
| M9 main and other G1 getter medians | 4.05 and 11.54 ms | Include polling stalls when budgeting acquisition |
| Counted external triggers at 1.25 GS/s per channel | 657,894.74/s, 3,128.83 MiB/s with replay, maximum sampled FIFO fill 6.2% | Highest tested rate with matching counts and steady fill |
| Faster external bursts | 681,818.18/s, counts matched, M9 fill reached 43.7% | Backlog grew during capture and drained afterward |
| Continuous four-channel M9 run | 625 MS/s per channel, 2,380.86 MiB/s with periodic readback | Stable FIFO in tested runs. Sample order remains unverified |
| Continuous four channels at 1.25 GS/s | Requires 4,768.4 MiB/s, DMA-only overrun observed | GPU changes cannot close this transfer gap |

For triggered work, budget bytes per segment × accepted segments/s and check
the programmed edge count independently. For continuous work, budget sample
rate × physical channels × bytes/sample. Use the actual clock readback and a
measured FIFO rate in `tools/transfer_budget.py`. Pinned H2D reached about
26,600 MiB/s. The best stable triggered card result was about 3,290 MiB/s.
Neither rate guarantees sustained performance for a different workload.

### Implementation to preserve

- Acquisition tracks completed batches, errors and FIFO fill. Ring capacity can
  be tuned independently of batch size. Preserve partial progress and normalization.
- Four streams reuse plans and buffers. Fused processing and shared per-segment
  downconversion and filter coefficients reduce memory traffic and allocation.
- Two independent matrix products supply `all_correlators`. Readback
  reconstructs dependent matrices. Preserve conjugation, axes and scaling.
- Keep the existing Python layouts, modes, owned arrays, legacy getters and
  complex64 outputs. One complex field supports average only. Two fields support
  the original three modes and the G1/G2 modes in [README.md](README.md).
  See [AGENTS.md](AGENTS.md) for numerical and acquisition contracts.

### G1 and G2 delay measurements

The matrix path reduces diagonals at readback. The delay-only path accumulates
zero-padded spectral products and performs one inverse FFT per requested curve.
The original three-mode hardware measurements below predate these additions.

On the RTX 5090, median synthetic throughput over three warmed runs of 262,144
segments was 6,555 MiB/s for `average_g1_g2`, 21,885 MiB/s for `g1_tau` and
19,108 MiB/s for `g1_g2_tau`. These rates include pinned input transfer and
GPU completion, with readback timed separately. Reproduce from a Release build
with four streams using

```text
python tools/benchmark_pipeline.py --modes average_g1_g2 g1_tau g1_g2_tau --layouts two_complex --segments 1248 --batches 1024 --oversampling 1 --averages 262144 --skip-copy --pinned-input --output build/lag.json
```

## Next experiments

M16 remains open from the initial campaign. Refine the counted-trigger limit and
verify continuous sample ordering when an analog source is available.

### [x] 10. Prototype CUDA Graph replay

M7 saw 21.70 ms idle in a 30.56 ms synthetic GPU span for length 512, batch 256,
average. Pageable H2D submission contributed delays. At 1,248 / 1,024 with all
correlators the idle time was only 0.19 of 43.83 ms. FIFO traces include waits
for data. Repeat profiling on M9 with pinned synthetic input ready to submit.
Separate CPU launch time, GPU gaps, copy time and waits for card notifications.

1. Extract the device processing sequence in [dsp::compute](dsp.cu) into one
   shared enqueue function. Keep stream rotation, counters and Python unchanged.
2. Start with one executable graph per existing stream. Allocate plans, handles,
   workspace and buffers before capture. Warm up on disposable data and restore
   clean accumulators. Capture the selected mode from ADC conversion through
   the final accumulation. Verify actual Thrust, cuFFT and cuBLAS capture.
3. For each batch enqueue the rotating FIFO H2D copy, record
   `input_copy_done[s]`, then launch the graph on that same stream. The callback
   still waits for the copy event before releasing the DMA region. Preserve
   stream ordering on reuse and synchronize completed processing for getters.
4. Audit setters for captured scalar changes and pointer replacement. Ordered
   updates to stable device storage can reuse a graph. Drain affected work and
   update or recapture before replay when arguments or topology change.
   Destroy graph resources before their buffers and library plans.
5. Keep replay opt-in during testing. Report capture failures and actual path.
   Recover cleanly before using ordinary submission. Never replay a batch twice
   after a partial failure. Measure setup, first launch and warmed replay separately.

CUDA 13 supports [single-GPU cuFFT capture](https://docs.nvidia.com/cuda/archive/13.0.0/cufft/index.html)
and [most cuBLAS calls](https://docs.nvidia.com/cuda/archive/13.0.0/cublas/index.html).
Check scalar capture semantics and workspace lifetime. The
[NVIDIA replay benchmark](https://developer.nvidia.com/blog/constant-time-launch-for-straight-line-cuda-graphs-and-other-performance-enhancements/)
used different hardware and OS. Measure this Windows build directly.

#### Pinned-input baseline, 2026-12-08

Ordinary submission now calls a shared `dsp::enqueueProcessing` after the H2D
copy and event record. `benchmark_pipeline.py --pinned-input` uses the pinned
buffer already allocated by the no-digitizer constructor. Input is prepared
before timing, and each batch retains the input-copy wait used by the FIFO
callback. No card notifications or DMA traffic occur during this benchmark.

Release Ninja, MSVC 19.44, CUDA 13.0.48, Python 3.13.13, RTX 5090 driver 580.97.
Four int8 channels, resampling factor 1, seven repeats of 262,144 segments per
case, timed through GPU completion. Readbacks are timed separately in the JSON
reports. Device allocation is a sampled increase over pre-construction usage.

| Workload | M9 pageable median MiB/s | M10 pageable median MiB/s | M10 pinned median MiB/s (min–max) | Sampled device increase |
|---|---:|---:|---:|---:|
| 512 samples, batch 256, average | 6,140 | 6,197 | 7,001 (6,201–7,375) | 32 MiB |
| 1,248 samples, batch 1,024, all correlators | 6,357 | 6,383 | 6,371 (6,287–6,952) | 424 MiB |

Pinned Nsight Systems profiles each cover 65,536 warmed segments. API wall times
and GPU activity durations are sums that can overlap. The idle gaps do not
isolate a causal bottleneck or predict a replay speedup.

| Workload | GPU span | GPU idle | Summed H2D GPU time | Summed kernel launch API wall time | Summed copy-event wait API wall time |
|---|---:|---:|---:|---:|---:|
| 512 / 256 average | 20.33 ms | 11.10 ms | 5.56 ms | 13.54 ms | 2.21 ms |
| 1,248 / 1,024 all correlators | 43.80 ms | 0.19 ms | 12.05 ms | 4.84 ms | 34.34 ms |

Both Release smoke tests passed. The pinned CPU-reference checks used nine
distinct batches and exercised four-stream reuse, both layouts, and resampling
factors 1, 2 and 4. All checked outputs passed at `rtol=3e-5, atol=3e-4` and
reported the same maximum errors as M9. The maximum absolute errors were
1.17e-6 mV for the average field, 1.22e-5 mV² for main G1 and 3.51e-4 in
unnormalized cross-spectrum units.

The base revision is `687dab5a` plus the working tree. Module SHA256:

- M9 `dc02b37be8c3c905ca28db8ba1cb92c7f5f1e9c1be77c28cf95e45f60f6665fd`
- M10 baseline `4aa34d683c66727d4e25de5544dc7c113a26020fd2b599ddafaa83a0a45e57c1`

Raw repeats and readbacks are in `build/roadmap-m{9,10}-pageable-*.json` and
`build/roadmap-m10-pinned-{512-b256,1248-b1024}.json`. The latter build is
`build/roadmap-m10-pinned-baseline`. Trace artifacts use the
`build/roadmap-m10-pinned-trace-*` prefix. CPU-reference reports are
`build/roadmap-m9-pageable-identities.json` and
`build/roadmap-m10-pinned-identities.json`.

#### Replay prototype, 2026-12-08

`set_cuda_graph_replay(True)` captures one executable per stream and leaves
the copy and event outside capture. Prepare replay after configuring the
measurer, preferably after ordinary warm-up and before starting the timed FIFO.
`is_cuda_graph_replay_enabled()` reports the active path. Amplitude and IQ
calibration changes drain and disable replay because their values are captured
as kernel arguments. Enable it again after changing either setting. Filter,
oscillator and subtraction writes update existing device storage. Reset can
reuse the graphs. A setup failure is reported after discarding the partial
capture and leaves ordinary submission available. A launch failure propagates
through the existing failed-batch path. Setup failure was not induced in testing.

At 512 / 256 average, the pinned benchmark measured 7,049 → 19,006 MiB/s,
with CPU process time falling from 78.1 to 31.3 ms per 262,144 segments.
Nsight recorded 256 graph launches totaling 1.35 ms of launch API wall time,
versus 13.54 ms across the ordinary kernel launch APIs in the baseline trace.
The GPU span fell from 20.33 to 6.84 ms. Replay uses graph-level tracing, whose
activity intervals can include gaps within a graph. Graph setup took 0.244 ms.
First replay took 0.093 ms through completion, and the first pass across all
four streams took 0.252 ms. Setup alone amortized in about six batches at the
measured warmed rate. Sampled device use was 32 MiB for both paths.

At 1,248 / 1,024 all correlators, synthetic throughput was 6,408 → 6,459 MiB/s.
Replay incurred 3.56 ms setup and 128 MiB extra sampled device allocation in
the all-correlator sweep. The gain at batch 1,024 was within the observed
variation. cuBLAS used its library-managed workspace, which can add graph
memory nodes. [cuBLAS graph documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cublas/index.html#cuda-graphs-support)

Release smoke and replay smoke passed for both layouts, all valid modes and
resampling factors 1/2/4. The independent CPU reference used nine distinct
batches and checked all result outputs. Recorded output hashes and reference
errors matched M9 exactly at those settings. In the 4,194,304-segment weak
subtraction check at 1,248 / 1,024, both paths gave maximum errors of
4.21e-5 mV in the average and 2.09e-4 mV² in G1. Reset, subtraction clearing
and coefficient changes were exercised in replay smoke.

The Release build is `build/roadmap-m10-graphs`, based on `687dab5a` plus the
working tree. Its module SHA256 is
`63880c0e6b8c1ab9fc48bf75a42934955b240d87821a7f4ff715acf1a5e3ecff`.
CPU-reference output hashes are in `build/roadmap-m10-{m9,graph}-hashes.json`.
Weak-signal runs are in `build/roadmap-m10-{ordinary,graph}-weak.json`. The
512 / 256 replay trace uses the `build/roadmap-m10-graph-trace-512-b256` prefix.

### [x] 11. Find the smallest sustainable batch with and without graphs

Start with lengths 256 and 512 in average mode and the 1,248 all-correlator
control. Sweep legal powers of two from 64 through 4,096 at fixed total segments.
Extend promising cases to both layouts, all valid modes, factors 1/2/4 and longer
traces. Keep FIFO capacity in bytes, physical settings and polling cadence
comparable. Alternate ordinary and graph runs. Confirm winners on real FIFO input.

At 641,026 triggers/s, filling 1,024 segments takes about 1.60 ms versus 0.20 ms
for 128. Measure actual time to usable results, including readback. Record CPU
time, median and p99 latency, worst stall, GPU completion, memory and FIFO trend.
Report how many batches amortize graph setup for a typical measurement.

**Proposed adoption rule.** Require numerical and acquisition checks to pass.
Look for a reproducible 10% throughput gain, or a useful reduction in minimum
batch size, latency, CPU load or backlog at the same sustained rate. Report
variation and regressions. Leave ordinary submission as default if gains are
inconclusive. Record a workload-specific recommendation in this file.

#### Initial batch sweep and FIFO results, 2026-12-08

The synthetic sweep covered 256 and 512 samples in average mode and 1,248
samples in all-correlator mode, with batch sizes 64 through 4,096. Tests used
four int8 channels, factor 1, pinned input and five repeats of 262,144 segments
per path. Pair order alternated between batch sizes. At batch 64, ordinary →
replay throughput was 950 → 4,234 MiB/s for 256 average, 1,991 → 7,804 MiB/s
for 512 average and 1,943 → 4,251 MiB/s for 1,248 all correlators. Use
`build/roadmap-m11-{ordinary,graph}-*-b*.json` for raw repeats, setup and
first-launch durations, CPU time, memory and readback.

FIFO captures used 4,096 segments of host buffer per case and read all
available results every 131,072 segments. The continuous case ran at an actual
625 MS/s per channel. The triggered case used the internal 1.25 GS/s clock,
software auto-trigger, 32 pretrigger samples and a delay of 960 samples. Timed
short runs used 2,097,152 segments per repeat, with two or three repeats as
recorded in the raw reports.

| Workload | Submission | Batch | Median MiB/s | Max sampled fill | Median first usable poll |
|---|---|---:|---:|---:|---:|
| 512 average, continuous | Ordinary | 64 | 1,754 | 37.5%, growing | 148.68 ms |
| 512 average, continuous | Ordinary | 128 | 2,368 | 6.2% | 110.79 ms |
| 512 average, continuous | Replay | 64 | 2,368 | 6.2% | 108.03 ms |
| 1,248 all correlators, triggered | Ordinary | 64 | Overrun | 87.5% before error | No result |
| 1,248 all correlators, triggered | Ordinary | 128 | 3,062 | 6.2% | 219.34 ms |
| 1,248 all correlators, triggered | Replay | 64 | 3,063 | 6.2% | 219.32 ms |
| 1,248 all correlators, triggered | Ordinary | 1,024 | 3,063 | 6.2% | 227.48 ms |

Two 8,388,608-segment batch-64 replay runs completed for each workload. The
continuous tests sustained 2,380.25 MiB/s for 6.88 s per run. Triggered tests
sustained 3,071.15 MiB/s for 13.00 s per run. Max sampled fill stayed at 6.2%,
with no observed overrun or timeout. Median/p99/worst poll stalls were
0.27/0.70/0.78 ms for continuous average in the longer runs. All timed
configurations restored the saved card settings and returned the card to idle.
Raw results are `build/roadmap-m11-fifo-*.json`.

Replay at batch 64 kept up in both configurations. Batch 128 was the smallest
stable ordinary submission tested for both. Faster notifications produced little improvement
in the first usable result at the fixed 131,072-segment polling interval.
The all-correlator control at batch 1,024 showed little throughput benefit
and a higher memory cost. Smaller batches, additional layouts and resampling
factors, counted external triggers, and analog sample order remain open for
hardware validation.

#### Smaller notifications, 2026-12-08

The follow-up reused the M10 Release graph binary and alternated submission
order. Each short capture requested 2,097,152 segments, with two repeats
unless an acquisition error ended the case. The FIFO held 4,096 segments
and live getters ran every 131,072 segments. The two original workloads
kept their previous sample rates, layouts, modes and resampling.

| Workload | Submission | Batch | Median MiB/s | Maximum sampled fill |
|---|---|---:|---:|---:|
| 512 average, continuous | Replay | 16 | Overrun | 87.5% before error |
| 512 average, continuous | Replay | 32 | 1,508 | 56.2%, growing |
| 512 average, continuous | Replay | 64 | 2,368 | 6.2% |
| 512 average, continuous | Ordinary | 64 | 1,706 | 43.7%, growing |
| 512 average, continuous | Ordinary | 128 | 2,368 | 6.2% |
| 1,248 all correlators, triggered | Replay | 32 | 2,404 | 68.7%, growing |
| 1,248 all correlators, triggered | Replay | 64 | 3,063 | 6.2% |
| 1,248 all correlators, triggered | Ordinary | 64 | Overrun | 87.5% before error |
| 1,248 all correlators, triggered | Ordinary | 128 | 3,063 | 6.2% |

Batch 64 remains the smallest sustainable power of two measured with replay
for these two workloads. Batch 128 remains the smallest sustainable ordinary
batch. The triggered notification must be 4,096-byte aligned with this
configurable host ring. At 1,248 samples and four channels, batch 32 is the
smallest aligned power of two. At 512 samples, ordinary batches 8, 16 and 32
and replay batch 8 also overran. See `build/roadmap-m11-small-*.json` for raw
repeats, FIFO trend, startup and getter timings, and restored card settings.

At batch 64, dividing graph setup time by the warmed synthetic time saved
per batch gives about 4 batches for each average workload and 38 for
1,248 all correlators. This estimate excludes first launch and FIFO arrival
time. For 262,144 pinned synthetic segments, the 512 average case used
234 → 63 ms of median process CPU time and 16 MiB of sampled incremental
device allocation on each path. The 1,248 all-correlator case used 641 → 266 ms
and 158 → 286 MiB. At batch 64 with replay, median/p99/worst live getter
stalls were 0.27/0.46/0.49 ms for 512 continuous and 16.37/20.88/22.24 ms
for 1,248 triggered. The medians for the first usable poll were 109.47 and
230.32 ms with replay, versus 107.97 and 221.54 ms with ordinary batch 128.

#### Counted external triggers with smaller batches, 2026-12-08

The same Release module ran two bursts of 8,388,608 edges per row and
submission path. The HDAWG MARK 5 drove Spectrum EXT0 with rising-edge
triggering at +1,000 mV. The Spectrum reported 1.25 GS/s per channel on
the 10 MHz external reference. Each segment contained 1,248 samples
with 32 pretrigger samples and zero delay. The four int8 channels,
factor 1, all-correlator mode, 19.5 MiB host FIFO and 131,072-segment
polling cadence were identical across paths.

| Programmed triggers/s | Segment duty cycle | Median MiB/s, ordinary 128 | Median MiB/s, replay 64 | Max sampled fill on either path |
|---:|---:|---:|---:|---:|
| 641,025.64 | 64.00% | 3,050.82 | 3,050.88 | 6.2% |
| 657,894.74 | 65.68% | 3,128.43 | 3,128.83 | 6.2% |

The Spectrum counter and completed GPU segment count matched every burst.
Both G1 identities were exact, with no overruns or timeouts. FIFO samples
stayed at or below 6.2%, including after the getters. At 657,894.74/s,
ordinary median/p99/worst getter stalls were 16.31/18.16/18.57 ms. Replay
gave 16.73/19.40/19.68 ms. These pairs support replay for the smaller
notification at this rate and ordinary submission for the same throughput.
657,894.74/s is the highest measured external-trigger rate with matching
counts and steady fill. The earlier 681,818.18/s measurements accumulated
backlog under their tested configuration.

Use `tools/check_external_trigger.py --batch 64 --cuda-graphs` to select the
replay workload. Both instruments' saved settings were restored and
verified, and the Spectrum returned to idle. The HDAWG diagnostic remained
loaded and disabled. Reports are `build/roadmap-m11-counted-{graph-b64,ordinary-b128}.json`.

#### Additional continuous workloads, 2026-12-08

The same fixed ring and polling policy was used within each workload.
These batch limits describe FIFO throughput with periodic readback.

| Workload | Actual ADC rate per channel | Factor | Smallest tested ordinary batch that kept up | Smallest tested replay batch that kept up |
|---|---:|---:|---:|---:|
| 256 samples, one complex field, average | 1.25 GS/s | 2 | 256, 2,341 MiB/s | 256, 2,369 MiB/s |
| 2,048 samples, two complex fields, average and G1 | 625 MS/s | 4 | 32, 2,379 MiB/s | 16, 2,380 MiB/s |

Both one-field paths reached 6.2% fill at batch 256 in two 8,388,608-segment
runs. Both accumulated backlog at batch 128. Ordinary batch 512 also held
fill at 6.2% and reached 2,368 MiB/s. The four-channel G1 runs each
captured 2,097,152 segments in about 6.88 s, with maximum fill 6.2% at the
listed batches. Ordinary batch 16 and replay batches 4 and 8 overran.
Reports are `build/roadmap-m11-{small,extended}-*.json`.

#### Long weak-signal accuracy, 2026-12-08

The independent NumPy reference used 4,194,304 segments in three distinct
input intervals and a background subtraction that leaves an average of
approximately 0.001 + 0.002i mV. At 2,048 samples, factor 4 and average plus
G1, ordinary and graph submission gave identical errors at each tested
batch. The comparison used the existing `rtol=3e-5, atol=3e-4`.

| Batch | Max average error (mV) | Max main G1 error (mV²) | Both outputs within tolerance |
|---:|---:|---:|---:|
| 16 | 1.31e-3 | 1.97e-3 | No |
| 32 | 6.01e-4 | 1.02e-3 | No |
| 64 | 6.25e-5 | 4.92e-4 | No |
| 128 | 5.86e-5 | 2.48e-4 | Yes |
| 256 | 5.01e-5 | 1.31e-4 | Yes |
| 1,024 | 3.34e-5 | 7.04e-5 | Yes |

The M9 build reproduced the batch-16 failure. The longer chain of FP32
accumulations at small batches is consistent with the increase in error on
both submission paths. For this long G1 workload, batch 128 is the smallest
tested batch that met both the FIFO and numerical checks. Reports are
`build/roadmap-m11-weak-diagnostic-*.json`.

The same long input also checked the average output for the two averaging
workloads and average plus main G1 for the 1,248 all-correlator workload.
The 256-sample one-field average passed at batch 256 on both paths
(maximum error 4.44e-5 mV). The 512-sample average passed with ordinary
batch 128 and replay batch 64 (maximum errors 6.41e-5 and 5.37e-5 mV).
For the 1,248 all-correlator workload, ordinary batch 128 passed the
average and main G1 checks. Replay batch 64 passed the average check
but exceeded the main G1 tolerance. Maximum G1 errors were 5.48e-4 mV²
and 9.32e-4 mV², respectively. The tolerance includes a relative term.
Keep batch 128 ordinary for this tested long weak-signal workload.
Use replay batch 64 for 512-sample averaging when smaller notifications
matter. For the one-field workload, ordinary batch 256 already kept up.
See `build/roadmap-m11-weak-workloads.json`.

Import, ordinary and replay synthetic smoke tests passed. The pinned CPU
reference passed for both layouts with factors 1/2/4, with all 27 output
hashes matching M9. The Release module and default submission path were
the same throughout the FIFO comparisons.

### [x] 12. Test stream count and overlap

Compare 1, 2 and 4 streams at fixed batch, then retune batch. Generalize the
four-input reductions and stream indexing first. Check rounding, memory and
reuse. Consider separate copy scheduling only if traces show blocking behind
previous computation. Protect both DMA ownership and device input reuse.
Repeat the long weak-signal check because stream count changes the number
of FP32 updates accumulated per stream.

#### Stream-count comparison, 2026-12-08

The Release build accepts `-DAVERAGEFIELD_CUDA_STREAMS=1`, `2`, or `4`.
Four remains the default. Each stream has its own buffers, plans, copy event,
accumulators and optional graph. All getters reduce the active streams in
stream-index order. The copy event still marks H2D completion on the
processing stream, so DMA buffer release and device input reuse retain
their existing ordering.

The RTX 5090 comparison used MSVC 19.44, CUDA 13.0.48, Python 3.13.13 and
driver 580.97. Five warmed runs processed 262,144 pinned synthetic segments
per case through GPU completion. Both workloads used four int8 channels and
resampling factor 1. Memory is the sampled device allocation increase before
readback. Timing excludes getters.

| Workload | Submission | 1 stream, MiB/s · MiB | 2 streams, MiB/s · MiB | 4 streams, MiB/s · MiB |
|---|---|---:|---:|---:|
| 512 / 256 average | Ordinary | 4,208 · 18 | 6,320 · 22 | 7,024 · 32 |
| 512 / 256 average | Replay | 5,004 · 18 | 10,787 · 22 | 18,702 · 32 |
| 1,248 / 1,024 all correlators | Ordinary | 5,034 · 130 | 6,301 · 228 | 6,369 · 424 |
| 1,248 / 1,024 all correlators | Replay | 5,236 · 162 | 6,374 · 292 | 6,412 · 552 |

Two and four streams had overlapping repeat ranges in the fixed
1,248-sample cases. At batch 1,024, the two-stream build used 46–47% less
sampled device memory. For 512-sample replay, four streams were 1.73× faster
than two at batch 256. At batch 512 the sweep reached about 22 GiB/s with
either two or four streams in that average workload.

All three Release builds passed import and synthetic smoke tests on ordinary
submission and replay. The nine-batch independent reference passed across
both layouts and factors 1/2/4, including concurrent readback, reset and
free checks. Worst short-reference errors across the six stream/submission
combinations were 1.44e-6 mV for the average field, 1.22e-5 mV² for main G1,
and 3.51e-4 in cross-spectrum units. The four-stream build reproduced all
27 M9 output hashes. One and two streams produced different hashes within
the reference tolerances, as expected from the changed accumulation order.

Sweeping batch sizes 64 through 4,096 put the two-stream replay build within
about 2% of four-stream replay at the best tested 512-sample throughput
(25,179 versus 25,663 MiB/s at batch 4,096). At batch 64 the same workloads
measured 3,510 versus 7,872 MiB/s. At 1,248 samples with all correlators,
two-stream replay was within 2% of four streams at batch 512. After GPU
completion, main G1 medians at batch 1,024 were 3.96–4.21 ms across builds
and paths. The three other G1 matrices took 11.21–12.12 ms.

The 4,194,304-segment weak-subtraction case at 1,248 samples, factor 1 and
batch 1,024 passed on all replay builds. With one, two and four streams, the
maximum average errors were 6.48e-5, 6.30e-5 and 4.21e-5 mV. The maximum main
G1 errors were 5.48e-4, 2.81e-4 and 2.09e-4 mV². This case uses average plus
main G1 and the same CPU reference and tolerance as M11. Reports are
`build/roadmap-m12-weak-graph-s*.json`.

At smaller replay batches the same reference measured the following.

| Batch | Two streams, maximum G1 error (mV²) | Four streams, maximum G1 error (mV²) | Both average and G1 pass |
|---:|---:|---:|---|
| 64 | 1.85e-3 | 9.32e-4 | Neither |
| 128 | 9.32e-4 | 5.48e-4 | Four streams |
| 256 | 5.48e-4 | 2.46e-4 | Both |

Nsight Systems profiled ordinary submission at 1,248 / 1,024 all
correlators for 65,536 pinned segments. Summed copy-event wait is host API
wall time. Submit-to-copy delay includes stream ordering and driver scheduling.

| Streams | GPU span (ms) | GPU idle (ms) | H2D copies overlapping a kernel | Median submit-to-copy delay (µs) | Summed copy-event wait (ms) |
|---:|---:|---:|---:|---:|---:|
| 1 | 62.48 | 7.01 | 0 / 64 | 774 | 53.25 |
| 2 | 44.47 | 1.89 | 61 / 64 | 485 | 30.59 |
| 4 | 43.05 | 0.26 | 63 / 64 | 167 | 28.26 |

The copies themselves took about 182 µs each at the median. Four streams
already overlapped nearly all copies with processing in this trace. The
two-stream synthetic throughput was close to four while using less memory.
Keep the existing copy scheduling for these builds. Reports and SQLite
exports use the `build/roadmap-m12-trace-s*` prefix.

The Spectrum tests used four int8 channels, factor 1, two captures of
4,194,304 segments per successful case and readback every 131,072 segments.
The host ring held 4,096 segments for each workload. Continuous capture ran
at 625 MS/s per channel. Triggered capture used the internal 1.25 GS/s clock,
software auto-trigger, 32 pretrigger samples and a delay of 960 samples.

| Workload and submission | 1 stream, MiB/s | 2 streams, MiB/s | 4 streams, MiB/s |
|---|---:|---:|---:|
| 512 / 64 average, continuous replay | Overrun | 2,378.82 | 2,376.25 |
| 1,248 / 64 all correlators, triggered replay | Overrun | 3,058.46 | 3,068.33 |
| 1,248 / 128 all correlators, triggered ordinary | — | 3,067.25 | 3,067.61 |

Both one-stream batch-64 runs reached 93.7% sampled fill before overrun.
Every successful run reached at most 6.2% fill, reported no timeout or
overrun, and completed the requested count. Both G1 identities were exact
after each successful all-correlator run. At batch 64, two- and four-stream
triggered replay had maximum getter stalls of 23.22 and 21.02 ms, respectively.
The benchmark verified that saved settings were restored and the card was
idle after each case. Reports are `build/roadmap-m12-fifo-*.json`.

With larger replay batches the one-stream build reached 2,376.14 MiB/s on
512-sample continuous averaging at batch 128, and 3,066.74 MiB/s on
1,248-sample triggered all correlators at batch 512. The two-stream build at
batch 256 reached 3,057.90 MiB/s in the triggered case. Fill stayed at or below
6.2% in all six retuned captures with the same ring and polling cadence. The
one-stream batch-512 weak-subtraction case passed the same average and main
G1 tolerances with a maximum G1 error of 5.48e-4 mV².

Keep four streams and ordinary submission as defaults. At 1,248 samples for
the tested long weak-signal input, four streams with ordinary batch 128 meet
both checks. The measured replay alternatives are two streams at batch 256
or one stream at batch 512 when more segments per notification are acceptable.
Treat the batch-64 FIFO results as transfer and processing capacity evidence.
Continuous sample ordering still requires the analog check in M16.

The builds are `build/roadmap-m12-s{1,2,4}` from `687dab5a` plus the working
tree. Raw fixed and swept repeats, readback timings, and module hashes are
in `build/roadmap-m12-{ordinary,graph}-s*-l*-{fixed,sweep}.json`. Use
`--processing-streams` with `tools/benchmark_pipeline.py` to match the
build when timing first replay across streams.

### [x] 13. Improve long-trace matrix throughput

Profile M9 at 2,048 and 4,096 samples. Compare current Cgemm3m with Cgemm
and supported full-FP32 algorithms at identical shapes, adjoints and accumulation
semantics. Track workspace and weak-signal error. Keep reduced precision a
separate scientific decision. Graphs cannot remove quadratic matrix work.

#### M9 long-trace profile, 2026-12-08

Nsight Systems profiled 65,536 warmed segments per length, using four int8
channels, batch 1,024, factor 1, all correlators and pageable synthetic input.
At 2,048 samples, GEMM and its scaling kernels used 112.38 ms of summed
kernel time (74.35%). At 4,096 samples, they used 463.14 ms (85.34%).
GPU activity spanned 118.72 and 496.16 ms, respectively. Summed kernel time
includes overlapping kernels on the four streams. The traces and SQLite
exports use the `build/roadmap-m13-trace-m9-*` prefix.

#### FP32 backend comparison, 2026-12-08

The four Release builds use the M12 working tree at `687dab5a`, four streams
and ordinary submission. The only candidate change is the active G1 GEMM call.
The main G1 still uses a conjugate transpose on the right operand, and
annihilation uses a plain transpose. Each call accumulates into the same
complex64 matrix with the existing alpha and beta. The alternatives are
`cublasCgemm` and `cublasGemmEx` with `CUDA_C_32F` matrices and default
algorithm selection under `CUBLAS_COMPUTE_32F` and
`CUBLAS_COMPUTE_32F_PEDANTIC`. Candidate runs set `NVIDIA_TF32_OVERRIDE=0`
and use CUDA 13.0.48, MSVC 19.44, Python 3.13.13 and RTX 5090 driver 580.97.
[cuBLAS 13.0 documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cublas/index.html)

The throughput comparison uses pinned synthetic input, four int8 channels,
factor 1, all correlators and five repeats of 262,144 segments per case.
Timing starts after eight warm-up batches and runs through GPU completion.
Readback is timed separately. The backend order reverses at the second length.

Median raw-input MiB/s (min–max across five repeats), rounded to whole MiB/s:

| Samples / batch | Cgemm3m | Cgemm | GemmEx FP32 | GemmEx pedantic FP32 | Sampled device increase, every backend |
|---|---:|---:|---:|---:|---:|
| 2,048 / 256 | 3,834 (3,821–3,930) | 3,834 (3,824–4,008) | 3,832 (3,804–3,963) | 3,849 (3,814–3,976) | 412 MiB |
| 2,048 / 1,024 | 3,958 (3,955–4,118) | 3,957 (3,957–4,128) | 3,949 (3,937–4,142) | 3,950 (3,943–4,257) | 738 MiB |
| 4,096 / 256 | 1,906 (1,905–1,911) | 1,907 (1,906–1,917) | 1,907 (1,903–1,918) | 1,909 (1,908–1,921) | 1,292 MiB |
| 4,096 / 1,024 | 1,985 (1,970–1,987) | 1,985 (1,971–1,987) | 1,986 (1,956–1,990) | 1,985 (1,975–1,990) | 1,954 MiB |

No candidate improved the matched median by more than 0.4%. At batch 1,024,
the existing backend processed about 506,629 segments/s at 2,048 samples and
127,016 segments/s at 4,096. At the longer length its 1,985 MiB/s synthetic
rate is below the 2,384 MiB/s raw arrival budget of four int8 channels at
625 MS/s per channel. The memory figures are sampled total device increases
and include library-managed allocations. Library workspace was not measured
independently. The existing backend's median main and other G1 getter times
were 9.91 and 31.83 ms at 2,048 samples, and 40.72 and 122.31 ms at 4,096.
These reads occurred after processing.

Pinned candidate profiles covered 65,536 warmed segments per length at
batch 1,024. All four entry points showed the same short kernel names and
counts, with 128 `cgemm_largek` calls and 128 `scal_kernel` calls. GPU spans
ranged from 118.70–121.01 ms at 2,048 samples and 495.27–503.53 ms at
4,096. See `build/roadmap-m13-profiles.json` for the individual kernel and
span durations.

All four builds passed import and synthetic smoke tests, including CUDA Graph
replay. The independent complex128 reference exercised nine distinct batches,
stream reuse, both channel layouts, factors 1/2/4, calibration, filtering,
phase, subtraction and every output. The checked output hashes matched M9
exactly. Maximum absolute errors were 1.16e-6 mV for the average, 1.22e-5 mV²
for main G1, and 3.51e-4 in cross-spectrum units. The relative-plus-absolute
tolerance was `rtol=3e-5, atol=3e-4`. Array ownership and concurrent readback
with reset and free also passed.

The weak-subtraction check used 4,194,304 segments per length, batch 1,024,
factor 1 and average plus main G1. The backends gave identical maximum
absolute errors in each test. At 2,048 samples, errors were 8.08e-5 mV and
2.22e-4 mV². At 4,096 samples, they were 7.87e-5 mV and 2.22e-4 mV².
All eight runs passed the same relative-plus-absolute tolerance.

Raw repeats, memory samples, readbacks and module SHA256 values are in
`build/roadmap-m13-{3m,cgemm,ex32,pedantic}-l*.json`. Identity and weak tests use
the `build/roadmap-m13-identity-*` and `build/roadmap-m13-weak-*` prefixes.
The experimental source patch is `build/roadmap-m13-gemm.patch`. The build
and benchmark scripts are `build/roadmap-m13-build.cmd` and
`build/roadmap-m13-benchmark.ps1`.

Keep the existing `cublasCgemm3m` path. The temporary source changes were
removed after building the comparison binaries. All M13 work used
synthetic input. The consumer extension was not deployed.

### [x] 14. Reduce stalls during frequent readback

Measure final-only and periodic polling at equal completed segment counts.
If getters limit capture, test event-ordered snapshots with separate storage.
Freeze the denominator with the data, account for extra memory and verify
owned Python arrays remain valid through reset and subsequent acquisition.

#### Matched continuous FIFO runs, 2026-12-08

The Spectrum ran four int8 channels at an actual 625 MS/s per channel from
its internal PLL, with 200 mV range, 32 pretrigger samples and a 64 MiB
pinned FIFO ring. The GPU used four streams, ordinary submission, 2,048
samples per segment, batch 1,024, factor 1 and all correlators. Each row
reports two requested captures of 2,097,152 segments per path. Every
successful capture completed that count, excluding final readback from
throughput. Each periodic poll materialized all configured output arrays.

| Poll interval in batches | Existing getters, MiB/s | Host reconstruction snapshot, MiB/s | GPU reconstruction snapshot, MiB/s |
|---:|---:|---:|---:|
| Final only | 2,379.73–2,379.85 | — | — |
| 128 | 2,379.79–2,379.99 | 2,340.89–2,353.32 | 2,366.14–2,369.98 |
| 64 | 2,380.02–2,380.04 | — | 2,369.48–2,369.71 |
| 32 | 2,379.92–2,380.01 | — | 2,363.23–2,369.81 |
| 16 | Overrun at 912–1,088 batches | Overrun at 336–448 | Overrun at 944–1,456 |
| 4 | Overrun at 144–172 batches | Overrun at 80–92 | Overrun at 152–156 |

Successful short runs had a maximum sampled fill of 6.2% and exact final G1
identities. At interval 32, median/p99/worst blocking time was
45.20/59.21/60.21 ms for the existing getters and 47.84/68.91/85.16 ms
for GPU reconstruction. For snapshots, blocking time sums the poll work and
the later collection call. Collection happens after the next acquisition
chunk. All runs restored the saved card settings and verified idle status.

#### Longer continuous runs

The 8,388,608-segment check used the same workload and existing getters.
At 32 batches per poll, all segments completed in 29.15 s at 2,248.04 MiB/s,
with exact final G1 identities. The sampled FIFO fill medians by quarter
rose from 6.2% to 12.5%, 31.2% and 68.7%. Peak sampled fill reached 93.7%.
The median/p99/worst poll times were 48.55/81.26/81.56 ms. These results
rule out a steady acquisition claim at that cadence.

With the same segment count, final-only and 64-batch polling sustained
2,383.14 and 2,383.15 MiB/s over 27.50 s. Both held sampled fill at 6.2%
throughout, completed all batches and produced exact final G1 identities.
At the 64-batch cadence, 127 live polls had median/p99/worst blocking times
of 46.32/82.69/91.47 ms. Use 64 batches (65,536 segments, about 215 ms of
input) as the fastest tested cadence with steady fill in the longer run.
This result applies to the measured card, ring size, workload and output
set. Raw results are in `build/roadmap-m14-fifo-p*-long-r1.json`.

#### Event-ordered snapshot prototypes

Each processing stream records a fence at the requested batch count. A
separate stream waits on those fences, reduces the two independent G1
matrices using the frozen batch denominator, and signals when processing
can update the accumulators again. The device-to-host copy then runs from
separate storage. The host prototype stages 64 MiB each of device and
pinned host memory and derives the transpose and conjugate transpose in
NumPy. The GPU prototype uses tiled transposes and stages all four matrices
in 128 MiB each of device and pinned host memory. Both copy into an owned
NumPy array at collection. The other live readbacks still use their
existing getters.

Both Release prototypes passed import and synthetic smoke. Their snapshot
test matched the existing getters bit for bit and passed an independent
complex128 reference at `rtol=3e-5, atol=3e-4`. Across resampling factors
1/2/4, ordinary submission and graph replay, the snapshots retained the
original nine-batch values after additional acquisition and reset. Returned
arrays survived a later snapshot and freeing the measurer. The largest
absolute matrix error was 9.23e-5 mV² in the 2,048-sample, batch-1,024
case.

Keep the existing readback path. Both prototypes required more memory
and neither established a faster sustainable polling interval. The
experimental API and CUDA changes were removed from the working source.
Raw timings, fill samples, final identities, settings and module hashes
use the `build/roadmap-m14-{fifo,snapshot,gpu}-p*` prefixes. Trial source
patches are `build/roadmap-m14-{snapshot,gpu}.patch`. Continuous sample
ordering remains open in M16.

### [x] 15. Evaluate FFT integration

If FFT-adjacent memory passes still dominate, compare the current fused kernels
with supported cuFFT LTO callbacks on Windows. Check transform sizes, toolkit
dependencies, graph compatibility, plan creation cost, custom complex windows,
nonzero IF and FFT normalization. Retain the simpler path when gains are marginal.

#### Windows cuFFT LTO comparison, 2026-12-08

The Release baseline uses the four-stream M12 build. Pinned Nsight Systems
runs captured 65,536 warmed segments per workload, with four int8 channels,
factor 1 and ordinary submission. Percentages use summed CUDA kernel time.
Concurrent work can overlap.

| Samples / batch / mode | Window multiply | Post-FFT processing | FFT kernels | GEMM and scaling |
|---|---:|---:|---:|---:|
| 512 / 256 / average | 16.8% | 20.8% | 51.9% | — |
| 1,248 / 1,024 / all correlators | 3.8% | 6.0% | 12.7% | 69.0% |
| 2,048 / 1,024 / average | 15.3% | 39.4% | 34.4% | — |
| 4,096 / 1,024 / all correlators | 1.6% | 3.2% | 6.2% | 85.1% |

Two prototypes use a cuFFT store callback to multiply each forward FFT
output by its complex window coefficient. The combined prototype also
moves inverse-FFT normalization, downconversion, subtraction and average
accumulation into one inverse FFT store callback per active field at
factor 1. At factors 2 and 4, neighboring samples still use the existing
post-FFT kernel. The cross-spectrum FFTs use their existing plans.

The callbacks run under CUDA 13.0.48 on the RTX 5090 (driver 580.97).
The Windows dynamic dependency lookup uses `nvJitLink` and `NVRTC` from
the CUDA 13.0 `bin/x64` directory. The working fatbin build used
`nvcc -gencode=arch=compute_120,code=lto_120 -dc -fatbin`. Each callback
plan attaches its callback before `cufftMakePlan1d`. Planning failures fall
back to the existing plan and kernel.
[cuFFT 13.0 callback documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cufft/index.html#cufft-callback-routines)

Median synthetic throughput in raw-input MiB/s, from five repeats of
262,144 segments timed through GPU completion:

| Samples / batch / mode | Ordinary, baseline → window → combined | Graph replay, baseline → window → combined |
|---|---:|---:|
| 512 / 256 / average | 7,044 → 7,898 → 10,044 | 18,791 → 18,136 → 18,807 |
| 1,248 / 1,024 / all correlators | 6,406 → 6,254 → 6,101 | 6,372 → 6,211 → 6,124 |
| 2,048 / 1,024 / average | 25,465 → 25,939 → 25,716 | 25,436 → 25,590 → 25,429 |
| 4,096 / 1,024 / all correlators | 1,990 → 2,005 → 2,015 | 1,991 → 1,993 → 2,008 |

The combined path improved the 512-sample ordinary case by 42.6%, with
five repeats ranging from 9,592 to 10,198 MiB/s versus 6,662 to 7,173 MiB/s
for the baseline. Its replay median changed by 0.1%. At 1,248 samples
with all correlators, the combined path was 4.8% slower with ordinary
submission and 3.9% slower with replay. Extra sampled device use was
40 MiB for the window-only variant and 120 MiB for the combined variant
for this workload on both submission paths.

The candidate traces confirm that the forward callback removes the window
kernel and that the combined path at factor 1 also removes the post-FFT
kernel. The combined profiler runs had wider GPU spans at 1,248 and 2,048
samples than the unprofiled completion times imply. The table uses
unprofiled runs to compare throughput.

Repeated construction at 512 / 256 in average mode took 4.2 ms for
the baseline, 504 ms with the window callback and 1,234 ms with both
callbacks (median of three constructions after the first in each process).
Construction includes allocation, CUDA synchronization and all per-stream
plans. It is measured separately from graph capture and warmed execution.
At 512 / 256, graph setup was 0.218, 0.147 and 0.126 ms, respectively.

Both callback candidates passed Release smoke and graph smoke for both
layouts, valid modes and resampling factors 1/2/4. The 36-sample independent
complex128 checks passed `rtol=3e-5, atol=3e-4` with both custom complex
windows and rectangular filtering. These tests used nine distinct batches,
stream reuse, nonzero IF and a subtraction trace. The 4,194,304-segment
weak-subtraction checks at 1,248 / 1,024 with replay also passed. Baseline,
window and combined main G1 errors were 2.09e-4, 2.22e-4 and 1.63e-4 mV².

At 1,248 samples with a complex window and nonzero IF, the independent
cross-spectrum comparison exceeded that tolerance in all three builds.
At factor 1, there were 68, 70 and 69 bin violations, respectively, out of
1,248. The baseline maximum absolute error was 0.300 in the unnormalized
cross-spectrum units. Across factors 1/2/4, direct candidate comparisons
to the baseline stayed within the same tolerance. The largest observed
candidate deltas were 1.94e-5 mV² for main G1 and 0.0387 for the
cross-spectrum. The 1,248-sample reference diagnostics record the
cross-spectrum errors and counts for each factor.

#### Batch-64 continuous FIFO check

The hardware comparison used 512 samples, four int8 channels at an actual
625 MS/s per channel, ordinary submission, average mode, factor 1, an
8 MiB host ring and live getters every 131,072 segments. Each run requested
8,388,608 segments. At batch 64, the baseline overran in both runs after
81,920 and 83,968 completed batches. The combined callback completed both
runs at 2,124.21 and 2,127.19 MiB/s. Its quarter-median fill rose to 43.7%
and peak sampled fill reached 50.0% in each run. The ordinary baseline
at batch 128 completed the same count at 2,379.74 MiB/s and held sampled
fill at 6.2%. Replay at batch 64 already has steady-fill evidence in M11.
All five runs restored the saved card settings and verified idle status.

Keep the existing FFT plans and fused kernels. The callbacks improved
the ordinary short-trace synthetic case and extended its batch-64 FIFO
runs, while adding plan latency and offering no faster steady FIFO
configuration for the measured workloads. The experimental source changes
were reverted after the prototype builds.

Raw benchmarks and hashes are in `build/roadmap-m15-{baseline,callback,combined}-*.json`.
Trace summaries are in `build/roadmap-m15-profiles.json` and FIFO reports
use `build/roadmap-m15-fifo-*`. The prototype patches are
`build/roadmap-m15-{callback,combined}.patch`. Forward-only callback
sources are preserved in `build/roadmap-m15-forward-source/`. The
combined sources are `build/roadmap-m15-window.cu` and
`build/roadmap-m15-window-info.h`.

### [ ] 16. Verify continuous samples and refine triggered limits

Feed a distinguishable analog sequence into the Spectrum. Check raw ordering
across notifications and ring wraps beyond onboard buffering. Report missing,
duplicated and reordered samples. Separately specify phase and filtering across
block boundaries if experiments require continuous DSP. For triggered capture,
test longer counted runs between 641k and 682k/s with representative readback.
Require matching counts and steady fill. Record actual sample rate and duty cycle.

The M11 counted-burst follow-up tests 641,025.64 and 657,894.74
triggers/s with representative readback. The analog sequence is still needed.

### Validation for every candidate

Use [README_BUILD.md](README_BUILD.md), the Release presets and the verification
commands below. Keep raw repeats and hashes. Time unprofiled runs through GPU
completion, with final readback reported separately. Use CUDA events for stage
timing. Record toolchain, input, mode, segment rate, MiB/s, memory, errors and
fill trends. Keep the scientific workload fixed for each comparison.

Compare every output against M9 and an independent CPU calculation. Include
distinct consecutive batches, stream reuse, chunking, partial completion, reset,
setter changes between runs, subtraction clearing and long weak-signal averages.
Report absolute and relative errors. Recheck phase, channel order, matrix axes
and denominators. Keep deployment separate from build and validation.

---

## Earlier baselines

The remaining sections preserve measured history. Statements about pending
work refer to the milestone being described. Use the current state above for
decisions and the later counted tests for external-trigger acceptance.

Windows 11 Pro, NVIDIA 580.97, CUDA 13.0.48, MSVC 19.44, Python 3.13.13 in
`qom`. The card negotiated its maximum PCIe Gen 2 x8 link and 256-byte payload.
Pinned host-to-GPU copies measured about 26,600 MiB/s. The card sustained about
3,290 MiB/s in the best stable four-channel triggered tests. Improving GPU work
helps when processing or readback limits acquisition.

### Hardware baseline

Internal clock, software auto-trigger, 8-bit samples, 1,248 samples per block,
batch 1,024, no resampling, identity calibration/filter, zero IF, readback after
capture. These are finite runs. Stable means no observed overrun or accumulating
FIFO backlog. External pulse acceptance and sample-level continuity remain unverified.

| Workload | Highest stable setting tested |
|---|---|
| Triggered, 2 channels at 1.25 GS/s each, average | 946k segments/s |
| Triggered, 4 channels at 1.25 GS/s each, average or average_g1 | 691k segments/s |
| Same, all_correlators | 645k segments/s for 31 s |
| Continuous, 2 channels, average | 1.25 GS/s per channel |
| Continuous, 4 channels, all three modes | 625 MS/s per channel |
| Continuous, 4 channels at 1.25 GS/s each | DMA-only overrun, requires 4,768 MiB/s |

At higher auto-trigger rates some runs completed while card memory filled. For
all_correlators the delay-960 test stayed at or below 6.2% sampled fill. Delay
928 reached 25% and delay 896 reached 56.2%. Delay is in samples and moves the
measurement window. Never copy these timing settings blindly into experiments.
Read back the actual sample rate. A 750 MS/s request rounded to 625 MS/s.
Continuous capture was processed in independent blocks. Continuous phase and
filter boundary handling would require a separate scientific specification.

### Variable-length baseline

51 synthetic cases, four channels, no resampling, 65,536 repeated segments per run,
three warmed repeats, median elapsed through GPU completion. Pageable input differs
from pinned hardware FIFO input. Read time sums separate getter medians.

| Samples | All correlators MiB/s, batch 256 | Batch 1024 | Batch 4096 | All getters ms, batch 1024 |
|---:|---:|---:|---:|---:|
| 256 | 818 | 3157 | 8348 | 2.3 |
| 512 | 1715 | 5664 | 7403 | 9 |
| 1024 | 3155 | 4162 | 3954 | 62 |
| 1248 | 2924 | 3669 | 3280 | 82 |
| 2048 | 1937 | 2026 | 1955 | 210 |
| 4096 | 962 | 995 | untested | 842 |

At length 1248, batch 1024, matrix multiplication took 71.5% of summed kernel
time in all_correlators and 56.0% in average_g1. Kernels overlap. These percentages
do not predict elapsed speedup. Test each change separately.

## Completed milestones

Run each candidate against the preceding accepted build with the same input,
physical settings and readback cadence. Keep the original baseline for cumulative
comparisons. Record raw repeats, artifact hashes, completed segments, numerical
errors and memory samples. Where hardware rate limits mask GPU effects, pair
hardware capture with a synthetic completion benchmark.

| Milestone | Measure before and after each change |
|---|---|
| 1. Acquisition accounting | Count accepted batches on normal completion, timeout and overrun. Measure triggered and continuous throughput and sampled fill. Time Release CUDA checks separately. |
| 2. Batch selection | Compare legal batch sizes at fixed average count. Report acquisition rate, GPU completion, latency, memory and long-average error. Confirm recommendations with pinned FIFO input. |
| 3. Matrix products | Time removal of redundant GEMMs and the cuBLAS adjoint change independently. Track device memory, all getters and CPU-reference agreement. |
| 4. Readback | Measure each getter and end-to-end acquisition under the same polling cadence, including worst stalls, FIFO fill and snapshot agreement. |
| 5. Memory traffic | Isolate factor-one copy removal and each fusion. Record GPU completion, achieved bandwidth where profiled, memory and weak-signal error by resampling factor. |
| 6. FIFO buffering | Sweep notification capacity at fixed batch size and readback schedule. Record pinned memory, fill trends, stalls and overruns. |
| 7. Launch overhead | Measure CPU dispatch gaps first. If warranted, compare graphs against the preceding build with identical plans, batch sizes and outputs. |
| 8. Downconversion coefficient storage | Store coefficients for a single segment. Compare device memory, GPU completion, pinned FIFO polling and nonzero-IF CPU-reference errors. |
| 9. FFT filter window storage | Store one window shared across segments. Benchmark the multiply kernel and preserve cutoff-based and custom complex filter behavior. |

### [x] 1. Make acquisition results trustworthy

- Read `digitizer.cpp/.h`, `measurement.cu/.cuh`, `binding.cpp` and the consumer
  wrapper before changing behavior. Inspect `Digitizer::launchFifo` and
  `Measurement::measureBatches`. Overruns can restart silently from Python's
  perspective. Timeouts can credit requested batches that never completed.
- Propagate actual completed batches, stop reason, timeout and overrun counts.
  Make any discontinuity visible. Define partial-result and restart semantics
  explicitly. Never label a restarted run gapless. Keep counters and normalization
  consistent on partial completion, exceptions, reset and chunked calls.
- Add backward-compatible Python statistics for completed segments, elapsed
  throughput and sampled FIFO fill where available. Distinguish unknown loss
  from a measured dropped count. Keep borrowed handles valid.
- Test normal completion, timeout before/after data, overrun, cleanup and reuse.
  Exercise error paths deterministically without requiring an external trigger.
  Verify on hardware when available. Check Release CUDA library errors too,
  especially the inverse FFT status and debug-only checks in `dsp.cu`.

#### Acquisition contract

`measure()` and `measure_batches()` raise on interrupted acquisition and stop
the FIFO. Getters can read the successfully processed prefix after a timeout
or overrun. Counters and normalization include only batches accepted by the
processor. If GPU submission fails partway through a batch, reset before
reading outputs. Use `reset_output()` before restarting after a failure.

The binding's `get_acquisition_stats()` reports hardware-only completed batches
and segments, FIFO starts, timeouts, overruns, last acquisition outcome and
sampled card fill since the last output reset. Its elapsed time covers acquisition
calls through input-copy completion. Benchmark wall time also waits for GPU
processing to finish. A reported overrun leaves the number of lost segments
unknown. Separate FIFO starts in one output window represent separate captures.

Run the same hardware command against each build and give each report a fresh
filename. It opens the idle card, temporarily applies benchmark settings and
restores the saved settings on exit. Use `--check-errors` with the candidate to
exercise software-triggered timeouts and an intentionally undrained FIFO.

```bat
python tools\benchmark_fifo.py --build-dir build\roadmap-baseline --output build\roadmap-m1-baseline-hardware.json
python tools\benchmark_fifo.py --build-dir build\roadmap-m1-checked --output build\roadmap-m1-final-hardware.json --check-errors
```

#### Results on the MeasurementPC, 2026-12-07

Release Ninja, MSVC 19.44, CUDA 13.0.48, Python 3.13 `qom`, RTX 5090
driver 580.97. Baseline revision `687dab5a`; candidates were local builds from
that revision plus the Milestone 1 changes. The raw `build/roadmap-m1-*.json`
reports include individual repeats and binary hashes.

Hardware median MiB/s through GPU completion, three warmed repeats of
1,048,576 segments per case. Four int8 channels, length 1,248, batch 1,024,
128 batches per chunk, resampling factor 1, identity filter and calibration,
zero IF and final readback. Triggered tests used internal clock at 1.25 GS/s,
software auto-trigger and delay 960 samples. Continuous tests used 625 MS/s per
channel and independent processing blocks.

| Build | Triggered average | Triggered all correlators | Continuous average | Continuous all correlators |
|---|---:|---:|---:|---:|
| Baseline | 3050.88 | 3050.77 | 2370.87 | 2369.86 |
| FIFO accounting | 3051.40 | 3051.44 | 2370.82 | 2370.56 |
| Added Release CUDA library checks | 3050.33 | 3049.28 | 2370.21 | 2370.32 |
| Added card-status checks, final | 3050.84 | 3051.09 | 2370.50 | 2370.52 |

Final capture throughput stayed within 0.03% of baseline. Each run completed
the requested count and reached at most 62‰ sampled fill. Triggered final
throughput was about 641k segments/s. Continuous final throughput was about
498k blocks/s. Overload validation exposed an overrun bit in card status
while `WAITDMA` still returned success, so the final build checks status at
both ends of a chunk. It reported one deliberate overrun, zero completed
batches and one FIFO start. Timeout tests credited zero and one batch as
expected, preserved a prior chunk's output exactly, and passed reset and reuse.

Synthetic all-correlator medians at length 1,248, batch 1,024, across the same
four stages were 3382, 3388, 3522 and 3342 MiB/s. The nine-case synthetic sweep
(lengths 512, 1,248 and 2,048, all three modes, five warmed repeats of 65,536
segments) showed mixed timing changes. Sampled device-memory deltas were
identical across the four builds, ranging from 132 to 1,282 MiB. These
snapshots do not measure transient peak memory.

Release import and synthetic smoke tests passed. CPU-reference error reports
were identical for baseline and final at resampling factors 1, 2 and 4.
Maximum absolute errors were 1.53e-6 for average field, 1.47e-5 for main G1,
and 5.31e-4 for cross-spectrum, within the reference tolerances. The finite
hardware tests did not verify external trigger acceptance or sample-level
continuity. The independent CUDA error and premature end-of-data branches
were not fault-injected.

### [x] 2. Select batches by workload

- Start with an optional recommendation helper under `tools/`. Keep explicit
  batch overrides. Sweep legal divisors of the requested average count, respecting
  DMA alignment, device memory, latency and digitizer notification constraints.
- Key results by raw length, layout, mode, resampling, hardware and build. Validate
  against pinned acquisition. Prefer a stable setting with headroom when close.
  Recheck long complex64 averages because batching changes reduction order.

`tools/recommend_batch.py` matches pinned FIFO results by the exact workload
and checks that the synthetic report used the same binary and GPU. It filters
for tested divisors, DMA alignment, sampled FIFO fill, and optional startup
latency and memory limits. Within 2% of the fastest eligible batch it prefers
at least 10% synthetic throughput headroom when available, then the best
worst-case first-notification latency. The synthetic timing uses pageable
input, so the pinned runs supply the evidence for acquisition stability.
The helper prints a recommendation and leaves the constructor's explicit
batch setting in the caller's control.

```bat
python tools\benchmark_fifo.py --build-dir build\roadmap-m1-checked --output build\roadmap-m2-fifo-1248.json --batches 256 512 1024 2048 4096 --modes average average_g1 all_correlators
python tools\recommend_batch.py --fifo build\roadmap-m2-fifo-1248.json --gpu build\roadmap-m2-gpu.json --kind triggered --segment 1248 --averages 1048576 --rate 1250000000 --delay 960 --layout two_complex --mode all_correlators
```

#### Batch sweep on the MeasurementPC, 2026-12-07

Used Milestone 1 binary SHA-256 prefix `a7e060010125` on the same RTX 5090
and Spectrum card. The synthetic sweep covered 180 cases across lengths
512/1,248/2,048, factors 1/2/4, supported layouts and modes, and batches
256/512/1,024/2,048/4,096. Each timed synthetic repeat used 65,536 segments.
The pinned sweep used three warmed repeats of 1,048,576 segments per case
and final readback. The table compares each recommendation with batch 1,024.
First notification is the worst startup-to-input-copy latency observed in
the three hardware repeats.

| Workload | Chosen batch | MiB/s at 1,024 → chosen | First notification ms at 1,024 → chosen |
|---|---:|---:|---:|
| 1,248 triggered average | 256 | 3050.7 → 3051.9 | 2.10 → 0.79 |
| 1,248 triggered average_g1 | 256 | 3049.5 → 3052.1 | 2.36 → 0.90 |
| 1,248 triggered all_correlators | 1,024 | 3050.8 → 3050.8 | 2.23 → 2.23 |
| 1,248 continuous average | 256 | 2370.9 → 2371.0 | 2.39 → 0.72 |
| 1,248 continuous average_g1 | 256 | 2370.6 → 2371.1 | 2.70 → 1.09 |
| 1,248 continuous all_correlators | 256 | 2370.4 → 2370.8 | 2.83 → 1.01 |
| 512 continuous one_complex average, factor 2 | 256 | 2321.5 → 2321.4 | 0.62 → 0.50 |
| 2,048 triggered all_correlators, factor 4 | 256 | 3345.9 → 3347.0 | 3.26 → 1.40 |

At 1,248 samples, batch 256 reduced pinned allocation from 19.5 to 4.875 MiB.
Sampled GPU allocation deltas fell from 306 to 120 MiB in average, 426 to
216 MiB in average_g1, and 690 to 408 MiB in all_correlators. Triggered
all_correlators at batch 256 reached only 2875.6 MiB/s while fill reached
125‰. Batch 512 reached 3049.9 MiB/s and 62‰ fill, and the helper selected it
when limited to a 1.5 ms first notification.

In a longer triggered all-correlator run of 8,388,608 segments per batch
setting, batch 256 completed in 13.86 s at 2882 MiB/s while sampled fill
increased from 62‰ to 625‰. Batches 512 and 1,024 each completed in about
13.01 s at 3071 MiB/s and stayed at 62‰ sampled fill. The recommendation
tool rejected batch 256 on this report. These finite runs used software
auto-trigger and leave external trigger acceptance and sample-level continuity
unverified.

The long numerical check used the same 1,048,576 segments at each batch size
with a roughly 2.24 µV mean after subtraction and an independent float64
reference. Across the tested sizes the worst average-field error was
4.87e-5 mV and the worst G1 error was 1.29e-4 mV². Maximum changes versus
batch 1,024 were 2.79e-5 mV and 1.22e-4 mV², respectively. All sizes met the
test tolerances `rtol=3e-5` and `atol=3e-4`. Raw measurements are in
`build/roadmap-m2-*.json`.

### [x] 3. Remove redundant matrix products

- Inspect `dsp::compute`, `AllCorrelatorState`, reset, allocation and both getter
  paths. Accumulate main and annihilation only. In Python output orientation,
  `reordered = main.T` and `creation = annihilation.conj().T`. Reconstruct on
  demand. Preserve tuple order, independent owned arrays, legacy getters and
  all cross-power and cross-spectrum results.
- Saves two of four GEMMs and 64 × L² bytes across four streams for processed
  length L. At L=4096 that is 1 GiB. Check actual memory and elapsed time.
- The original redundant-product change retained the existing FP32 main
  matrix operation. The later cuBLAS adjoint experiment is reported below.

The candidate retains the main and annihilation accumulators. The other
correlator getters reconstruct the reordered and creation matrices on the
CPU after reducing and copying the two retained matrices. Both getter paths
preserve the existing order and orientations. The candidate leaves the
cuBLAS operation for the main matrix unchanged.

#### Two-product benchmark on the MeasurementPC, 2026-12-07

Release Ninja, MSVC 19.44, CUDA 13.0.48 and the same RTX 5090 and digitizer
as Milestone 2. Compared the Milestone 1 Release binary against two builds
with on-demand CPU reconstruction, first using a row-by-row transpose and
then a tiled transpose. The synthetic sweep used four int8 channels,
`all_correlators`, resampling factor 1, batches 256 and 1,024, and five warmed
runs of 65,536 segments per case. Getter times exclude processing. Memory
values are sampled device allocation deltas.

| Samples, batch 1,024 | MiB/s baseline → two products → tiled | Device MiB baseline → tiled | Other correlator getter ms baseline → two products → tiled |
|---:|---:|---:|---:|
| 256 | 3082 → 3771 → 3773 | 134 → 122 | 1.17 → 1.10 → 1.02 |
| 512 | 5835 → 6916 → 6890 | 250 → 218 | 6.18 → 6.71 → 6.34 |
| 1024 | 4097 → 7395 → 7235 | 530 → 434 | 43.32 → 53.66 → 47.51 |
| 1248 | 3578 → 6513 → 6330 | 690 → 554 | 65.56 → 74.33 → 68.28 |
| 2048 | 2000 → 3710 → 3935 | 1282 → 962 | 165.28 → 243.80 → 186.31 |
| 4096 | 994 → 1943 → 1928 | 3554 → 2402 | 677.62 → 1159.83 → 747.78 |

Tiling recovered most of the additional getter time at the longest lengths.
The caller still receives independent owned output arrays. The Release
smoke suite and independent CPU reference passed, including asymmetric
input, distinct batches across all four streams, resampling factors 1/2/4,
legacy getter agreement, reset and snapshot ownership. Both reconstructible
identities were exact in the final CPU-reference cases. Raw results are in
`build/roadmap-m3-*.json`.

The final binary (SHA-256 prefix `c7d7c4c928d9`) also ran pinned FIFO at batch
1,024 with resampling factor 1 and `all_correlators`. At length 1,248, triggered
capture at 1.25 GS/s per channel and delay 960 moved from 3050.67 to 3051.51
MiB/s. Continuous capture at 625 MS/s per channel moved from 2369.91 to
2370.79 MiB/s. Each case used three repeats of 1,048,576 segments.

At length 2,048 and 625 MS/s per channel continuous, the baseline overran
after completing 2,305 of 4,096 requested batches, with sampled fill reaching
937‰. Both two-product builds completed two runs of 4,194,304 blocks each.
The final tiled build measured 2381.95 MiB/s through GPU completion over about
13.76 s per run and reached a maximum sampled fill of 62‰. These finite runs
checked completed counts and FIFO status. They leave sample-level continuity
and external trigger acceptance unverified.

#### Separate cuBLAS adjoint experiment, 2026-12-08

After Milestone 7, a separate build used `CUBLAS_OP_C` on the right operand
of the main G1 GEMM, replacing explicit conjugation and its per-stream
buffer. The annihilation GEMM still uses `CUBLAS_OP_T`. This preserves
physical conventions and Python matrix orientation. The comparison used
the Milestone 6 Release build and the isolated adjoint binary `99b232eff95c`.
Four channels, batch 1,024, factor 1, seven warmed synthetic repeats of
131,072 segments per case.

| Length | Average G1 MiB/s, before → after | All correlators MiB/s, before → after | Sampled device MiB saved |
|---:|---:|---:|---:|
| 512 | 11039 → 12674 | 9190 → 9610 | 16 |
| 1,248 | 12423 → 12783 | 6347 → 6572 | 40 |
| 2,048 | 7733 → 7989 | 3912 → 3932 | 64 |
| 4,096 | 3943 → 3953 | 1974 → 1985 | 128 |

At 2,048 samples with 128-batch polling, the first paired hardware comparison
measured 3029.94 → 3001.13 MiB/s triggered and 2380.02 → 2379.99 MiB/s
continuous. An alternating-order triggered retest had per-set medians of
2869.64 and 2907.85 MiB/s before and 3004.68 and 2906.69 MiB/s after.
Every trial completed. Timing varied across runs, so these results do not
establish a hardware throughput gain. The memory savings and synthetic
short-trace gains justified keeping the adjoint operation. The independent
CPU reference, weak-signal check and Release smoke suite passed. Raw results
are `build/roadmap-adjoint-*.json`.

### [x] 4. Reduce readback stalls

- In `dsp::getCumulativeTrace`, reuse scratch and combine stream reduction and
  normalization on GPU. Avoid redundant host copies across measurement and binding.
- Consider optional preview slices or consistent snapshots for live displays.
  Preserve full final outputs. Capture the matching completed count, respect
  stream dependencies and the Python GIL, and never expose mutable accumulators.
- Measure acquisition with realistic getter cadence, including worst stalls.
  Test repeated reads, reset, snapshot ownership and concurrent cleanup.

#### Readback benchmark on the MeasurementPC, 2026-12-07

The first candidate reduced the four stream accumulators and divided by batch
size in a single GPU pass using reusable scratch allocated at first G1 read.
The second also normalized by completed batches and wrote directly into owned
NumPy arrays. It reconstructed the alternate G1 orientations on the GPU.
Each getter synchronizes the contributing streams. The three matrices returned
by the other-G1 getter use the same completed count. Calls on one measurer are
serialized during native readback, acquisition, reset and cleanup. Full outputs
were sufficient for this polling test, so there is no separate preview API.

Release binary SHA-256 prefixes were `c7d7c4c928d9`, `de0e08ba9657` and
`4ee68630e048`. Synthetic median getter times were measured after GPU
completion, five repeats per case, four channels, batch 1,024, factor 1 and
`all_correlators`. Raw reports contain each getter and all four tested lengths.

| Length | Main G1 ms, baseline → GPU reduction → direct array | Other G1 ms, same order |
|---:|---:|---:|
| 1,248 | 17.38 → 15.17 → 4.19 | 67.77 → 63.75 → 11.49 |
| 4,096 | 179.72 → 157.57 → 34.96 | 755.98 → 718.91 → 124.60 |

At 1,248 samples, the remaining direct-array getter medians were 0.22 ms for
average field, 0.067 ms for S21, 0.105 ms for cross-power and 0.101 ms for
cross-spectrum. Retaining scratch after reads costs one complex64 matrix
(11.88 MiB at 1,248 samples or 128 MiB at 4,096). Sampled device allocation
after reads was 566 and 2,530 MiB respectively for each candidate.

Pinned hardware trials used four int8 channels, length 1,248, batch 1,024,
factor 1 and three repeats of 4,194,304 segments per case. Triggered trials used
1.25 GS/s per channel and software auto-trigger with delay 960. Continuous
trials used 625 MS/s per channel. All selected getters were called between
chunks. Fill includes samples taken immediately after polling. Throughput is
the median through GPU completion. Worst stalls are from the observed polls.

| All correlators | Triggered MiB/s | Continuous MiB/s | Worst stall ms, triggered / continuous | Max fill ‰, triggered / continuous |
|---|---:|---:|---:|---:|
| Baseline, poll every 128 batches | Overrun at 2,816 batches | 2233.19 | 91.38 / 173.04 | 1000 / 875 |
| GPU reduction, every 128 | Overrun at 2,432 batches | 2320.34 | 116.04 / 132.37 | 1000 / 187 |
| Direct array, every 128 | 3068.32 | 2380.85 | 19.73 / 33.00 | 62 / 62 |
| Baseline, every 512 | 3034.93 | 2380.76 | 100.46 / 154.75 | 125 / 62 |
| GPU reduction, every 512 | 3023.87 | 2380.88 | 130.00 / 113.58 | 187 / 62 |
| Direct array, every 512 | 3068.31 | 2380.82 | 29.54 / 25.98 | 62 / 62 |

Average and average-G1 completed at both tested rates with 128-batch polling.
Independent CPU references passed at factors 1, 2 and 4, including legacy
getter agreement, repeated reads, ownership, reset and the two exact matrix
identities. The direct-array concurrency check raced readback with reset and
free. Raw reports are `build/roadmap-m4-*.json`. Hardware checks verified
counts, status and final matrix identities for this finite internal-clock test.

### [x] 5. Reduce GPU memory traffic

- Remove factor-one resampling copies while protecting the later in-place FFT.
  Then test unpacking plus IQ calibration fusion and post-filter fusion separately.
- Preserve calibration, FFT scaling, downconversion, neighboring-sample averaging,
  subtraction and accumulation order. Preserve per-segment and full-batch
  subtraction semantics. Quantify rounding changes on weak signals.

#### Copy removal and fusion benchmarks

The factor-one path reuses its stream's full-rate buffer for subtraction,
correlation and the final in-place FFT. Unpacking now applies IQ calibration
before the first FFT, with explicit rounding at ADC scaling. The post-filter
pass applies inverse FFT scaling, downconversion, neighboring-sample averaging,
subtraction and accumulation in order. It retains the full-batch and tiled
subtraction contracts.

Each stage was built separately in Release. The following table shows synthetic
MiB/s through GPU completion, median of five warmed runs of 65,536 repeated
segments. Batch size was 1,024. Full reports cover lengths 512/1,248/2,048,
factors 1/2/4, two layouts and all applicable modes.

| Length | Mode | Factor | Readback build | Copy removal | Unpack fusion | Post-filter fusion |
|---:|---|---:|---:|---:|---:|---:|
| 1,248 | average | 1 | 14071 | 15376 | 14475 | 17628 |
| 1,248 | average_g1 | 1 | 10784 | 11102 | 11297 | 12270 |
| 1,248 | all_correlators | 1 | 6420 | 6355 | 6479 | 6641 |
| 1,248 | all_correlators | 2 | 11234 | 11623 | 9003 | 12907 |
| 1,248 | all_correlators | 4 | 11347 | 11973 | 9834 | 13754 |
| 2,048 | all_correlators | 1 | 3971 | 4095 | 4063 | 4002 |
| 2,048 | all_correlators | 2 | 12142 | 11469 | 12559 | 13915 |
| 2,048 | all_correlators | 4 | 13905 | 14807 | 15196 | 16491 |

Unpack fusion showed mixed isolated timings in the first sweep. A longer
alternating-order retest at length 1,248 used two sets of seven warmed runs
of 262,144 segments per build. All-correlator per-set medians were
6198–6217 → 6211–6223 MiB/s at factor 1, 11429–11504 → 11855–12107 at factor 2
and 11755–11933 → 12316–12473 at factor 4. The combined path gave its largest
throughput improvements in the shorter and resampled workloads.
At factor 1, the copy removal reduced sampled device allocation
before readback from 554 to 474 MiB at 1,248 and from 962 to 834 MiB at 2,048,
both in all-correlator mode. Later fusions left those samples unchanged.

Paired final-readback hardware tests used three warmed runs of 1,048,576
segments, four int8 channels, length 1,248, batch 1,024 and factor 1.
All stages finished. Triggered throughput at 1.25 GS/s per channel and delay
960 ranged from 3050.71 to 3051.81 MiB/s. Continuous throughput at 625 MS/s
per channel ranged from 2370.45 to 2370.88 MiB/s. Maximum sampled fill was
62‰ for every case. The pipeline changes had little effect on these tested
hardware rates.

The asymmetric CPU reference passed for all three factors. The final worst
absolute errors were 1.17e-6 mV for average field, 1.22e-5 mV² for main G1,
and 3.51e-4 for cross-spectrum within the relative/absolute test tolerance.
The 1,048,576-segment weak-signal calculation at length 512 had a 2.24 µV
reference mean. Maximum average-field errors at factors 1/2/4 were
4.12e-5/2.91e-5/1.88e-5 mV. G1 errors were
1.10e-4/5.79e-5/2.87e-5 mV². These error maxima were identical across all
four stages. Raw reports are `build/*-m5-*.json` and `build/*-weak-o*.json`.
SHA-256 prefixes in stage order are `4ee68630e048`, `35eb4575d80e`,
`267161fdf639` and `801f3ac4b2ff`.

### [x] 6. Size FIFO buffering independently

- `Measurement::initializeBuffer` currently allocates four notifications.
  Allow a separate capacity in whole aligned notifications, with bounds checks,
  a compatible default and explicit pinned-memory cost.
- Preserve the per-stream input-copy event before releasing each DMA region.
  Measure fill under readback stalls. Extra buffering absorbs bursts only.

#### Capacity sweep

The hardware constructor now takes optional `fifo_buffer_notifications`
with a default of four. Other capacities require 4 KiB aligned notifications.
`get_fifo_buffer_bytes()` returns the page-locked allocation. Zero, overflow
and unaligned override tests passed along with induced timeout, partial-output
reset and overrun tests. The final Release smoke and CPU-reference suites passed.
Reset and filter updates now wait for outstanding work on that measurer's CUDA
streams, and the final concurrency check queued GPU work before racing reads
with reset and cleanup.

Four int8 channels, length 2,048, batch 1,024, factor 1, all-correlator polling
every 128 batches, three warmed repeats of 2,097,152 segments/blocks. Triggered
tests used software auto-trigger at 1.25 GS/s per channel and delay 1,600.
Continuous tests ran at 625 MS/s per channel. All runs completed.

| Notifications | Pinned MiB | Triggered MiB/s | Continuous MiB/s | Worst stall ms, triggered / continuous | Max fill ‰, triggered / continuous |
|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 2586.46 | 2380.15 | 64.05 / 52.17 | 687 / 62 |
| 2 | 16 | 3007.25 | 2380.14 | 50.62 / 55.83 | 125 / 62 |
| 4 | 32 | 3029.94 | 2380.02 | 46.20 / 49.80 | 62 / 62 |
| 8 | 64 | 3029.78 | 2379.98 | 80.41 / 65.11 | 62 / 62 |
| 16 | 128 | 3029.22 | 2379.85 | 55.91 / 84.59 | 62 / 62 |

With one notification, the triggered FIFO rose from 62‰ to at least 625‰
on each repeat. Four stayed at 62‰ and matched the two larger capacities.
The previous build's fixed four-notification allocation measured
3027.11 and 2379.80 MiB/s with the same settings. The accepted binary
SHA-256 prefix for this stage is `91ab4e28ea51`. Raw reports are
`build/roadmap-m6-*.json`.

### [x] 7. Profile remaining launch overhead

- Consider CUDA Graphs only if traces show meaningful CPU dispatch gaps.
  Compare against the same optimized baseline. Check stream reuse, FFT plans,
  parameter updates and graph invalidation. Several reductions assume four streams.

#### Launch traces

Nsight Systems 2025.3.2 CUDA traces captured warm runs on binary `91ab4e28ea51`.
Synthetic runs used 65,536 pageable segments. The two triggered FIFO traces
used 131,072 pinned segments at 1.25 GS/s per channel, software auto-trigger,
delay 960 and final readback. The GPU span covers the first to last GPU
activity. Pre-submission idle is the time between completed GPU work and
the start of the earliest API call correlated with future GPU work. It
includes application waits for data and excludes delays after API entry.

| Input | Mode | Length / batch / factor | GPU span ms | GPU idle ms | Pre-submission idle ms |
|---|---|---|---:|---:|---:|
| Pageable | average | 512 / 256 / 1 | 30.56 | 21.70 | 0.159 |
| Pageable | all_correlators | 1248 / 1024 / 1 | 43.83 | 0.19 | 0 |
| Pageable | all_correlators | 1248 / 1024 / 2 | 24.34 | 1.74 | 0 |
| Pageable | all_correlators | 1248 / 1024 / 4 | 23.06 | 3.54 | 0.002 |
| Pinned FIFO | average | 512 / 256 / 1 | 101.34 | 83.33 | 46.61 |
| Pinned FIFO | all_correlators | 1248 / 1024 / 1 | 212.76 | 99.44 | 74.62 |

Pre-submission gaps accounted for at most 0.52% of synthetic GPU spans.
Pinned FIFO timing includes waits for card notifications. The pinned traces
show GPU headroom at the measured input rates. A graph change was deferred
because these traces do not isolate a host launch bottleneck limiting
acquisition. The small-batch pageable case still had substantial GPU idle
after API entry. Its trace included about 6.90 ms in H2D submission calls,
so pre-submission idle alone does not bound the benefit of graphs there.

The fused post-filter kernel at length 1,248 moved an estimated 1.96, 3.39
and 5.80 TB/s of logical input/output bytes at factors 1/2/4, using summed
kernel duration. These counts include cached accesses. The runs collected
no DRAM byte counters. Raw traces and summaries are
`build/roadmap-m7-trace-*` and `build/roadmap-m7-fifo-*`.

### [x] 8. Reuse downconversion coefficients across segments, 2026-12-08

The oscillator restarts at the beginning of every raw segment. The previous
build stored a copy of the same coefficients for each segment in the batch.
The retained candidate stores one segment's coefficients and indexes them by
the processed sample's position within its segment. This leaves the phase
formula and order of filter scaling, downconversion, neighboring-sample
averaging and subtraction intact. The direct allocation saving is
`8 × raw_length × (batch_size - 1)` bytes per measurer.

The baseline was the integrated Release build `b88b6481e7e0`. The two
candidate binaries were `487c4d242eb3` (segment-relative modulo) and
`9a758a44da63` (a two-dimensional CUDA grid that assigns blocks to segments).
The modulo sweep covered 72 cases at lengths 512, 1,248, 2,048 and 4,096,
batches 256 and 1,024, and resampling factors 1/2/4. It included one- and
two-field average and two-field all-correlator output. The grid sweep used
the same lengths, factors and modes with batch 1,024. Each sweep ran baseline,
candidate, candidate, baseline with three warmed repeats of 65,536 pageable
segments per pass. The table uses six-repeat medians through GPU completion.
Memory is sampled after warm-up and before getters.

| Length, batch 1,024, factor 1 | Mode, four int8 channels | Baseline MiB/s | Modulo MiB/s | Grid MiB/s | Device MiB before readback, baseline → modulo |
|---:|---|---:|---:|---:|---:|
| 512 | All correlators | 9,544 | 9,262 | 9,666 | 170 → 166 |
| 1,248 | Average | 17,463 | 16,199 | 17,389 | 226 → 216 |
| 1,248 | All correlators | 6,965 | 6,880 | 7,078 | 434 → 424 |
| 2,048 | All correlators | 4,155 | 4,185 | 4,143 | 770 → 754 |
| 4,096 | All correlators | 1,996 | 2,004 | 1,995 | 2,018 → 1,986 |

Each candidate column uses its own paired baseline. The grid pair's baseline
for the rows above was 9,193, 15,422, 6,832, 4,205 and 1,996 MiB/s in order.
The modulo candidate's median throughput change across its sweep was +0.4%,
with mixed results by workload. A longer retest of the 1,248-sample
four-channel average case used 262,144 segments per run and seven warmed
repeats per pass in the same build order. The pooled medians were 17,485 and
17,585 MiB/s, so the shorter sweep's 7.2% slowdown did not reproduce. The grid
candidate ranged from −17.1% to +14.5% and slowed some short and one-field
cases. The modulo version is the simpler memory reduction. The synthetic
timings do not establish a general throughput gain.

One Nsight Systems capture per build for the 1,248-sample four-channel
average workload recorded 128 post-filter kernel calls over 65,536
segments. Summed kernel time was 1.365 ms for the baseline, 1.191 ms for
modulo and 1.175 ms for the grid. Concurrent kernels can overlap, and
the traces did not collect DRAM traffic counters.

Both candidates passed the Release smoke tests and matched the baseline's
independent CPU-reference error report at 197 mV, nonzero IF and factors
1/2/4. The maximum absolute errors were 1.72e-6 mV for average field and
2.49e-5 mV² for main G1, and both matrix identities were exact. The check
also covered legacy subtraction, output ownership and concurrent readback,
reset and cleanup. The million-segment weak-signal check at raw length 512,
batch 1,024 and a 2.24 µV mean after subtraction produced identical error
maxima before and after the change at all three factors. The worst errors
were 4.12e-5 mV for average field and 1.10e-4 mV² for main G1.

The paired pinned FIFO benchmark used the internal clock, length 1,248,
batch 1,024, factor 1, four int8 channels, all correlators and polling every
128 batches. Each build completed three runs of 2,097,152 segments or blocks
per workload, with both matrix identities exact and sampled fill at most
62‰. Median throughput includes polling and GPU completion.

| Workload | Baseline → modulo MiB/s | Worst observed poll ms, baseline → modulo |
|---|---:|---:|
| Triggered, 1.25 GS/s per channel, software auto-trigger, delay 960 | 3,062.58 → 3,062.64 | 31.12 → 23.92 |
| Continuous, 625 MS/s per channel | 2,377.32 → 2,377.51 | 29.69 → 24.46 |

These runs verified completed counts and FIFO status. External-trigger
acceptance and sample-level continuity remain unverified. The benchmark
restored the card's original settings. Idle status, clock mode, reference
frequency setting and sample-rate register matched after the runs.
Raw reports are in `build/roadmap-m8-*`.

The Milestone 8 Release build is `build/roadmap-m8-oscillator`, SHA-256
`487c4d242eb31f24efc5bf887badc48e8ae46fc771a2f17a608a44f2b3592fa8`,
built from the local tree at `687dab5a` with MSVC 19.44, CUDA 13.0.48 and
Python 3.13 `qom`. The consumer extension was unchanged.

### [x] 9. Reuse the FFT filter window across segments, 2026-12-08

The Release candidate stores one complex window of `raw_length` elements.
The setter uploads it once, and the window kernel indexes FFT bins within
each segment. Both rectangular cutoffs and custom complex windows retain
the same coefficients and filtering order. The allocation saving is
`8 × raw_length × (batch_size - 1)` bytes per measurer.

The paired sweep compared the Milestone 8 build to the new window in
baseline, candidate, candidate, baseline order. It used 65,536 pageable
segments with six warmed repeats per build, lengths 512/1,248/2,048/4,096,
batches 256/1,024, factors 1/4, one- and two-field average and two-field all
correlators.

| Length, batch 1,024, four int8 channels, all correlators, factor 1 | Median MiB/s, baseline → candidate | Sampled device MiB before readback, baseline → candidate |
|---:|---:|---:|
| 512 | 9,400 → 9,558 | 166 → 162 |
| 1,248 | 7,072 → 7,018 | 424 → 414 |
| 2,048 | 4,167 → 4,216 | 754 → 738 |
| 4,096 | 1,996 → 1,993 | 1,986 → 1,954 |

The median change across all 48 workload cases was −0.1%. The two-set
retest with 262,144 segments and seven repeats per set covered average mode
at 1,248 and 2,048 samples, both layouts and factors 1/4. It put every
workload within 1.3% of the baseline. The shorter sweep's largest measured
slowdown (19.2% for one field at 2,048 and factor 4) did not reproduce.
The change reduces device allocation. The completion timings do not show
a general throughput gain.

One Nsight Systems trace per build covered 65,536 segments in two-field
average mode at length 1,248 and batch 1,024. The sum of 128 window kernel
durations went from 0.805 to 0.741 ms. Pre-submission idle was 0.037 ms
in a 19.096 ms GPU span before the change and zero in an 18.682 ms span
after it. These traces and the earlier pinned FIFO traces still leave CUDA
Graphs deferred.

Release import and synthetic smoke passed. Both nonzero-IF CPU-reference
reports at 197 mV, using a custom complex filter or rectangular cutoffs,
matched the baseline exactly at factors 1/2/4. The million-segment
weak-signal tests also matched the baseline error maxima at each factor.
A synthetic batch of 65,537 short segments checked the window kernel past
the CUDA grid Y limit and returned the exact reference field.

Continuous FIFO at 625 MS/s per channel and a 10 MHz external reference
completed three repeats of 2,097,152 blocks per build with four int8
channels, length 1,248, batch 1,024, all correlators, factor 1 and polling
every 128 batches. Throughput through GPU completion was 2,377.44 →
2,377.53 MiB/s. Peak sampled fill was 62‰ and all matrix identities were
exact. The matching higher-rate HDAWG tests are below. Raw reports and
trace captures are in `build/roadmap-m9-*`.

The retained local Release build is `build/roadmap-m9-filter-window`, SHA-256
`dc02b37be8c3c905ca28db8ba1cb92c7f5f1e9c1be77c28cf95e45f60f6665fd`.
It was built from the local tree at `687dab5a` with MSVC 19.44, CUDA
13.0.48 and Python 3.13 `qom`. The consumer extension was unchanged.

## Verification and handoff

The Milestone 7 and adjoint Release build is `build/roadmap-final`, SHA-256
`b88b6481e7e0c8e4347c6b4cc5371e2bec42b1f5394dfcb7488befd2ae906c3d`.
It passed both smoke tests, the factor 1/2/4 CPU reference with 197 mV ADC
scaling, one-field legacy batch-dependent subtraction, exact matrix
identities and concurrent readback/reset/free. It also passed the
hardware timeout, reset/reuse, deliberate overrun and capacity-bound checks.

At 1,248 samples and batch 1,024 in all-correlator mode, the final synthetic
run measured 6729 MiB/s through GPU completion and sampled 434 MiB of
device allocation before readback. The original two-product comparison
measured 3578 MiB/s and 690 MiB for the Milestone 1 baseline under the same
synthetic workload. Final main and other G1 getter medians were 4.05 and
11.54 ms. The same final binary sustained 3068.16 MiB/s triggered and
2380.86 MiB/s continuous while polling all getters every 128 batches.
Each hardware case completed three repeats of 4,194,304 segments or
continuous blocks, with at most 62‰ sampled fill. Triggered tests used 1.25 GS/s per
channel and delay 960. Continuous tests used 625 MS/s per channel.
With two channels in average mode, the same cadence at 1.25 GS/s per
channel yielded 2377.41 MiB/s and stayed at 62‰ sampled fill in all three
4,194,304-block runs.

At 2,048 samples, all-correlator continuous capture at 625 MS/s per channel
and 128-batch polling completed all three runs of 4,194,304 blocks at
2382.09 MiB/s and 62‰ sampled fill. Triggered capture at 1.25 GS/s per
channel and delay 1,600 completed the three repeats at 2945.17 MiB/s,
but sampled fill rose to 437‰. Changing only the polling interval to 512
batches yielded 3033.23 MiB/s (388,253 segments/s) and at most 62‰ sampled
fill across three equally long repeats. Each final matrix identity agreed
exactly in that follow-up. Raw benchmarks and verification reports are
`build/roadmap-final-*.json`.

### External-reference validation, 2026-12-08

The connected reference ran in the digitizer's external-reference clock mode
at 10 MHz, matching the acquisition notebook and Spectrum driver configuration.
The benchmark verified the clock mode, reference frequency setting and actual
sample-rate register. It used the same final Release binary as the internal
clock runs. Triggered tests kept the digitizer's software auto-trigger.
All tests used batch 1,024 and three runs of 4,194,304 segments or blocks.
Throughput includes the regular getter polls and GPU completion.

| Workload | Actual sample rate per channel | Poll every | Internal → external MiB/s | External max fill ‰ | External worst stall ms |
|---|---:|---:|---:|---:|---:|
| 1,248, four channels, triggered all correlators | 1.25 GS/s | 128 batches | 3068.16 → 3068.28 | 62 | 22.20 |
| 1,248, four channels, continuous all correlators | 625 MS/s | 128 batches | 2380.86 → 2380.75 | 62 | 31.87 |
| 2,048, four channels, triggered all correlators | 1.25 GS/s | 512 batches | 3033.23 → 3033.27 | 62 | 83.03 |
| 2,048, four channels, continuous all correlators | 625 MS/s | 128 batches | 2382.09 → 2382.12 | 62 | 87.69 |
| 1,248, two channels, continuous average | 1.25 GS/s | 128 batches | 2377.41 → 2377.56 | 62 | 0.74 |

All 15 timed captures completed with zero reported overruns or timeouts.
Both final G1 identities agreed exactly in every all-correlator run. The
median throughput change was under 0.01% for each matched workload.

Use `--external-reference-hz 10000000` with `tools/benchmark_fifo.py` to
repeat these runs. The benchmark restores the saved digitizer configuration
on exit. The idle status and original clock mode, reference setting and
sample-rate register were verified after the last run. Raw measurements
are in `build/roadmap-extref-*.json`.
The later counted-burst validation below covers external-trigger acceptance.
The continuous sample-level check needs a known analog sequence.
The final binary is local to this checkout.

Read `README_BUILD.md` and `CMakePresets.json`. Use the prepared qom/MSVC x64
shell. Read the consumer guide and live plan before cross-project changes.

```bat
cmake --preset windows-qom-ninja
cmake --build --preset windows-qom-release
cmake --build --preset windows-qom-smoke-all
python tools\check_correlator_identities.py
python tools\benchmark_pipeline.py --segments 256 512 1024 1248 2048 4096 --batches 256 1024 --oversampling 1 --layouts two_complex --averages 65536 --repeats 3 --skip-copy --output build\candidate_lengths.json
python tools\benchmark_pipeline.py --segments 256 512 1024 1248 2048 --batches 4096 --oversampling 1 --layouts two_complex --averages 65536 --repeats 3 --skip-copy --output build\candidate_large.json
```

Keep baseline files intact. The identity helper accepts `--build-dir` and `--output`
for separate baseline and candidate reports.
Also test one_complex, factors 1/2/4, multiple distinct batches, long averages,
phase, scaling, matrix orientation, subtraction, chunking and reset. The small
CPU reference previously passed rtol 3e-5 and atol 3e-4. Establish appropriate
weak-signal tolerances separately. Report errors and any change in reduction order.

For hardware runs use `hardware_fifo_sanity.ipynb` as the settings reference.
Confirm instrument availability and current settings. Run beyond onboard buffering,
monitor fill trend, actual bytes, elapsed time through GPU completion and errors.
Use independently counted triggers or a known sequence to substantiate lossless
claims. Record settings and reapply experiment configuration before scientific use.

### Counted external-trigger validation, 2026-12-08

The QO-measurements HDAWG wrapper routes zero-based AWG core 2 to
`/dev8495/triggers/out/4`, the front-panel MARK 5 cabled to Spectrum EXT0.
The test used that waveform marker source with 32 high samples per waveform
at 2.4 GS/s. A finite SeqC loop defines the independent expected edge
count. It kept the HDAWG analog signal outputs disabled.

The Spectrum ran at 1.25 GS/s per channel from the 10 MHz external reference,
with rising-edge EXT0 at +1,000 mV, zero programmed delay, 32 pretrigger
samples, four int8 channels, segments of 1,248 samples and batch 1,024.
The Milestone 8 Release build processed all correlators at factor 1 with
polls every 128 batches. Throughput includes HDAWG launch, polling and GPU
completion and excludes final result retrieval.

| HDAWG period | Nominal trigger rate | Programmed edges per run | Spectrum count and completed GPU segments per run | Median MiB/s | Max sampled fill ‰ |
|---:|---:|---:|---:|---:|---:|
| 4,800 samples | 500,000/s | 2,097,152 | 2,097,152 each, all three runs | 2,377.59 | 62 |
| 3,840 samples | 625,000/s | 2,097,152 | 2,097,152 each, all three runs | 2,970.98 | 62 |

The 4,096-edge startup check also matched exactly. All seven bursts started
with a zero Spectrum count, completed with no timeouts or overruns, and
returned exact G1 matrix identities.

The higher-rate follow-up kept the settings above and ran two bursts of
8,388,608 edges per rate, on both the Milestone 8 and 9 Release builds.
Every programmed edge matched the Spectrum counter and completed GPU
segments. No overrun or timeout was reported.

| HDAWG period | Nominal trigger rate | Median MiB/s, Milestone 8 → 9 | Max sampled fill ‰, Milestone 8 → 9 |
|---:|---:|---:|---:|
| 3,744 samples | 641,025.64/s | 3,042.35 → 3,049.97 | 62 → 62 |
| 3,520 samples | 681,818.18/s | 3,067.20 → 3,135.89 | 625 → 437 |

At 681,818 triggers/s, FIFO fill rose during the bursts and fell as the
remaining data drained after MARK 5 stopped. These finite bursts establish
accepted-trigger counts. The highest tested rate without FIFO growth was
641,025.64/s. The follow-up reports are
`build/roadmap-hdawg-ext0-higher-rates.json` and
`build/roadmap-hdawg-ext0-m9-higher-rates.json`.

`tools/check_external_trigger.py` records the SeqC program, register
readbacks, counts, timing and FIFO fill. The raw report is
`build/roadmap-hdawg-ext0-validation.json`. The run used LabOne's version
override for the installed 26.4 Python client and 26.10 Data Server. Both
instruments' saved settings were restored and verified. Core 2 had no
program loaded initially and now holds the disabled
`AverageField-mark5-validation` diagnostic.

### Continuous sample-level continuity

The Spectrum analog inputs are unconnected. The MARK 5 cable ends at EXT0,
so the counted-burst check cannot identify missing, repeated or reordered
ADC samples. The continuous timing runs measure transfer and FIFO status.
To close the sample-level check, feed a known sequence to an analog input
and compare the ordered raw ADC samples across DMA notifications over a
run that outlasts the card buffer. The sequence must distinguish a slipped
sample and a skipped block over the run.

### Local evidence and caveats

- `build/length_sweep.json`, `build/length_large.json`, `build/rate_20261207.json`,
  `build/hardware_rates.jsonl`, `build/rate_reference.json` and
  `build/gpu_*.nsys-rep` contain the measurements.
- `build/rate_src` and `build/rate_bin` are diagnostic only. They hardcode length
  1248, support bypassing processing and change error handling. Never deploy them.
  The hardware scripts reset and reconfigure the digitizer.
- Build artifacts are local. Some guides and benchmark tools were untracked at
  handoff. Preserve them and check availability in another checkout.
- After each milestone record revision, changes, tests, measured gains, memory,
  numerical error, unverified conditions and next action here. Build and deployment
  are separate. The QO-measurements extension was unchanged at handoff.

## Original measurements

These 2026-11-17 results describe the original revision before M1–M9.
They preserve the initial sweep, profile and numerical evidence. References
to current behavior below apply to that original build. Use fresh output
paths when reproducing a run. The old transfer estimate is historical.

### Original setup

- Clean Release rebuild with `windows-qom-ninja`, native CUDA architecture,
  CUDA 13.0.48, MSVC 19.44 / toolset 14.44.35207, Python 3.13 `qom`.
- RTX 5090, driver 580.97, WDDM. No competing CUDA benchmark was run during the
  reported sweep; clocks were not locked and desktop activity was not controlled.
- Built module SHA256:
  `0d49926cdb46572106a972b58b7dd5b6362923c43b8327d0a1d794a18d61d023`.
- Both CTest smoke tests passed after rebuilding.
- Raw segment length 1248, 8-bit physical channels, nominal 1.25 GS/s,
  batch sizes 1024 and 8192, all valid modes/layouts, resampling 1/2/4.
  Additional batch sweep: 256/512/2048/4096 at resampling 1.
- Each reported timed run processes **1,048,576 segments**, after eight warm-up
  batches, with three repeats and explicit CUDA completion. Reset, construction,
  input setup, and getters are outside processing time. Getter wall times are
  measured separately, three times on completed data.
- Identity calibration/filter and zero IF, amplitude 128 mV, zero subtraction,
  deterministic nonzero int8 data repeated across segments. The code still runs
  its FFT/filter/IFFT and all selected operations. Nontrivial processing is checked
  separately below.
- `measure_test` uses **pageable** `thrust::host_vector` input. The hardware FIFO
  buffer is already pinned. These figures include synthetic H2D and CPU dispatch;
  they are neither isolated device throughput nor lossless hardware throughput.

Primary raw results: [fixed-work baseline](build/optimization_baseline_fixed.json)
and [fixed-work batch sweep](build/optimization_batch_sweep_fixed.json).
Earlier `optimization_baseline.json` and `optimization_batch_sweep.json` were
exploratory runs with varying total segment counts; use the `_fixed` files for
comparisons. All generated results/profiles remain under ignored `build/`.

### Processing capacity with no second resampling

Median raw-input-equivalent MiB/s; compare columns only within the same row.
The one-field row has half as many physical channels as the two-field rows.

| Layout / required output | Batch 1024 | Batch 8192 | Segments/s at 1024 |
| --- | ---: | ---: | ---: |
| One complex field, average | 8,805 | 10,393 | 3,698,803 |
| Two complex fields, average | 14,005 | 11,990 | 2,941,811 |
| Two complex fields, average + G1 | 10,813 | 8,293 | 2,271,206 |
| Two complex fields, all correlators | 3,235 | 3,113 | 679,533 |

Changing the required output mode is not a speedup for an unchanged experiment.
For the complete correlator workload, the baseline is already only moderately
above the **historical**, not freshly measured, 2618.5 MiB/s card-to-host ceiling.
That makes improved compute headroom valuable even when card DMA limits average
throughput.

### Resampling sensitivity

Two fields, median MiB/s at batch 1024:

| Mode | Factor 1 | Factor 2 | Factor 4 |
| --- | ---: | ---: | ---: |
| average | 14,005 | 14,976 | 15,077 |
| average_g1 | 10,813 | 13,522 | 13,769 |
| all_correlators | 3,235 | 9,699 | 10,748 |

This demonstrates the quadratic cost of full two-time matrices, but changes
temporal resolution and the observable data. It is not an equivalent-workload
optimization and does not reduce raw FIFO traffic.

### Batch sweep at fixed total work

All cases use factor 1 and the same 1,048,576 total segments. Median MiB/s:

| Layout / mode | 256 | 512 | 1024 | 2048 | 4096 | 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| One field / average | 6,133 | 7,585 | 8,805 | 9,423 | 10,292 | 10,393 |
| Two fields / average | 6,848 | 10,441 | 14,005 | 18,229 | 16,651 | 11,990 |
| Two fields / average_g1 | 5,604 | 8,331 | 10,813 | 10,739 | 8,501 | 8,293 |
| Two fields / all_correlators | 2,928 | 3,180 | 3,235 | 3,191 | 3,170 | 3,113 |

For this synthetic workload, batch 2048 improves two-field average throughput
by about **52%** relative to 8192; batch 1024 improves average+G1 by about **30%**.
The full-correlator workload is comparatively flat above batch 512, so reducing
matrix work matters more than chasing the best batch. Differences of a few
percent should not be treated as robust optima on an unlocked desktop GPU.
Candidate starting ranges: 4096–8192 for one-field average, 2048–4096 for
two-field average, 1024–2048 for average+G1, and 512–2048 for all correlators.
Validate the selected batch against hardware notify constraints, FIFO buffering,
and the real getter cadence before using it in acquisition.

### Transfer, memory, and readback

An independent pinned-H2D microbenchmark reused allocations and measured 32
copies per repetition using CUDA events and completion wall time. Event medians
for 2.4375/4.875/19.5/39 MiB copies were approximately
27,103 / 26,851 / 26,806 / 26,796 MiB/s. This measures host-to-GPU only, with no
card DMA competing for host resources. It gives no new card-to-host result.

| Getter, 1248 processed samples | Batch 1024 median ms | Batch 8192 median ms |
| --- | ---: | ---: |
| average field, `all_correlators` | 0.24 | 1.25 |
| main G1 array, `all_correlators` | 17.33 | 30.38 |
| other three G1 arrays | 61.53 | 105.06 |

Current `getCumulativeTrace` synchronizes streams, allocates a temporary matrix,
runs four reduction passes, copies to a host vector, and normalizes on the CPU.
`Measurement::postprocess` performs another normalization/conversion pass;
`binding.cpp` copies into NumPy storage and stacks the other matrices through
another host vector. The measurements cover that entire getter path, not just
PCIe D2H, and do not identify the individual CPU costs.

For live acquisition this matters: at the historical 2618.5 MiB/s arrival rate,
the 19.5-MiB host ring for batch 1024 covers only 7.45 ms, while the 156-MiB ring
for batch 8192 covers 59.6 ms. Main-plus-other readback took about 79 / 135 ms,
respectively. On-card buffering also matters, so this is a stall budget rather
than proof that every snapshot overruns. Infrequent reads reduce average overhead;
each individual read must also fit the available buffering or use a safe
concurrent snapshot architecture.

Sampled device allocation increases at factor 1, batch 8192 were approximately
1252 MiB (one-field average), 2346 MiB (two-field average), 2738 MiB (G1),
3818 MiB (all). Maximum device-used snapshot was 5594 MiB including context/library
and other device allocations. These `cudaMemGetInfo` snapshots are **not measured
transient peaks**. Pinned FIFO storage for two fields was 156 MiB, with additional
pageable synthetic input storage.

### Original kernel profile

Nsight Systems 2025.3.2 captured warmed compute only, with constructors, resets,
and getters outside the capture. Profiles used the earlier adaptive-count helper;
their counts are given explicitly and their instrumented wall time is not used
for throughput comparisons.

For `all_correlators`, length 1248, batch 1024, factor 1, 36 batches:

| GPU kernel group | Summed duration ms | Count |
| --- | ---: | ---: |
| `cgemm_largek` | 41.69 | 144 |
| FFT kernels | 3.86 | 216 |
| NPP pointwise kernels | 3.98 | 216 |
| Thrust for-each kernels | 3.68 | 180 |
| Thrust transform kernels | 3.10 | 216 |
| cuBLAS scaling kernels | 2.37 | 144 |

GEMM kernels account for **71% of summed kernel duration**. Four streams were
active. Kernel durations can overlap and their sum is not elapsed pipeline time.
The trace also contains 72 D2D copies (factor-1 resampling), and 36 H2D transfers.

The two-field `average` profile (164 batches) had 5.91 ms of FFT kernels out of
19.48 ms summed kernels; pointwise work took the remaining 13.57 ms. It also had
328 D2D copies. H2D duration totaled 40.80 ms from pageable synthetic input;
do not infer identical hardware overlap from this trace.

Nsight's automatic kernel-text report encountered an invalid-UTF8 presentation
error; the captured `.nsys-rep` and SQLite kernel tables were readable. The
numbers above were extracted directly from `CUPTI_ACTIVITY_KIND_KERNEL` joined
to `StringIds`, grouping durations and counts by kernel name.

### Original numerical evidence

[tools/check_correlator_identities.py](tools/check_correlator_identities.py)
independently evaluated calibration, a complex FFT-domain window, nonzero IF,
resampling, subtraction, both matrix orientations, cross-power, and cross-spectrum
in NumPy complex128. It used nine distinct batches of three segments, length 32,
factors 1/2/4, exercising all four CUDA streams and reuse. Every output passed
`rtol=3e-5, atol=3e-4`. Maximum main-G1 absolute error was `1.47e-5 mV^2`;
maximum redundant-matrix identity discrepancy was `3.82e-6 mV^2`.
The largest cross-spectrum absolute discrepancy was `5.31e-4` in the existing
unnormalized FFT-product units and passed the relative-plus-absolute tolerance.
Raw results: [identity check](build/correlator_identity_check.json).

The fixed-work 1248-sample baseline had maximum average-field error `7.41e-6 mV`
and maximum main-G1 absolute error `4.80e-3 mV^2` across factors/modes/batches,
against the deterministic CPU reference. At factor 1 the main-G1 error was below
`2.44e-4 mV^2`. These are observations, not acceptance of an experimental tolerance.
They demonstrate why reduction-order changes must be checked over long averages.

Before accepting an optimization, run the same fixed-work benchmark and CPU
checks; add production-length weak residuals after realistic background
subtraction, the intended 4,194,304 averages, partial chunk getters, reset while
work is pending, and repeated stream reuse. The acceptable absolute weak-signal
error still needs to come from the experiment. A small relative error on a large
raw voltage moment is not sufficient.

### Original reproduction commands

In the prepared `qom` + MSVC shell from [README_BUILD.md](README_BUILD.md):

```bat
cmake --preset windows-qom-ninja
cmake --build --preset windows-qom-release --clean-first
ctest --preset windows-qom-smoke
python tools\benchmark_pipeline.py --output build\optimization_baseline_fixed.json
python tools\benchmark_pipeline.py --batches 256 512 2048 4096 --oversampling 1 --skip-copy --output build\optimization_batch_sweep_fixed.json
python tools\check_correlator_identities.py
python tools\transfer_budget.py --segment-samples 1248 --n-seg 8192 --period-ns 1000 --fifo-mib-s 2618.5
```

For a new warm compute trace, use the installed Nsight Systems executable and
`--capture-range=cudaProfilerApi --capture-range-end=stop --kill=false`, with
`--trace=cuda,cublas --sample=none --cpuctxsw=none`, launching:

```bat
python tools\benchmark_pipeline.py --batches 1024 --oversampling 1 --layouts two_complex --modes all_correlators --averages 65536 --skip-copy --profile --output build\profile_run.json
```

The existing captured reports are `build/profile_all_1248_1024.nsys-rep` and
`build/profile_average_1248_1024.nsys-rep`, each with a corresponding SQLite export.
Profiler traces use short runs to inspect structure; final throughput comes from
unprofiled repeated runs.
