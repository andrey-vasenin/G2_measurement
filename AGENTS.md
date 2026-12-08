# AverageField agent guide

## Project identity and goal

The active GPU measurement source is **`C:/Users/Qop/AverageField`**, confirmed
by the user on 2026-11-17. `C:/Users/Qop/G2_measurement` is an older checkout;
use this project for current GPU work. `C:/Users/Qop/QO-measurements` consumes
the compiled `AverageField.AverageFieldMeasurer` extension.

The user's priority is digitizer transfer and processing speed on the RTX 5090
for quantum optics. Target both full-rate triggered segments and gapless
continuous acquisition, establishing achievable limits for each. Preserve the
required physical observables, numerical accuracy, and consumer compatibility.

## Read the relevant sources

- For build, import, or runtime validation, read `README_BUILD.md` and
  `CMakePresets.json`. They describe the MeasurementPC environment and commands.
- For acquisition changes, read `digitizer.cpp/.h` and `measurement.cu/.cuh`:
  FIFO/DMA, host-buffer lifetime, chunking, counters, and normalization.
- For GPU changes, start at `dsp::compute` in `dsp.cu`, then `dsp.cuh` and
  `dsp_functors.cuh`. State is divided into `AverageState`, `G1State`, and
  `AllCorrelatorState`; allocation and computation depend on the result mode.
- For API changes, read `binding.cpp`, then the consumer's
  `lib2/quantumOptics/averageFieldWrapper.py` and relevant `qom/experiments/`
  callers. Read the consumer's `AGENTS.md` and live `PLAN.md` for cross-project
  work; its `docs/history/` plans are superseded.
- For design history and previous measurements, consult
  `AverageField_try_audit.md`, especially sections 20-23. Earlier findings and
  planned work may already be resolved; check the current code and tests before
  treating an audit item as open.

## API and numerical contracts

| Contract | Current behavior to preserve |
| --- | --- |
| `one_complex` | Two physical int8 channels `[I1, Q1]`; only `result_mode="average"`. |
| `two_complex` | Four physical int8 channels `[I1, Q1, I2, Q2]`; all result modes. |
| `average` | Average field and S21 without G1 allocations/computation. |
| `average_g1` | Average outputs plus the main two-time G1 matrix and G1 delay curve. |
| `all_correlators` | Also G1-other, cross-power, and cross-spectrum outputs. |
| `average_g1_g2` | Average outputs, both two-time matrices and both delay curves. |
| `g1_tau`, `g1_g2_tau` | Average outputs and the selected delay curves using padded FFTs. |

Unavailable getters raise errors. For correlation changes, check the estimator
definitions in [README.md](README.md). Preserve the unconjugated product of
two same-segment cross-powers for G2 and the valid-pair count at each delay.

- `get_trace_length()` is the raw segment length;
  `get_resampled_trace_length()` is the processed length. The old `part`
  constructor argument is removed. Second oversampling supports 1, 2, and 4,
  with segment divisibility checked. Averages must be divisible by batch size.
- Physical ADC channels and complex fields are different counts. Input scaling
  is amplitude/128 in mV; filter cutoffs use MHz and downconversion uses GHz.
  The processing order is calibration, FFT filtering, downconversion,
  neighboring-sample averaging, subtraction, then selected output accumulation.
- Preserve time-axis orientation, conjugation, FFT scaling, and averaging
  denominators. Verify formulas against code and independent reference data;
  old comments can disagree with matrix operations. Distinguish voltage moments
  from normalized optical correlations and retain the intended background model.
- NumPy outputs use `complex64`. GPU processing uses complex float32 with
  double-precision reductions for delay curves. Quantify
  error before changing precision, reduction order, or math mode, especially for
  long averages and weak signals obtained by background subtraction.
- Preserve both legacy getters and `_array` getters when maintaining API
  compatibility. Array outputs own their data; Python array construction needs
  the GIL while native reduction/copy work may release it.
- `set_subtraction_trace_array` accepts per-segment
  `(complex_field_count, resampled_trace_length)` data and tiles it natively.
  The legacy setter accepts full batched traces; preserve this distinction.
- `measure()` consumes remaining batches. Chunked acquisition uses
  `start_fifo()`, `measure_batches()`, and `stop_fifo()`; synthetic chunks use
  `measure_test_batches()`. Preserve cumulative results, progress counters,
  and the difference between resetting outputs and clearing subtraction traces.

## Optimize from measurements

1. Record the workload: channel layout, sample rate, ADC sample width, segment
   length, trigger period/duty cycle, batch size, output mode, resampling, and
   numerical tolerance. Compare equivalent workloads; reduced sampling or fewer
   required observables do not establish a speedup for the original workload.
2. Budget continuous traffic as `sample_rate * physical_channels * bytes_per_sample`.
   Budget triggered traffic from bytes per segment and accepted segments per
   second. Use `tools/transfer_budget.py` for the latter and supply the measured
   FIFO bandwidth. Its 2618.5 MiB/s default is historical, not a fresh benchmark.
3. Measure card-to-host DMA, host-to-device transfer, GPU processing, and result
   readback separately, then measure the complete pipeline. Use Release builds,
   warm-up, repeated runs, CUDA events for GPU timing, and wall-clock timing
   through completion. Report sustained MiB/s, segments/s, dropped data/overruns,
   peak memory, numerical error, settings, revision, and toolchain.
4. Profile before choosing changes. Investigate copy/compute overlap, host-buffer
   reuse, redundant transfers, FFT work, memory passes, and readback frequency.
   Reuse buffers/plans outside the hot loop and retain mode-specific allocation.
   Full two-time correlators grow quadratically with processed trace length.
5. Preserve FIFO input ownership: `compute()` returns the selected stream and
   the measurement callback waits for that stream's input-copy event before
   returning the DMA region. The event marks H2D completion, not full processing.
   Preserve stream ordering and getter synchronization when optimizing overlap;
   validate reset, readback, cleanup, and borrowed digitizer-handle lifetimes.
6. Check deterministic results against an independent small CPU calculation,
   including phase/conjugation, channel order, matrix orientation, scaling,
   multiple batches, and stream reuse. Confirm the numerical baseline before
   accepting speedups. Synthetic GPU throughput alone does not establish
   sustained lossless hardware acquisition.

Hardware context: the host reports an RTX 5090 and a started Spectrum
M4i.22xx-x8 / M4x.22xx-x4 device; QO-measurements identifies the card as
M4i.2212-X8. Four 8-bit channels at 1.25 GS/s require about 4768.4 MiB/s
continuously, exceeding the recorded FIFO estimate. Re-measure the physical
transfer ceiling and duty-cycle limits. GPU optimization alone cannot remove a
card-transfer limit; establish feasible triggered and continuous configurations.

## Build, test, and deployment

Use the prepared Windows MSVC/CUDA shell and the Python 3.13 x64 `qom` conda
environment described in `README_BUILD.md`. The presets select a Release Ninja
build and the native CUDA architecture. System Python may have the wrong ABI.

```text
cmake --preset windows-qom-ninja
cmake --build --preset windows-qom-release
cmake --build --preset windows-qom-smoke-all
```

Alternatively, after building, run `ctest --preset windows-qom-smoke`.
`tools/smoke_import.py` loads the build artifact directly;
`tools/smoke_measure_test.py` uses CUDA without digitizer acquisition and covers
layouts, result modes, resampling, chunking, array contracts, subtraction, and
invalid inputs. Extend the relevant numerical checks for processing changes.

For acquisition changes, use `hardware_fifo_sanity.ipynb` as the hardware test
reference with explicit instrument settings and representative run lengths.
Track actual completed data through timeout/overrun paths; a successful import
or a short synthetic test is not a sustained-rate result. Report what was run
and any hardware validation still outstanding.

Building and deploying are separate actions. When deployment is requested,
record the source revision/build settings, validate the built module, then follow
`README_BUILD.md` to update the consumer and check its imports/callers. Do not
infer which source produced an existing `.pyd` from its filename alone.

Put Python validation helpers under `tools/`, which is explicitly unignored;
other `*.py` and `*.ipynb` files are ignored by default. Keep generated build
outputs out of source changes.
