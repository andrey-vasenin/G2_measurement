# field-correlations-measurement
Python module written with C++/Cuda for real-time measurement of field correlations with a digitizer Spectrum M4x.

## Two-field correlations

Set `channel_layout="two_complex"` and select a result mode at construction.
All modes below also return the average field and S21.

| result_mode | Matrices | Delay curves |
| --- | --- | --- |
| `average_g1` or `all_correlators` | Existing G1 outputs | G1 |
| `average_g1_g2` | G1 and G2 | G1 and G2 |
| `g1_tau` | None | G1 |
| `g1_g2_tau` | None | G1 and G2 |

With `average_g1_g2`, after a measurement or completed chunk, read

```python
g1 = measurer.get_g1_correlator_array()
g2 = measurer.get_g2_correlator_array()
g1_tau = measurer.get_g1_tau_array()
g2_tau = measurer.get_g2_tau_array()
tau_seconds = np.arange(g1_tau.size) * second_oversampling / adc_sample_rate_hz
```

Arrays own their complex64 data. Omit `_array` for Python lists.
For processed fields A and B after trace subtraction, define P = conj(A) B
within each segment. The estimators average over completed segments.

- G1[i,j] = mean(conj(B[i]) A[j]) in mV², following the existing matrix axes.
- G2[i,j] = mean(P[i] P[j]) in mV⁴, following the cross-power estimator.
  Both factors come from the same segment. The matrix is complex symmetric.

These are voltage moments. Optical normalization and amplifier background
correction require the experiment's reference measurements.
For N processed samples, curve element k averages matrix entries [i,i+k]
over the N−k valid origins, for k from 0 through N−1. Delays stay within
each segment. The largest delays have the fewest contributing pairs.

Matrix modes use batched field products via cuBLAS and reduce diagonals on
the GPU at readback. Delay-only modes zero-pad each segment to 2N, accumulate
spectral products with double-precision sums, and inverse transform once per
curve read. This avoids square matrices and circular wraparound. FFT roundoff
can be most visible at large delays after division by the small pair count.

## Mollow emission spectrum on the GPU

Use the **field cross-spectrum** for first-order resonance fluorescence.
Choose `two_complex` with `average` to avoid matrix storage, or keep a G1
mode for comparison. Configure one Welch estimator per run before enabling
CUDA Graph replay. The most recent configuration selects the estimator.

```python
# i0 and i1 delimit steady state in processed samples, with i1 excluded.
# For incoherent fluorescence, first estimate the coherent field in each
# chain in a separate template run and install the subtraction traces.
measurer.reset_output()  # keeps subtraction traces
measurer.configure_field_welch(start=i0, stop=i1)
measurer.measure()
f_hz, sab = measurer.get_field_welch_csd()
```

For each complete window inside each trigger, the GPU computes X = FFT(w A)
and Y = FFT(w B) after the configured subtraction. It averages conj(X) Y
in double precision and divides by the processed sample rate times sum(w²).
Readback returns ascending baseband Hz and complex128 density in mV²/Hz.
Independent receiver noise averages toward zero. Correlated backgrounds
and coherent drive leakage can remain.

The default periodic Hann window spans the selected interval, giving one
spectrum per trigger. Omit both bounds to use the whole trace. Set a shorter
`nperseg` for more windows with `noverlap` defaulting to half the width.
Bin spacing is the processed sample rate divided by `nperseg`. Choose a
long enough steady interval to resolve the linewidth and sideband spacing.
Leave `detrend=False` (default) to avoid suppressing fluorescence near DC.
Subtracting a coherent ensemble template preserves random near-DC fluctuations.

For phase-aligned chains, plot the real part against frequency relative to
the drive. Otherwise rotate by the independently calibrated relative phase
(including delay if needed) first. Check the imaginary residual. Taking
absolute values biases the noise floor upward. A matched reference spectrum
can be subtracted in complex units before projection. Input-referred power
or photon flux requires separate gain calibration.

Read after any completed chunk. As with the PSD below, reset clears the sums
and retains the configuration. The existing QO Mollow experiment still uses
its G1 matrix analysis, which has different windowing and normalization.

## GPU Welch PSD of per-trigger cross-power

Use any `two_complex` mode. Choose `average` if you only need the PSD and
average outputs. Configure before acquisition and before enabling CUDA Graph
replay. Welch buffers and FFT plans are allocated only when requested.

```python
measurer.configure_cross_power_welch(nperseg=256, noverlap=128, detrend=True)
measurer.measure()
frequency_hz, psd_mv4_per_hz = measurer.get_cross_power_welch_psd()
```

For each trigger the GPU forms P = conj(A) B after trace subtraction. It splits
P into complete windows within that trigger, removes each window mean by
default, applies a periodic Hann window and computes a complex FFT. It sums
squared magnitudes in float64 across windows and triggers. Readback divides
by the number of contributing windows across all completed triggers, the
processed sample rate and the sum of squared window weights. Opposite phases
across triggers therefore retain their power. This fourth-order voltage
spectrum includes measurement noise and has no optical background correction.

Both arrays are float64. Frequencies are two-sided in ascending order with
spacing ADC rate / second oversampling / nperseg. By default the window is
the smaller of 256 and the processed trace length, with half overlap rounded
down. Use a shorter window for multiple windows per trigger. Pass
`detrend=False` to retain DC.

Read after any completed chunk for cumulative results. `reset_output()`
clears accumulated power and keeps the configuration. To change the window,
stop acquisition, reset outputs and disable graph replay before configuring
again. Previously averaged traces cannot recover this spectrum.
