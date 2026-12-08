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
