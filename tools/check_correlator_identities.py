"""Independent small CPU reference for the proposed two-GEMM optimization.

Exercises calibration, complex FFT window, nonzero downconversion, subtraction,
different input batches, and stream reuse. Does not change the implementation.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from threading import Barrier

import numpy as np

from benchmark_pipeline import Cuda
from smoke_import import _find_module, _load_module


def check_concurrent_readback(module):
    with ThreadPoolExecutor(max_workers=2) as workers:
        for cleanup in ("reset_output", "free"):
            m = module.AverageFieldMeasurer(16, 2, 256, 1, 1, "all_correlators")
            try:
                m.set_amplitude(128)
                m.set_firwin([1 + 0j] * 256)
                m.set_intermediate_frequency(0)
                for field in range(2):
                    m.set_calibration(field, 1, 0, 0, 0)
                m.set_test_input([1, 2, 3, 4] * 256)
                m.measure_test()
                expected = m.get_g1_other_correlators_array()
                m.reset_output()
                m.measure_test()
                m.reset_output()
                assert not np.any(m.get_g1_other_correlators_array())
                m.measure_test()
                barrier = Barrier(2)

                def read():
                    barrier.wait()
                    return m.get_g1_other_correlators_array()

                reading = workers.submit(read)
                barrier.wait()
                getattr(m, cleanup)()
                try:
                    result = reading.result()
                except RuntimeError as err:
                    assert cleanup == "free" and "freed" in str(err)
                else:
                    assert np.array_equal(result, expected) or (
                        cleanup == "reset_output" and not np.any(result))
                    assert result.flags.owndata
            finally:
                m.free()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("build/windows-qom-ninja"))
    parser.add_argument("--output", type=Path, default=Path("build/correlator_identity_check.json"))
    parser.add_argument("--amplitude", type=int, default=128)
    parser.add_argument("--rectangular-filter", action="store_true",
                        help="Check the cutoff-based filter against an independent FFT-bin mask")
    parser.add_argument("--check-concurrent-readback", action="store_true")
    parser.add_argument("--pinned-input", action="store_true",
                        help="Use pinned synthetic input for the independent CPU checks")
    parser.add_argument("--cuda-graphs", action="store_true",
                        help="Check all outputs with CUDA Graph replay")
    args = parser.parse_args()
    input_options = {"pinned": True} if args.pinned_input else {}
    cuda = Cuda()
    module = _load_module(_find_module(args.build_dir).resolve())
    report = []
    for ovs in (1, 2, 4):
        length, batch, batches = 36, 3, 9
        rng = np.random.default_rng(123)
        window = (rng.random(length) * np.exp(1j * rng.uniform(-0.3, 0.3, length))).astype(np.complex64)
        filter_parameters = (window.tolist(),)
        if args.rectangular_filter:
            filter_parameters = (-116.0, 173.0)
            # The rectangular filter treats the Nyquist bin as positive.
            fft_bins = np.arange(length)
            fft_bins[fft_bins > length // 2] -= length
            left, right = np.rint(np.array(filter_parameters) * length / 1250.0)
            window = ((fft_bins >= left) & (fft_bins <= right)).astype(np.complex64)
        subtraction = (rng.normal(size=(2, length // ovs)) + 1j * rng.normal(size=(2, length // ovs))).astype(np.complex64)
        calibration = [(1.13, 0.08, 0.1, -0.2), (0.94, -0.06, -0.3, 0.4)]
        frequency = float(np.float32(0.037))
        m = module.AverageFieldMeasurer(batch * batches, batch, length, 1, ovs, "all_correlators", "two_complex")
        try:
            m.set_amplitude(args.amplitude)
            m.set_firwin(*filter_parameters)
            m.set_intermediate_frequency(frequency)
            m.set_subtraction_trace_array(subtraction)
            for f, parameters in enumerate(calibration):
                m.set_calibration(f, *parameters)
            if args.cuda_graphs:
                m.set_cuda_graph_replay(True)
                assert m.is_cuda_graph_replay_enabled()
            raw_batches, processed = [], []
            for _ in range(batches):
                raw = rng.integers(-10, 11, (length, 4), dtype=np.int8)
                raw_batches.append(raw)
                m.set_test_input(raw.ravel().tolist(), **input_options)
                m.measure_test_batches(1)
                iq = raw.astype(np.float64) * (args.amplitude / 128)
                z = []
                for f, (r, phi, oi, oq) in enumerate(calibration):
                    i, q = iq[:, 2 * f], iq[:, 2 * f + 1]
                    x = i + oi + 1j * (np.tan(phi) * i + q / (r * np.cos(phi)) + oq)
                    x = np.fft.ifft(np.fft.fft(x) * window)
                    x *= np.exp(-2j * np.pi * frequency * 0.8 * np.arange(length))
                    z.append(x.reshape(-1, ovs).mean(axis=1) - subtraction[f])
                processed.append(z)
            cuda.sync()
            data = np.array(processed)
            a, b = data[:, 0], data[:, 1]
            reference = {
                "average": data.mean(axis=0),
                "s21": data.mean(axis=(0, 2)),
                "main": b.conj().T @ a / batches,
                "reordered": a.T @ b.conj() / batches,
                "creation": a.conj().T @ b.conj() / batches,
                "annihilation": b.T @ a / batches,
                "cross_power": (a.conj() * b).mean(axis=0),
                "cross_spectrum": (np.fft.fft(a).conj() * np.fft.fft(b)).mean(axis=0),
            }
            reordered, creation, annihilation = m.get_g1_other_correlators_array()
            outputs = {
                "average": m.get_average_field_array(), "s21": m.get_s21_array(),
                "main": m.get_g1_correlator_array(),
                "reordered": reordered, "creation": creation, "annihilation": annihilation,
                "cross_power": m.get_cross_power_array(), "cross_spectrum": m.get_cross_spectrum_array(),
            }
            errors = {k: float(np.max(np.abs(outputs[k] - reference[k]))) for k in outputs}
            output_hashes = {k: hashlib.sha256(value.tobytes()).hexdigest() for k, value in outputs.items()}
            for name in outputs:
                np.testing.assert_allclose(outputs[name], reference[name], rtol=3e-5, atol=3e-4,
                                           err_msg=f"{name}, resampling={ovs}")
            identities = {
                "reordered_vs_main_transpose": float(np.max(np.abs(reordered - outputs["main"].T))),
                "creation_vs_annihilation_adjoint": float(np.max(np.abs(creation - annihilation.T.conj()))),
            }
            arrays = m.get_g1_other_correlators_array()
            np.testing.assert_allclose(m.get_g1_other_correlators(), arrays, rtol=3e-7, atol=1e-7)
            assert arrays.dtype == np.complex64 and arrays.flags.owndata
            snapshot = arrays.copy()
            arrays[0, 0, 0] += 100
            np.testing.assert_array_equal(m.get_g1_other_correlators_array(), snapshot)
            m.reset_output()
            np.testing.assert_array_equal(m.get_g1_other_correlators_array(), np.zeros_like(snapshot))
            np.testing.assert_array_equal(arrays[1:], snapshot[1:])
            one = module.AverageFieldMeasurer(batch * batches, batch, length, 1, ovs, "average", "one_complex")
            try:
                one.set_amplitude(args.amplitude)
                one.set_firwin(*filter_parameters)
                one.set_intermediate_frequency(frequency)
                one.set_calibration(0, *calibration[0])
                offsets = np.array([0, 0.125j, 0.25], dtype=np.complex64)
                full_batch = subtraction[0] + offsets[:, None]
                one.set_subtraction_trace([full_batch.ravel().tolist()])
                if args.cuda_graphs:
                    one.set_cuda_graph_replay(True)
                    assert one.is_cuda_graph_replay_enabled()
                for raw in raw_batches:
                    one.set_test_input(raw[:, :2].ravel().tolist(), **input_options)
                    one.measure_test_batches(1)
                avg = one.get_average_field_array()[0]
                expected = reference["average"][0] - offsets.mean()
                np.testing.assert_allclose(avg, expected, rtol=3e-5, atol=3e-4)
                np.testing.assert_allclose(one.get_s21_array(), [expected.mean()], rtol=3e-5, atol=3e-4)
                errors["one_field_legacy_subtraction"] = float(np.max(np.abs(avg - expected)))
                output_hashes["one_field_average"] = hashlib.sha256(avg.tobytes()).hexdigest()
            finally:
                one.free()
            report.append({"second_oversampling": ovs, "amplitude_mv": args.amplitude,
                           "max_abs_errors": errors, "identity_errors": identities,
                           "output_sha256": output_hashes})
        finally:
            cuda.sync()
            m.free()
    if args.check_concurrent_readback:
        check_concurrent_readback(module)
        print("Readback raced with reset and free without partial outputs.")
    print(json.dumps(report, indent=2))
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
