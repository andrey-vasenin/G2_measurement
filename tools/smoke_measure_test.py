from __future__ import annotations

import argparse
import importlib.util
import math
import os
from pathlib import Path

import numpy as np

from welch_reference import csd_from_g1, welch_reference


def _add_dll_directories() -> None:
    cuda_path = os.environ.get("CUDA_PATH")
    candidates: list[Path] = []
    if cuda_path:
        candidates.append(Path(cuda_path) / "bin" / "x64")
        candidates.append(Path(cuda_path) / "bin")
    candidates.append(Path(r"C:\Windows\System32"))

    for candidate in candidates:
        if candidate.exists():
            try:
                os.add_dll_directory(str(candidate))
            except (AttributeError, OSError):
                pass


def _find_module(build_dir: Path) -> Path:
    candidates = sorted(build_dir.glob("AverageField*.pyd"))
    candidates.extend(sorted((build_dir / "Release").glob("AverageField*.pyd")))
    if not candidates:
        raise FileNotFoundError(f"No AverageField*.pyd found in {build_dir}")
    return candidates[0]


def _load_module(module_path: Path):
    spec = importlib.util.spec_from_file_location("AverageField", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create import spec for {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _trace_values(segment: int) -> tuple[list[complex], list[complex]]:
    ch1: list[complex] = []
    ch2: list[complex] = []
    for i in range(segment):
        ch1.append(complex((i % 7) - 3, ((2 * i) % 9) - 4))
        ch2.append(complex(((3 * i + 1) % 11) - 5, ((5 * i + 2) % 13) - 6))
    return ch1, ch2


def _interleaved_int8_input(ch1: list[complex], ch2: list[complex] | None = None) -> list[int]:
    raw: list[int] = []
    if ch2 is None:
        for a in ch1:
            raw.extend([int(a.real), int(a.imag)])
    else:
        for a, b in zip(ch1, ch2):
            raw.extend([int(a.real), int(a.imag), int(b.real), int(b.imag)])
    return raw


def _downsample(values: list[complex], factor: int) -> list[complex]:
    if factor == 1:
        return list(values)
    if factor not in (2, 4):
        raise ValueError(f"Unsupported second oversampling in smoke test: {factor}")
    if len(values) % factor != 0:
        raise ValueError(f"Trace length {len(values)} is not divisible by {factor}")
    return [
        sum(values[i : i + factor], 0j) / factor
        for i in range(0, len(values), factor)
    ]


def _assert_close(actual: complex, expected: complex, label: str, tol: float) -> None:
    scale = max(1.0, abs(expected))
    if abs(actual - expected) > tol * scale:
        raise AssertionError(f"{label}: got {actual!r}, expected {expected!r}")


def _assert_sequence_close(actual: list[complex], expected: list[complex], label: str, tol: float) -> None:
    if len(actual) != len(expected):
        raise AssertionError(f"{label}: length {len(actual)} != expected {len(expected)}")
    for idx, (a, e) in enumerate(zip(actual, expected)):
        _assert_close(complex(a), complex(e), f"{label}[{idx}]", tol)


def _assert_finite(values, label: str) -> None:
    for idx, value in enumerate(values):
        z = complex(value)
        if not (math.isfinite(z.real) and math.isfinite(z.imag)):
            raise AssertionError(f"{label}[{idx}] is not finite: {value!r}")


def _assert_matrix_shape(matrix, side: int, label: str) -> None:
    if len(matrix) != side:
        raise AssertionError(f"{label}: row count {len(matrix)} != expected {side}")
    for row_idx, row in enumerate(matrix):
        if len(row) != side:
            raise AssertionError(f"{label}[{row_idx}]: column count {len(row)} != expected {side}")


def _assert_complex64_array(actual, shape: tuple[int, ...], label: str) -> np.ndarray:
    arr = np.asarray(actual)
    if arr.shape != shape:
        raise AssertionError(f"{label}: shape {arr.shape} != expected {shape}")
    if arr.dtype != np.dtype(np.complex64):
        raise AssertionError(f"{label}: dtype {arr.dtype} != expected complex64")
    _assert_finite(arr.ravel(), label)
    return arr


def _check_welch_partitions(module, graphs):
    # set_test_input tiles one segment. Use the full batched subtraction API
    # to distinguish missing, repeated or misweighted rows in uneven partitions.
    for batch in (64, 65, 16385):
        rng = np.random.default_rng(batch)
        data = (rng.normal(size=(batch, 2, 8)) + 1j*rng.normal(size=(batch, 2, 8))).astype(np.complex64)
        m = module.AverageFieldMeasurer(batch, batch, 8, 1, 1, "average")
        try:
            m.set_amplitude(128)
            for field in range(2):
                m.set_calibration(field, 1., 0., 0., 0.)
            m.set_firwin([1+0j] * 8)
            m.set_intermediate_frequency(0.)
            m.set_test_input([0] * 32)
            m.set_subtraction_trace((-data.transpose(1, 0, 2)).reshape(2, -1).tolist())
            m.configure_field_welch()
            m.set_cuda_graph_replay(graphs)
            m.measure_test()
            _, csd = m.get_field_welch_csd()
            ref = welch_reference(data, 1.25e9, 8, 4, cross_power=False, detrend=False)
            np.testing.assert_allclose(csd, ref, rtol=3e-5, atol=2e-6*abs(ref).max())
        finally:
            m.free()


def _check_paired_welch(module, graphs):
    """Unequal delayed fields, nonzero DC and weak sideband, partial final windows."""
    one = module.AverageFieldMeasurer(1, 1, 128, 1, 1, "average", "one_complex")
    try:
        for configure in (one.configure_field_welch, one.configure_cross_power_welch):
            with np.testing.assert_raises(ValueError):
                configure()
    finally:
        one.free()

    n, batch, fs = 128, 1031, 1.25e9
    phase = 2j * np.pi * np.arange(n) / n
    template = np.full((2, n), [[4+2j], [-2+3j]], dtype=np.complex64)
    m = module.AverageFieldMeasurer(7*batch, batch, n, 1, 1, "average_g1")
    try:
        m.set_amplitude(128)
        for field in range(2):
            m.set_calibration(field, 1., 0., 0., 0.)
        m.set_firwin([1+0j] * n)
        m.set_intermediate_frequency(0.)
        m.set_subtraction_trace_array(template)
        for power, width, overlap, detrend in ((False, 33, 12, True), (True, 32, 8, False),
                                                (False, 64, 32, False), (True, 31, 16, True)):
            m.reset_output()
            m.set_cuda_graph_replay(False)
            lo, hi = (0, n) if power else (5, 120)
            if power:
                m.configure_cross_power_welch(width, overlap, detrend)
                getter, unavailable = m.get_cross_power_welch_psd, m.get_field_welch_csd
            else:
                m.configure_field_welch(width, overlap, detrend, lo, hi)
                getter, unavailable = m.get_field_welch_csd, m.get_cross_power_welch_psd
            m.set_cuda_graph_replay(graphs)
            if graphs:
                with np.testing.assert_raises(RuntimeError):
                    m.configure_field_welch()
            traces = []
            for i in range(7):
                a = np.round(16 + (91-i)*np.exp(12*phase + i*0.7j) + np.exp(-28*phase))
                b = np.round((0.3+0.6j)*np.roll(a, 3)) + i
                trace = np.stack((a, b))
                traces.append(trace)
                m.set_test_input(_interleaved_int8_input(*(trace + template)), pinned=True)
                m.measure_test_batches(1)
                if i not in (0, 4, 6):
                    continue
                with np.testing.assert_raises(RuntimeError):
                    unavailable()
                freq, density = getter()
                assert freq.flags.owndata and density.flags.owndata
                assert freq.dtype == np.float64 and density.dtype == (np.float64 if power else np.complex128)
                np.testing.assert_allclose(freq, np.fft.fftshift(np.fft.fftfreq(width, 1/fs)), rtol=1e-12)
                fields = np.array(traces)[:, :, lo:hi]
                ref = welch_reference(fields, fs, width, overlap, cross_power=power, detrend=detrend)
                tol = dict(rtol=3e-5, atol=2e-6 * abs(ref).max())
                np.testing.assert_allclose(density, ref, **tol)
                if not power:
                    g1 = m.get_g1_correlator_array()[lo:hi, lo:hi]
                    paired = csd_from_g1(g1, fs, width, overlap, detrend)
                    np.testing.assert_allclose(density, paired, **tol)
            print(f"Welch power={power} width={width} max error / peak "
                  f"{abs(density-ref).max()/abs(ref).max():.3g}")
    finally:
        m.free()
    np.testing.assert_allclose(density, ref, **tol)


def _check_field_welch(module, graphs):
    # Unequal sidebands and a quadrature shift expose reversed bins or conjugation.
    m = module.AverageFieldMeasurer(12, 2, 160, 1, 2, "average")
    try:
        m.set_amplitude(128)
        for field in range(2):
            m.set_calibration(field, 1., 0., 0., 0.)
        m.set_firwin([1+0j] * 160)
        m.set_intermediate_frequency(0.)
        background = np.full((2, 80), 3+2j, dtype=np.complex64)
        m.set_subtraction_trace_array(background)
        with np.testing.assert_raises(ValueError):
            m.configure_field_welch(start=8, stop=81)
        m.configure_field_welch(32, 16, start=8, stop=72)
        m.set_cuda_graph_replay(graphs)
        with np.testing.assert_raises(RuntimeError):
            m.get_cross_power_welch_psd()
        wave = np.exp(2j * np.pi * np.arange(64) / 4)
        tone = np.round(12 + 8*wave + 5*wave.conj())
        rng = np.random.default_rng(7)
        spectra = []
        fs = 625e6
        window = np.hanning(33)[:-1]
        for i in range(6):
            noise = rng.integers(-2, 3, (2, 64))
            fields = (-1)**i * np.stack([tone, 1j*tone]) + noise
            data = np.pad(fields, ((0, 0), (8, 8)), constant_values=70) + background
            m.set_test_input(_interleaved_int8_input(*np.repeat(data, 2, axis=1)))
            m.measure_test_batches(1)
            for start in (0, 16, 32):
                a, b = np.fft.fft(fields[:, start:start+32] * window)
                spectra.append(a.conj() * b / (fs * (window @ window)))
            freq, csd = m.get_field_welch_csd()
            np.testing.assert_allclose(freq, np.fft.fftshift(np.fft.fftfreq(32, 1/fs)))
            expected = np.fft.fftshift(np.mean(spectra, axis=0))
            np.testing.assert_allclose(csd, expected, rtol=3e-5, atol=2e-6*abs(expected).max())
        for center in (8, 16, 24):
            assert csd.imag[center-2:center+3].argmax() == 2
        m.reset_output()
        with np.testing.assert_raises(RuntimeError):
            m.get_field_welch_csd()
    finally:
        m.free()


def _check_welch_cancellation(module, graphs):
    # Alternating signs cancel in the mean trace but leave the same negative-frequency tone.
    m = module.AverageFieldMeasurer(12, 3, 32, 2, 1, "average")
    try:
        m.set_amplitude(128)
        for field in range(2):
            m.set_calibration(field, 1., 0., 0., 0.)
        m.set_firwin([1+0j] * 32)
        m.set_intermediate_frequency(0.)
        with np.testing.assert_raises(RuntimeError):
            m.get_cross_power_welch_psd()
        with np.testing.assert_raises(ValueError):
            m.configure_cross_power_welch(8, 8)
        m.configure_cross_power_welch(8, detrend=False)
        m.set_cuda_graph_replay(graphs)
        tone = [1, -1j, -1, 1j] * 8
        for sign in (1, -1, 1, -1):
            m.set_test_input(_interleaved_int8_input([1] * 32, [sign*z for z in tone]))
            m.measure_test_batches(1)
        with np.testing.assert_raises(RuntimeError):
            m.configure_cross_power_welch()
        freq, density = m.get_cross_power_welch_psd()
        assert freq[density.argmax()] == -625e6 / 4
        np.testing.assert_allclose(density.sum() * (625e6 / 8), 1., rtol=2e-6)
        m.reset_output()
        with np.testing.assert_raises(RuntimeError):
            m.get_cross_power_welch_psd()
        m.set_test_input(_interleaved_int8_input([1] * 32, [2] * 32))
        m.measure_test_batches(1)
        _, density = m.get_cross_power_welch_psd()
        np.testing.assert_allclose(density.sum() * (625e6 / 8), 4., rtol=2e-6)
    finally:
        m.free()


def _assert_unavailable(func, label: str) -> None:
    try:
        func()
    except RuntimeError as exc:
        if "result_mode" not in str(exc):
            raise AssertionError(f"{label}: unexpected RuntimeError: {exc}") from exc
        return
    raise AssertionError(f"{label}: getter unexpectedly succeeded")


def _assert_constructor_invalid(module, args: tuple, label: str, expected: str) -> None:
    try:
        module.AverageFieldMeasurer(*args)
    except RuntimeError as exc:
        if expected not in str(exc):
            raise AssertionError(f"{label}: unexpected RuntimeError: {exc}") from exc
        return
    raise AssertionError(f"{label}: constructor unexpectedly succeeded")


def _assert_runtime_error(func, label: str, expected: str) -> None:
    try:
        func()
    except RuntimeError as exc:
        if expected not in str(exc):
            raise AssertionError(f"{label}: unexpected RuntimeError: {exc}") from exc
        return
    raise AssertionError(f"{label}: call unexpectedly succeeded")


def _run_invalid_constructor_cases(module) -> None:
    cases = [
        ((2, 0, 16, 1, 1, "average"), "zero batch", "batch"),
        ((2, 2, 0, 1, 1, "average"), "zero segment", "segment"),
        ((2, 2, 16, 0, 1, "average"), "zero digitizer oversampling", "digitizer_oversampling"),
        ((2, 2, 16, 1, 3, "average"), "unsupported second oversampling", "second_oversampling"),
        ((2, 2, 18, 1, 4, "average"), "non-divisible segment", "divisible"),
        ((3, 2, 16, 1, 1, "average"), "non-divisible averages", "averages"),
        ((2, 2, 16, 1, 1, "bad_mode"), "unsupported result mode", "Unsupported result_mode"),
        ((2, 2, 16, 1, 1, "average", "bad_layout"), "unsupported channel layout", "Unsupported channel_layout"),
        ((2, 2, 16, 1, 1, "average_g1", "one_complex"), "one-complex g1", "one_complex"),
    ]
    for args, label, expected in cases:
        _assert_constructor_invalid(module, args, label, expected)
    print("invalid constructor checks passed")


def _run_invalid_setter_cases(module) -> None:
    measurer = module.AverageFieldMeasurer(2, 2, 16, 1, 1, "average")
    freed = False
    try:
        _assert_runtime_error(lambda: measurer.set_calibration(2, 1.0, 0.0, 0.0, 0.0), "bad calibration channel", "line_num")
        _assert_runtime_error(lambda: measurer.set_firwin([1.0 + 0.0j] * 15), "bad FIR length", "firwin")
        _assert_runtime_error(lambda: measurer.set_test_input([0] * 63), "bad test input length", "test_input")
        _assert_runtime_error(lambda: measurer.set_subtraction_trace([[0.0 + 0.0j] * 16]), "bad subtraction trace count", "subtraction_trace")
        _assert_runtime_error(
            lambda: measurer.set_subtraction_trace_array(np.zeros((1, 16), dtype=np.complex64)),
            "bad subtraction trace array field count",
            "subtraction_trace",
        )
        _assert_runtime_error(
            lambda: measurer.set_subtraction_trace_array(np.zeros((2, 15), dtype=np.complex64)),
            "bad subtraction trace array length",
            "subtraction_trace",
        )
        _assert_runtime_error(measurer.measure, "measure without digitizer", "digitizer")
        _assert_runtime_error(measurer.start_fifo, "start_fifo without digitizer", "digitizer")
        _assert_runtime_error(lambda: measurer.measure_batches(2), "too many hardware batches", "remaining")
        measurer.stop_fifo()
        measurer.free()
        freed = True
        _assert_runtime_error(measurer.get_result_mode, "getter after free", "freed")
        _assert_runtime_error(lambda: measurer.set_averages_number(2), "setter after free", "freed")
        _assert_runtime_error(measurer.measure_test, "measure_test after free", "freed")
        _assert_runtime_error(lambda: measurer.measure_test_batches(1), "measure_test_batches after free", "freed")
        measurer.free()
    finally:
        if not freed:
            measurer.free()

    one_field = module.AverageFieldMeasurer(2, 2, 16, 1, 1, "average", "one_complex")
    try:
        _assert_runtime_error(lambda: one_field.set_calibration(1, 1.0, 0.0, 0.0, 0.0), "bad one-complex calibration channel", "line_num")
        _assert_runtime_error(lambda: one_field.set_test_input([0] * 63), "bad one-complex test input length", "test_input")
        _assert_runtime_error(lambda: one_field.set_subtraction_trace([[0.0 + 0.0j] * 15]), "bad one-complex subtraction trace length", "subtraction_trace")
        _assert_runtime_error(
            lambda: one_field.set_subtraction_trace_array(np.zeros((1, 15), dtype=np.complex64)),
            "bad one-complex subtraction trace array length",
            "subtraction_trace",
        )
    finally:
        one_field.free()
    print("invalid setter checks passed")


def _run_case(
    module,
    segment: int,
    batch: int,
    averages: int,
    second_oversampling: int,
    result_mode: str,
    channel_layout: str,
    tol: float,
    cuda_graphs: bool,
) -> None:
    if averages % batch != 0:
        raise ValueError("averages must be divisible by batch")

    ch1, ch2 = _trace_values(segment)
    complex_fields = 1 if channel_layout == "one_complex" else 2
    physical_channels = 2 if channel_layout == "one_complex" else 4
    expected_ch1 = _downsample(ch1, second_oversampling)
    expected_ch2 = _downsample(ch2, second_oversampling)
    out_len = len(expected_ch1)

    measurer = module.AverageFieldMeasurer(
        averages,
        batch,
        segment,
        1,
        second_oversampling,
        result_mode,
        channel_layout,
    )
    try:
        if measurer.get_result_mode() != result_mode:
            raise AssertionError("get_result_mode returned an unexpected value")
        if measurer.get_channel_layout() != channel_layout:
            raise AssertionError("get_channel_layout returned an unexpected value")
        if measurer.get_complex_field_count() != complex_fields:
            raise AssertionError("get_complex_field_count returned an unexpected value")
        if measurer.get_physical_channel_count() != physical_channels:
            raise AssertionError("get_physical_channel_count returned an unexpected value")
        if measurer.get_batches_total() != averages // batch:
            raise AssertionError("get_batches_total returned an unexpected value")
        if measurer.get_batches_done() != 0:
            raise AssertionError("get_batches_done should start at zero")
        if measurer.get_batches_remaining() != averages // batch:
            raise AssertionError("get_batches_remaining returned an unexpected value")
        measurer.set_amplitude(128)
        measurer.set_calibration(0, 1.0, 0.0, 0.0, 0.0)
        if complex_fields == 2:
            measurer.set_calibration(1, 1.0, 0.0, 0.0, 0.0)
        measurer.set_firwin([1.0 + 0.0j] * segment)
        measurer.set_intermediate_frequency(0.0)
        measurer.set_test_input(_interleaved_int8_input(ch1, None if complex_fields == 1 else ch2))
        if cuda_graphs:
            assert not measurer.is_cuda_graph_replay_enabled()
            measurer.set_cuda_graph_replay(True)
            assert measurer.is_cuda_graph_replay_enabled()
        measurer.measure_test_batches(1)
        if measurer.get_batches_done() != 1:
            raise AssertionError("measure_test_batches did not update batches_done")
        if measurer.get_averages_done() != batch:
            raise AssertionError("measure_test_batches did not update averages_done")
        measurer.measure_test()
        if measurer.get_batches_done() != averages // batch:
            raise AssertionError("measure_test did not finish remaining batches")
        if measurer.get_batches_remaining() != 0:
            raise AssertionError("get_batches_remaining should be zero after measure_test")
        if measurer.get_averages_done() != averages:
            raise AssertionError("get_averages_done returned an unexpected value")
        if measurer.get_averages_total() != averages:
            raise AssertionError("get_averages_total returned an unexpected value")

        if measurer.get_total_length() != segment * batch:
            raise AssertionError("get_total_length returned an unexpected value")
        if measurer.get_trace_length() != segment:
            raise AssertionError("get_trace_length returned an unexpected value")
        if measurer.get_resampled_trace_length() != out_len:
            raise AssertionError("get_resampled_trace_length returned an unexpected value")
        if measurer.get_out_size() != out_len * out_len:
            raise AssertionError("get_out_size returned an unexpected value")
        if measurer.get_notify_size() != physical_channels * segment * batch:
            raise AssertionError("get_notify_size returned an unexpected value")

        average_ch1, average_ch2 = measurer.get_average_field()
        _assert_sequence_close(list(average_ch1), expected_ch1, "average_field[0]", tol)
        if complex_fields == 2:
            _assert_sequence_close(list(average_ch2), expected_ch2, "average_field[1]", tol)
        elif len(average_ch2) != 0:
            raise AssertionError("one_complex average_field[1] should be empty")

        average_array = _assert_complex64_array(measurer.get_average_field_array(), (complex_fields, out_len), "average_field_array")
        _assert_sequence_close(average_array[0].tolist(), expected_ch1, "average_field_array[0]", tol)
        if complex_fields == 2:
            _assert_sequence_close(average_array[1].tolist(), expected_ch2, "average_field_array[1]", tol)

        s21_1, s21_2 = measurer.get_s21()
        _assert_close(complex(s21_1), sum(expected_ch1, 0j) / out_len, "s21[0]", tol)
        if complex_fields == 2:
            _assert_close(complex(s21_2), sum(expected_ch2, 0j) / out_len, "s21[1]", tol)
        else:
            _assert_close(complex(s21_2), 0j, "s21[1]", tol)

        s21_array = _assert_complex64_array(measurer.get_s21_array(), (complex_fields,), "s21_array")
        _assert_close(complex(s21_array[0]), sum(expected_ch1, 0j) / out_len, "s21_array[0]", tol)
        if complex_fields == 2:
            _assert_close(complex(s21_array[1]), sum(expected_ch2, 0j) / out_len, "s21_array[1]", tol)

        if result_mode == "average":
            _assert_unavailable(measurer.get_g1_correlator, "get_g1_correlator")
            _assert_unavailable(measurer.get_g1_correlator_array, "get_g1_correlator_array")
            _assert_unavailable(measurer.get_g1_other_correlators, "get_g1_other_correlators")
            _assert_unavailable(measurer.get_g1_other_correlators_array, "get_g1_other_correlators_array")
            _assert_unavailable(measurer.get_cross_power, "get_cross_power")
            _assert_unavailable(measurer.get_cross_power_array, "get_cross_power_array")
            _assert_unavailable(measurer.get_cross_spectrum, "get_cross_spectrum")
            _assert_unavailable(measurer.get_cross_spectrum_array, "get_cross_spectrum_array")
        else:
            g1 = measurer.get_g1_correlator()
            _assert_matrix_shape(g1, out_len, "g1")
            g1_array = _assert_complex64_array(measurer.get_g1_correlator_array(), (out_len, out_len), "g1_array")
            for idx in range(out_len):
                expected_diag = expected_ch1[idx] * expected_ch2[idx].conjugate()
                _assert_close(complex(g1[idx][idx]), expected_diag, f"g1[{idx}][{idx}]", tol)
                _assert_close(complex(g1_array[idx, idx]), expected_diag, f"g1_array[{idx},{idx}]", tol)

            if result_mode == "average_g1":
                _assert_unavailable(measurer.get_g1_other_correlators, "get_g1_other_correlators")
                _assert_unavailable(measurer.get_g1_other_correlators_array, "get_g1_other_correlators_array")
                _assert_unavailable(measurer.get_cross_power, "get_cross_power")
                _assert_unavailable(measurer.get_cross_power_array, "get_cross_power_array")
                _assert_unavailable(measurer.get_cross_spectrum, "get_cross_spectrum")
                _assert_unavailable(measurer.get_cross_spectrum_array, "get_cross_spectrum_array")
            else:
                cross_power = list(measurer.get_cross_power())
                expected_cross_power = [a.conjugate() * b for a, b in zip(expected_ch1, expected_ch2)]
                _assert_sequence_close(cross_power, expected_cross_power, "cross_power", tol)

                cross_power_array = _assert_complex64_array(measurer.get_cross_power_array(), (out_len,), "cross_power_array")
                _assert_sequence_close(cross_power_array.tolist(), expected_cross_power, "cross_power_array", tol)

                other_g1 = measurer.get_g1_other_correlators()
                if len(other_g1) != 3:
                    raise AssertionError(f"get_g1_other_correlators returned {len(other_g1)} matrices")
                for idx, matrix in enumerate(other_g1):
                    _assert_matrix_shape(matrix, out_len, f"g1_other[{idx}]")

                _assert_complex64_array(measurer.get_g1_other_correlators_array(), (3, out_len, out_len), "g1_other_array")

                cross_spectrum = list(measurer.get_cross_spectrum())
                if len(cross_spectrum) != out_len:
                    raise AssertionError("get_cross_spectrum returned an unexpected length")
                _assert_finite(cross_spectrum, "cross_spectrum")
                _assert_complex64_array(measurer.get_cross_spectrum_array(), (out_len,), "cross_spectrum_array")

        subtraction_data = measurer.get_subtraction_data()
        if len(subtraction_data) != complex_fields:
            raise AssertionError(f"get_subtraction_data should return {complex_fields} traces")
        for idx, trace in enumerate(subtraction_data):
            if len(trace) != out_len * batch:
                raise AssertionError(f"subtraction_data[{idx}] returned an unexpected length")
            _assert_finite(trace, f"subtraction_data[{idx}]")
        _assert_complex64_array(measurer.get_subtraction_data_array(), (complex_fields, out_len * batch), "subtraction_data_array")

        subtraction_trace = measurer.get_subtraction_trace()
        if len(subtraction_trace) != complex_fields:
            raise AssertionError(f"get_subtraction_trace should return {complex_fields} traces")
        for idx, trace in enumerate(subtraction_trace):
            if len(trace) != out_len * batch:
                raise AssertionError(f"subtraction_trace[{idx}] returned an unexpected length")
            _assert_finite(trace, f"subtraction_trace[{idx}]")
        _assert_complex64_array(measurer.get_subtraction_trace_array(), (complex_fields, out_len * batch), "subtraction_trace_array")

        # Tiled-array subtraction fast path (the Mollow-triplet two-stage
        # contract): store the measured average field as the per-segment
        # template, reset outputs (which must KEEP the subtraction trace),
        # re-measure the identical synthetic input, and require the residual
        # average field (and g1, when enabled) to vanish.
        measurer.set_subtraction_trace_array(average_array)
        stored = _assert_complex64_array(
            measurer.get_subtraction_trace_array(),
            (complex_fields, out_len * batch),
            "tiled_subtraction_trace_array",
        )
        expected_tiled = np.tile(average_array, (1, batch))
        template_scale = max(1.0, float(np.abs(average_array).max()))
        if float(np.abs(stored - expected_tiled).max()) > tol * template_scale:
            raise AssertionError("tiled subtraction trace does not match the template")
        measurer.reset_output()
        measurer.measure_test()
        residual = _assert_complex64_array(
            measurer.get_average_field_array(),
            (complex_fields, out_len),
            "residual_average_field_array",
        )
        if float(np.abs(residual).max()) > tol * template_scale:
            raise AssertionError(
                "average-field residual after tiled subtraction is not ~0: "
                f"max |residual| = {float(np.abs(residual).max()):g}"
            )
        if result_mode in ("average_g1", "all_correlators"):
            g1_residual = _assert_complex64_array(
                measurer.get_g1_correlator_array(),
                (out_len, out_len),
                "g1_residual_array",
            )
            if float(np.abs(g1_residual).max()) > tol * template_scale * template_scale:
                raise AssertionError(
                    "g1 residual after tiled subtraction is not ~0: "
                    f"max |g1| = {float(np.abs(g1_residual).max()):g}"
                )
        if cuda_graphs:
            # Device-backed coefficients and reset preserve replay. Changing
            # the filter and subtraction here would expose stale pointers.
            measurer.reset()
            measurer.set_firwin([0j] * segment)
            measurer.set_intermediate_frequency(0.125)
            assert measurer.is_cuda_graph_replay_enabled()
            measurer.measure_test()
            np.testing.assert_array_equal(measurer.get_average_field_array(), np.zeros_like(average_array))

            # Scale and IQ calibration are by-value kernel arguments.
            measurer.set_amplitude(64)
            assert not measurer.is_cuda_graph_replay_enabled()
            measurer.set_firwin([1 + 0j] * segment)
            measurer.set_intermediate_frequency(0.0)
            measurer.set_cuda_graph_replay(True)
            measurer.set_calibration(0, 1.0, 0.0, 0.0, 1.0)
            assert not measurer.is_cuda_graph_replay_enabled()
            measurer.set_cuda_graph_replay(True)
            measurer.reset_output()
            measurer.measure_test()
            updated = average_array * 0.5
            updated[0] += 1j
            np.testing.assert_allclose(measurer.get_average_field_array(), updated, atol=tol)
            measurer.set_cuda_graph_replay(False)
            assert not measurer.is_cuda_graph_replay_enabled()
    finally:
        measurer.free()

    print(
        f"measure_test passed: segment={segment}, batch={batch}, "
        f"averages={averages}, second_oversampling={second_oversampling}, "
        f"result_mode={result_mode}, channel_layout={channel_layout}"
    )


def _check_delays(module, graphs: bool) -> None:
    rng = np.random.default_rng(42)
    length, batch = 36, 19
    raw = rng.integers(-4, 5, (9, length, 4), dtype=np.int8)
    iq = raw.astype(np.float64)
    fields = iq[:, :, ::2] + 1j * iq[:, :, 1::2]
    for mode in ("average_g1", "all_correlators", "average_g1_g2", "g1_tau", "g1_g2_tau"):
        for ovs in (1, 2, 4):
            n = length // ovs
            background = rng.normal(size=(2, n)).astype(np.complex64)
            processed = fields.reshape(len(raw), n, ovs, 2).mean(axis=2) - background.T
            m = module.AverageFieldMeasurer(batch * len(raw), batch, length, 1, ovs, mode, "two_complex")
            try:
                m.set_amplitude(128)
                for field in range(2):
                    m.set_calibration(field, 1., 0., 0., 0.)
                m.set_firwin([1+0j] * length)
                m.set_intermediate_frequency(0.)
                m.set_subtraction_trace_array(background)
                m.configure_cross_power_welch(7, 3)
                m.set_cuda_graph_replay(graphs)
                if mode != "average_g1_g2":
                    _assert_unavailable(m.get_g2_correlator_array, "G2 matrix")
                if mode.endswith("_tau"):
                    _assert_unavailable(m.get_g1_correlator_array, "G1 matrix")
                if mode not in ("average_g1_g2", "g1_g2_tau"):
                    _assert_unavailable(m.get_g2_tau_array, "G2 delays")
                for count, trace in enumerate(raw, 1):
                    m.set_test_input(trace.ravel().tolist())
                    m.measure_test_batches(1)
                    if count not in (1, len(raw)):
                        continue
                    a, b = processed[:count].transpose(2, 0, 1)
                    p = a.conj() * b
                    frames = np.lib.stride_tricks.sliding_window_view(p, 7, axis=1)[:, ::4]
                    window = np.hanning(8)[:-1]
                    fft = np.fft.fft((frames - frames.mean(axis=-1, keepdims=True)) * window)
                    fs = 1.25e9 / ovs
                    reference_psd = np.mean(abs(fft)**2, axis=(0, 1)) / (fs * (window @ window))
                    freq, density = m.get_cross_power_welch_psd()
                    np.testing.assert_allclose(freq, np.fft.fftshift(np.fft.fftfreq(7, 1/fs)))
                    np.testing.assert_allclose(density, np.fft.fftshift(reference_psd), rtol=3e-5)
                    expected = {"g1_tau": [np.mean(b[:, :n-k].conj() * a[:, k:]) for k in range(n)]}
                    if mode in ("average_g1_g2", "g1_g2_tau"):
                        expected["g2_tau"] = [np.mean(p[:, :n-k] * p[:, k:]) for k in range(n)]
                    if mode == "average_g1_g2":
                        expected["g2_correlator"] = p.T @ p / count
                    for name, reference in expected.items():
                        result = getattr(m, "get_" + name + "_array")()
                        _assert_complex64_array(result, np.shape(reference), name)
                        np.testing.assert_allclose(result, reference, rtol=3e-5, atol=3e-4)
                        np.testing.assert_array_equal(getattr(m, "get_" + name)(), result)
                m.reset_output()
                for name in expected:
                    np.testing.assert_array_equal(getattr(m, "get_" + name + "_array")(), 0)
            finally:
                m.free()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a no-hardware synthetic AverageField GPU regression test.")
    parser.add_argument("--build-dir", default="build/windows-qom-ninja", help="CMake build directory")
    parser.add_argument("--module", default=None, help="Explicit path to AverageField*.pyd")
    parser.add_argument("--segment", type=int, default=16, help="Synthetic segment length")
    parser.add_argument("--batch", type=int, default=2, help="Synthetic batch size")
    parser.add_argument("--averages", type=int, default=2, help="Synthetic averages count")
    parser.add_argument(
        "--second-oversampling",
        type=int,
        nargs="+",
        default=[1, 2, 4],
        help="Second-oversampling factors to exercise.",
    )
    parser.add_argument(
        "--result-mode",
        nargs="+",
        default=["average", "average_g1", "all_correlators"],
        choices=["average", "average_g1", "all_correlators"],
        help="Result modes to exercise.",
    )
    parser.add_argument(
        "--channel-layout",
        nargs="+",
        default=["two_complex", "one_complex"],
        choices=["two_complex", "one_complex"],
        help="Channel layouts to exercise.",
    )
    parser.add_argument("--tolerance", type=float, default=2e-3, help="Relative numerical tolerance")
    parser.add_argument("--cuda-graphs", action="store_true", help="Exercise optional CUDA Graph replay")
    args = parser.parse_args()

    _add_dll_directories()
    module_path = Path(args.module) if args.module else _find_module(Path(args.build_dir))
    module_path = module_path.resolve()
    module = _load_module(module_path)
    print(f"Loaded: {module_path}")

    _run_invalid_constructor_cases(module)
    _run_invalid_setter_cases(module)
    _check_welch_cancellation(module, args.cuda_graphs)
    _check_field_welch(module, args.cuda_graphs)
    _check_paired_welch(module, args.cuda_graphs)
    _check_welch_partitions(module, args.cuda_graphs)
    _check_delays(module, args.cuda_graphs)

    for second_oversampling in args.second_oversampling:
        for channel_layout in args.channel_layout:
            for result_mode in args.result_mode:
                if channel_layout == "one_complex" and result_mode != "average":
                    continue
                _run_case(
                    module,
                    args.segment,
                    args.batch,
                    args.averages,
                    second_oversampling,
                    result_mode,
                    channel_layout,
                    args.tolerance,
                    args.cuda_graphs,
                )


if __name__ == "__main__":
    main()
