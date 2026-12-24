"""Compare paired native spectra with QO dev's pure Mollow analysis. No instruments."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np

from smoke_import import _add_dll_directories, _find_module, _load_module
from welch_reference import csd_from_g1, welch_reference


FS = 1.25e9
N = 1600
BOUNDS = dict(start_ns=50.0, stop_ns=1250.0)
CENTERS = (-50e6, 0.0, 50e6)
HALF_BAND = 10e6
# Synthetic line checks only. The rectangular lag and periodic Hann responses
# have different widths. Allow one coarser bin for peak and FWHM differences.
POWER_RTOL = 0.03


def metrics(freq, density, center):
    select = abs(freq - center) <= HALF_BAND
    x, y = freq[select], density.real[select]
    peak = np.argmax(y)
    half = y[peak] / 2
    left = np.flatnonzero(y[:peak] < half)[-1]
    right = peak + np.flatnonzero(y[peak:] < half)[0]

    def crossing(i, j):
        return x[i] + (x[j] - x[i]) * (half - y[i]) / (y[j] - y[i])

    return dict(
        power_mv2=float(y.sum() * (x[1] - x[0])),
        peak_hz=float(x[peak]),
        fwhm_hz=float(crossing(right, right - 1) - crossing(left, left + 1)),
    )


def compare(module, qo, fir, batch, graphs):
    lo, hi = qo.steady_state_bounds(N, FS, **BOUNDS)
    width = hi - lo
    # Eight sign combinations give each line zero ensemble mean. Unequal
    # sidebands catch frequency reversal. A coherent carrier is subtracted.
    t = np.arange(N) / FS
    carrier = np.exp(-2j * np.pi * 100e6 * t)
    tones = np.exp(2j * np.pi * np.outer(CENTERS, t))
    signs = np.array(list(itertools.product((-1, 1), repeat=3)))
    envelope = (signs * [18, 30, 12]) @ tones + 20
    adc = np.round(envelope[:, None, :] * carrier * np.array([1.0, 0.75])[:, None])
    raw = np.stack((adc.real, adc.imag), axis=-1).transpose(0, 2, 1, 3).astype(np.int8)
    processed = np.fft.ifft(np.fft.fft(adc * (200 / 128)) * fir) * carrier.conj()
    m = module.AverageFieldMeasurer(batch * len(raw), batch, N, 1, 1, "average_g1")
    try:
        m.set_amplitude(200)
        for field in range(2):
            m.set_calibration(field, 1.0, 0.0, 0.0, 0.0)
        m.set_firwin(fir.tolist())
        m.set_intermediate_frequency(-0.1)
        m.configure_field_welch(start=lo, stop=hi)
        m.set_cuda_graph_replay(graphs)

        def acquire():
            for trace in raw:
                m.set_test_input(trace.ravel().tolist(), pinned=True)
                m.measure_test_batches(1)
            assert m.get_averages_done() == len(raw) * batch
            assert m.is_cuda_graph_replay_enabled() == graphs

        acquire()
        template = qo.constant_steady_state_template(m.get_average_field_array(), FS, **BOUNDS)
        m.set_subtraction_trace_array(template)
        m.reset_output()
        acquire()
        g1 = m.get_g1_correlator_array()
        freq, csd = m.get_field_welch_csd()
    finally:
        m.free()

    fields = (processed - template)[:, :, lo:hi]
    ref = welch_reference(fields, FS, width, width // 2, cross_power=False, detrend=False)
    paired = csd_from_g1(g1[lo:hi, lo:hi], FS, width, width // 2, False)
    peak = abs(ref).max()
    np.testing.assert_allclose(freq, np.fft.fftshift(np.fft.fftfreq(width, 1 / FS)), rtol=1e-12)
    np.testing.assert_allclose(csd, ref, rtol=1e-4, atol=1e-5 * peak)
    np.testing.assert_allclose(csd, paired, rtol=3e-5, atol=2e-6 * peak)

    _, _, lag_freq, lag_fft = qo.g1_to_spectrum(g1, FS, **BOUNDS, window="rect", symmetrize=True)
    # QO returns an unscaled FFT. Divide by Fs for the band integral only.
    lines = []
    for center in CENTERS:
        a = metrics(freq, csd, center)
        b = metrics(lag_freq, lag_fft / FS, center)
        np.testing.assert_allclose(a["power_mv2"], b["power_mv2"], rtol=POWER_RTOL)
        np.testing.assert_allclose([a["peak_hz"], b["peak_hz"]], center, atol=FS / width, rtol=0)
        np.testing.assert_allclose(a["fwhm_hz"], b["fwhm_hz"], atol=FS / width, rtol=0)
        lines.append(dict(center_hz=center, field=a, lag=b))
    return dict(
        batch=batch,
        segments_per_stage=batch * len(raw),
        graphs=graphs,
        crop=[lo, hi],
        field_bin_hz=FS / width,
        lag_bin_hz=FS / len(lag_fft),
        half_band_hz=HALF_BAND,
        cpu_max_abs_over_peak=float(abs(csd - ref).max() / peak),
        paired_max_abs_over_peak=float(abs(csd - paired).max() / peak),
        lines=lines,
        sha256={
            k: hashlib.sha256(v.tobytes()).hexdigest()
            for k, v in dict(raw=raw, template=template, g1=g1, csd=csd, lag_fft=lag_fft).items()
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("build/windows-qom-ninja"))
    parser.add_argument("--qo-dir", type=Path, required=True, help="Local QO dev checkout")
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _add_dll_directories()
    path = _find_module(args.build_dir).resolve()
    module = _load_module(path)
    sys.path.insert(0, str(args.qo_dir.resolve()))
    from qom.experiments import mollow_triplet as qo, pulse_amplitude_calibration as pulse

    sources = [Path(m.__file__).resolve() for m in (qo, pulse)]
    if not all(p.is_relative_to(args.qo_dir.resolve()) for p in sources):
        raise ImportError("QO analysis did not load from --qo-dir")
    fir = pulse.gaussian_firwin_vector(
        n_samples=N, sample_rate_hz=FS, oversampling_factor=1, left_mhz=-180, right_mhz=-20, sigma_mhz=60
    )
    report = dict(
        sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [path, *sources]},
        cases=[compare(module, qo, fir, args.batch, graphs) for graphs in (False, True)],
    )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
