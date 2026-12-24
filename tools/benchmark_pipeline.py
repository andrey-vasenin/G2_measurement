"""No-digitizer baseline with repeated pageable or pinned synthetic input.

Run with the qom interpreter after a Release rebuild. Timings explicitly wait
for GPU completion. This does not measure FIFO DMA or establish lossless capture.
Use --profile with Nsight Systems --capture-range=cudaProfilerApi to isolate one
warm processing run (no constructor, reset, or result readback).
"""
from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import itertools
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np

from smoke_import import _find_module, _load_module
from welch_reference import welch_reference


class Cuda:
    def __init__(self):
        root = Path(os.environ.get("CUDA_PATH", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0"))
        self.dll_dirs = [os.add_dll_directory(str(p)) for p in
                         (root / "bin" / "x64", root / "bin") if p.exists()]
        self.lib = ct.WinDLL(str(root / "bin" / "x64" / "cudart64_13.dll"))
        signatures = {
            "cudaDeviceSynchronize": [],
            "cudaMemGetInfo": [ct.POINTER(ct.c_size_t), ct.POINTER(ct.c_size_t)],
            "cudaMallocHost": [ct.POINTER(ct.c_void_p), ct.c_size_t],
            "cudaMalloc": [ct.POINTER(ct.c_void_p), ct.c_size_t],
            "cudaFreeHost": [ct.c_void_p], "cudaFree": [ct.c_void_p],
            "cudaStreamCreate": [ct.POINTER(ct.c_void_p)],
            "cudaStreamDestroy": [ct.c_void_p],
            "cudaEventCreate": [ct.POINTER(ct.c_void_p)],
            "cudaEventDestroy": [ct.c_void_p],
            "cudaEventRecord": [ct.c_void_p, ct.c_void_p],
            "cudaEventSynchronize": [ct.c_void_p],
            "cudaEventElapsedTime": [ct.POINTER(ct.c_float), ct.c_void_p, ct.c_void_p],
            "cudaMemcpyAsync": [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_int, ct.c_void_p],
            "cudaProfilerStart": [], "cudaProfilerStop": [],
        }
        for name, args in signatures.items():
            fn = getattr(self.lib, name)
            fn.argtypes, fn.restype = args, ct.c_int

    def call(self, name, *args):
        status = getattr(self.lib, name)(*args)
        if status:
            raise RuntimeError(f"{name} returned CUDA status {status}")

    def sync(self):
        self.call("cudaDeviceSynchronize")

    def used_mib(self):
        free, total = ct.c_size_t(), ct.c_size_t()
        self.call("cudaMemGetInfo", ct.byref(free), ct.byref(total))
        return (total.value - free.value) / 2**20


def pinned_copy(cuda, size, repeats):
    """Independent pinned H2D microbenchmark, not card-to-host DMA."""
    host, device, stream, begin, end = (ct.c_void_p() for _ in range(5))
    resources = []
    try:
        for create, destroy, ptr, args in (
            ("cudaMallocHost", "cudaFreeHost", host, [size]),
            ("cudaMalloc", "cudaFree", device, [size]),
            ("cudaStreamCreate", "cudaStreamDestroy", stream, []),
            ("cudaEventCreate", "cudaEventDestroy", begin, []),
            ("cudaEventCreate", "cudaEventDestroy", end, []),
        ):
            cuda.call(create, ct.byref(ptr), *args)
            resources.append((destroy, ptr))
        ct.memset(host, 7, size)
        samples = []
        for run in range(repeats + 1):
            cuda.sync()
            start = time.perf_counter()
            cuda.call("cudaEventRecord", begin, stream)
            for _ in range(32):
                cuda.call("cudaMemcpyAsync", device, host, size, 1, stream)
            cuda.call("cudaEventRecord", end, stream)
            cuda.call("cudaEventSynchronize", end)
            wall = time.perf_counter() - start
            elapsed = ct.c_float()
            cuda.call("cudaEventElapsedTime", ct.byref(elapsed), begin, end)
            if run:
                samples.append({"wall_s": wall, "cuda_event_ms": elapsed.value,
                                "event_mib_s": size * 32 / 2**20 / (elapsed.value / 1000),
                                "wall_mib_s": size * 32 / 2**20 / wall})
        return {"bytes_per_copy": size, "copies_per_run": 32, "runs": samples}
    finally:
        cuda.sync()
        for destroy, ptr in reversed(resources):
            cuda.call(destroy, ptr)


def run_case(module, cuda, segment, batch, ovs, mode, layout, args):
    fields = 1 if layout == "one_complex" else 2
    channels = fields * 2
    baseline_memory = cuda.used_mib()
    m = module.AverageFieldMeasurer(batch * 8, batch, segment, 1, ovs, mode, layout)
    try:
        m.set_amplitude(128)
        for field in range(fields):
            m.set_calibration(field, 1.0, 0.0, 0.0, 0.0)
        # Identity filtering still executes the full FFT/filter/IFFT path.
        m.set_firwin([1 + 0j] * segment)
        m.set_intermediate_frequency(0.0)
        welch_getter = None
        if args.field_welch:
            lo, hi = args.field_welch
            m.configure_field_welch(start=lo, stop=hi)
            welch_getter = "get_field_welch_csd"
        elif args.cross_power_welch:
            m.configure_cross_power_welch()
            welch_getter = "get_cross_power_welch_psd"
        raw = np.random.default_rng(20261117).integers(-16, 17, (segment, channels), dtype=np.int8)
        test_input = raw.ravel().tolist()
        if args.pinned_input:
            m.set_test_input(test_input, pinned=True)
        else:
            m.set_test_input(test_input)
        cuda.sync()
        start = time.perf_counter()
        m.measure_test()
        cuda.sync()
        warm_s = time.perf_counter() - start
        batches = args.averages // batch
        graph_setup_s = first_graph_batch_s = first_graph_other_streams_s = None
        if args.cuda_graphs:
            m.reset_output()
            m.set_averages_number(batch * args.processing_streams)
            start = time.perf_counter()
            m.set_cuda_graph_replay(True)
            graph_setup_s = time.perf_counter() - start
            if not m.is_cuda_graph_replay_enabled():
                raise RuntimeError("Graph replay was requested but is inactive")
            start = time.perf_counter()
            m.measure_test_batches(1)
            cuda.sync()
            first_graph_batch_s = time.perf_counter() - start
            if args.processing_streams > 1:
                start = time.perf_counter()
                m.measure_test_batches(args.processing_streams - 1)
                cuda.sync()
                first_graph_other_streams_s = time.perf_counter() - start
        m.set_averages_number(args.averages)
        durations = []
        submission_wall, submission_cpu = [], []
        memory_samples = [cuda.used_mib()]
        for _ in range(1 if args.profile else args.repeats):
            m.reset_output()
            cuda.sync()
            if args.profile:
                cuda.call("cudaProfilerStart")
            cpu_start = time.process_time()
            start = time.perf_counter()
            m.measure_test()
            submission_wall.append(time.perf_counter() - start)
            submission_cpu.append(time.process_time() - cpu_start)
            cuda.sync()
            durations.append(time.perf_counter() - start)
            if args.profile:
                cuda.call("cudaProfilerStop")
            memory_samples.append(cuda.used_mib())

        if m.get_averages_done() != args.averages:
            raise RuntimeError("Incomplete synthetic run")
        getters = ["get_average_field_array", "get_s21_array"]
        if welch_getter:
            getters.append(welch_getter)
        if mode in ("average_g1_g2", "g1_tau", "g1_g2_tau"):
            getters.append("get_g1_tau_array")
        if mode in ("average_g1_g2", "g1_g2_tau"):
            getters.append("get_g2_tau_array")
        if mode == "average_g1_g2":
            getters.append("get_g2_correlator_array")
        if mode in ("average_g1", "all_correlators", "average_g1_g2"):
            getters += ["get_g1_correlator_array"]
        if mode == "all_correlators":
            getters += ["get_g1_other_correlators_array", "get_cross_power_array", "get_cross_spectrum_array"]
        readbacks, outputs = {}, {}
        for name in getters:
            times = []
            for _ in range(args.repeats):
                start = time.perf_counter()
                result = getattr(m, name)()
                times.append(time.perf_counter() - start)
                arrays = result if isinstance(result, tuple) else (result,)
                if not all(np.isfinite(a).all() for a in arrays):
                    raise AssertionError(f"Non-finite {name}")
            outputs[name] = result
            readbacks[name] = {"median_ms": statistics.median(times) * 1000, "runs_s": times,
                               "output_bytes": sum(a.nbytes for a in arrays),
                               "sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]}

        expected = (raw[:, 0::2].astype(np.float64) + 1j * raw[:, 1::2]).T
        expected = expected.reshape(fields, segment // ovs, ovs).mean(axis=2)
        errors = {"average_max_abs_mv": float(np.max(np.abs(outputs["get_average_field_array"] - expected)))}
        if welch_getter:
            fs = 1.25e9 / ovs
            if args.field_welch:
                traces = expected[:, lo:hi]
                width = hi - lo
            else:
                traces = expected
                width = min(256, traces.shape[1])
            ref = welch_reference(traces[None], fs, width, width // 2,
                                  cross_power=args.cross_power_welch, detrend=args.cross_power_welch)
            freq, density = outputs[welch_getter]
            np.testing.assert_allclose(freq, np.fft.fftshift(np.fft.fftfreq(width, 1/fs)), rtol=1e-12)
            errors["welch_max_abs"] = float(abs(density - ref).max())
            errors["welch_max_abs_over_peak"] = errors["welch_max_abs"] / float(abs(ref).max()) if ref.any() else None
        if "get_g1_tau_array" in outputs:
            a, b = expected
            n = len(a)
            counts = np.arange(n, 0, -1)
            ref = np.correlate(a, b, "full")[n-1:] / counts
            errors["g1_tau_max_abs_mv2"] = float(np.max(np.abs(outputs["get_g1_tau_array"] - ref)))
        if "get_g2_tau_array" in outputs:
            p = a.conj() * b
            ref = np.correlate(p, p.conj(), "full")[n-1:] / counts
            errors["g2_tau_max_abs_mv4"] = float(np.max(np.abs(outputs["get_g2_tau_array"] - ref)))
        if "get_g2_correlator_array" in outputs:
            errors["g2_max_abs_mv4"] = float(np.max(np.abs(outputs["get_g2_correlator_array"] - np.outer(p, p))))
        if "get_g1_correlator_array" in outputs:
            # Native column-major GEMM buffer is exposed as a row-major array.
            reference = np.outer(expected[1].conj(), expected[0])
            g1 = outputs["get_g1_correlator_array"]
            errors["g1_max_abs_mv2"] = float(np.max(np.abs(g1 - reference)))
        if mode == "all_correlators":
            reordered, creation, annihilation = outputs["get_g1_other_correlators_array"]
            errors["reordered_minus_main_transpose_max_abs"] = float(np.max(np.abs(reordered - g1.T)))
            errors["creation_minus_annihilation_adjoint_max_abs"] = float(np.max(np.abs(creation - annihilation.T.conj())))
        seconds = statistics.median(durations)
        result = {
            "segment": segment, "batch": batch, "second_oversampling": ovs, "mode": mode,
            "layout": layout, "physical_channels": channels, "sample_bytes": 1,
            "nominal_sample_rate_hz": 1_250_000_000, "batches_per_run": batches,
            "averages_per_run": batch * batches, "warmup_batches": 8, "warmup_seconds": warm_s, "runs_s": durations,
            "submission_path": ("cuda_graph" if args.cuda_graphs and m.is_cuda_graph_replay_enabled()
                                else "ordinary"),
            "graph_setup_s": graph_setup_s, "first_graph_batch_s": first_graph_batch_s,
            "first_graph_other_streams_s": first_graph_other_streams_s,
            "median_seconds": seconds, "input_mib_s": channels * segment * batch * batches / 2**20 / seconds,
            "submission_wall_runs_s": submission_wall,
            "submission_process_cpu_runs_s": submission_cpu,
            "segments_s": batch * batches / seconds, "readbacks": readbacks, "errors": errors,
            "sampled_device_used_mib": max(memory_samples),
            "sampled_device_delta_mib": max(memory_samples) - baseline_memory,
            "sampled_after_readback_device_delta_mib": cuda.used_mib() - baseline_memory,
            "host_fifo_pinned_mib": 4 * channels * segment * batch / 2**20,
            "input_storage": "pinned synthetic FIFO buffer" if args.pinned_input else "pageable thrust::host_vector",
            "memory_note": "cudaMemGetInfo snapshots, not transient peak; includes other process/device allocations",
        }
        print(f"{layout:11} {mode:15} L={segment} B={batch} O={ovs}: "
              f"{result['input_mib_s']:.1f} MiB/s; {result['segments_s']:.0f} segments/s", flush=True)
        return result
    finally:
        cuda.sync()
        m.free()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("build/windows-qom-ninja"))
    parser.add_argument("--segments", type=int, nargs="+", default=[1248])
    parser.add_argument("--batches", type=int, nargs="+", default=[1024, 8192])
    parser.add_argument("--oversampling", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--modes", nargs="+", choices=["average", "average_g1", "all_correlators", "average_g1_g2", "g1_tau", "g1_g2_tau"],
                        default=["average", "average_g1", "all_correlators"])
    parser.add_argument("--layouts", nargs="+", choices=["one_complex", "two_complex"], default=["one_complex", "two_complex"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--averages", type=int, default=1 << 20,
                        help="Fixed total segments per timed run; must divide by every batch size")
    parser.add_argument("--skip-copy", action="store_true")
    welch = parser.add_mutually_exclusive_group()
    welch.add_argument("--field-welch", type=int, nargs=2, metavar=("START", "STOP"),
                       help="Add one periodic Hann per trigger in processed [START, STOP)")
    welch.add_argument("--cross-power-welch", action="store_true",
                       help="Add the default detrended cross-power PSD")
    parser.add_argument("--pinned-input", action="store_true",
                        help="Use the no-digitizer constructor's pinned buffer for synthetic input")
    parser.add_argument("--cuda-graphs", action="store_true",
                        help="Measure the opt-in CUDA Graph path after warming ordinary submission")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--processing-streams", type=int, choices=[1, 2, 4], default=4,
                        help="Stream count of the build, used to time the first replay on each stream")
    parser.add_argument("--output", type=Path, default=Path("build/optimization_baseline.json"))
    args = parser.parse_args()
    if (args.field_welch or args.cross_power_welch) and args.layouts != ["two_complex"]:
        parser.error("Welch requires --layouts two_complex")
    if args.repeats < 1 or args.averages <= 0 or any(n <= 0 for n in args.segments + args.batches):
        parser.error("sizes, repeats, and averages must be positive")
    if any(args.averages % batch for batch in args.batches):
        parser.error("averages must be divisible by every batch size")
    if any(o not in (1, 2, 4) or any(n % o for n in args.segments) for o in args.oversampling):
        parser.error("resampling must be 1, 2, or 4 and divide every segment")
    if args.field_welch:
        lo, hi = args.field_welch
        if not 0 <= lo < hi <= min(args.segments) // max(args.oversampling):
            parser.error("Field Welch bounds must fit every processed trace")
    cuda = Cuda()
    module_path = _find_module(args.build_dir).resolve()
    module = _load_module(module_path)
    cuda.sync()
    report = {
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--short"], text=True),
        "module": str(module_path), "module_sha256": hashlib.sha256(module_path.read_bytes()).hexdigest(),
        "python": sys.version, "numpy": np.__version__, "arguments": vars(args).copy(),
        "gpu": subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,pci.bus_id,memory.total", "--format=csv"], text=True),
        "scope": "No digitizer access. Synthetic completion wall time; readback separate. Not lossless acquisition evidence.",
        "pinned_h2d": [], "cases": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not args.skip_copy:
        sizes = sorted({c * s * b for c in (2, 4) for s in args.segments for b in args.batches})
        report["pinned_h2d"] = [pinned_copy(cuda, n, args.repeats) for n in sizes]
    for segment, batch, ovs, mode, layout in itertools.product(args.segments, args.batches, args.oversampling, args.modes, args.layouts):
        if layout == "one_complex" and mode != "average":
            continue
        report["cases"].append(run_case(module, cuda, segment, batch, ovs, mode, layout, args))
        args.output.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"Saved {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
