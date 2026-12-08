"""Compare Release FIFO builds on an idle Spectrum M4i.2212-x8."""

import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import time

import numpy as np

from benchmark_pipeline import Cuda, _find_module, _load_module


COMMAND, STATUS, STOP, APPLY = 100, 110, 0x40040, 2
FORCE_TRIGGER, OVERRUN = 0x10, 0x400
SEGMENT, LOOPS, PRETRIGGER, POSTTRIGGER = 10010, 10020, 10030, 10100
CARD_MODE, CHANNELS, CLOCK, RATE, TIMEOUT = 9500, 11000, 20200, 20000, 295130
REFERENCE_CLOCK, INTERNAL_PLL, EXTERNAL_REFERENCE = 20140, 0x1, 0x20
TRIGGER_OR, TRIGGER_AND, CHANNEL_OR, CHANNEL_AND, DELAY = 40410, 40430, 40460, 40480, 40810
FILL = 200910
AMPLITUDES = [30010 + 100 * channel for channel in range(4)]
SETTINGS = [CARD_MODE, CLOCK, REFERENCE_CLOCK, RATE, CHANNELS, *AMPLITUDES, TRIGGER_OR, TRIGGER_AND,
            CHANNEL_OR, CHANNEL_AND, DELAY, SEGMENT, LOOPS, PRETRIGGER, POSTTRIGGER, TIMEOUT]


class Card:
    def __init__(self):
        self.driver = ct.WinDLL("spcm_win64.dll")
        self.driver.spcm_hOpen.restype = ct.c_void_p
        self.handle = ct.c_void_p(self.driver.spcm_hOpen(b"/dev/spcm0"))
        if not self.handle.value:
            raise RuntimeError("Cannot open the Spectrum card")

    def check(self, code):
        if code:
            message = ct.create_string_buffer(1024)
            self.driver.spcm_dwGetErrorInfo_i32(self.handle, None, None, message)
            raise RuntimeError(f"Spectrum error {code:#x}: {message.value.decode(errors='replace')}")

    def get(self, register):
        value = ct.c_int64()
        self.check(self.driver.spcm_dwGetParam_i64(self.handle, register, ct.byref(value)))
        return value.value

    def put(self, register, value):
        self.check(self.driver.spcm_dwSetParam_i64(self.handle, register, ct.c_int64(value)))

    def configure(self, kind, segment, *, channels=4, rate=None, delay=None, auto=True,
                  external_reference_hz=None):
        self.put(CARD_MODE, 16 if kind == "continuous" else 32)
        self.put(CLOCK, INTERNAL_PLL if external_reference_hz is None else EXTERNAL_REFERENCE)
        if external_reference_hz is not None:
            self.put(REFERENCE_CLOCK, external_reference_hz)
        self.put(RATE, rate or (625_000_000 if kind == "continuous" and channels == 4 else 1_250_000_000))
        self.put(CHANNELS, (1 << channels) - 1)
        for register in AMPLITUDES[:channels]:
            self.put(register, 200)
        for register in (TRIGGER_AND, CHANNEL_OR, CHANNEL_AND):
            self.put(register, 0)
        self.put(TRIGGER_OR, int(auto))
        self.put(LOOPS, 0)
        if delay is None:
            delay = 960 if kind == "triggered" and auto else 0
        self.put(DELAY, delay)
        self.put(SEGMENT, segment)
        self.put(PRETRIGGER if kind == "continuous" else POSTTRIGGER, 32 if kind == "continuous" else segment - 32)
        self.put(COMMAND, APPLY)
        return self.get(RATE)


def measurer(module, card, segment, batch, batches, mode, layout="two_complex", oversampling=1,
             fifo_notifications=None):
    kwargs = {} if fifo_notifications is None else {"fifo_buffer_notifications": fifo_notifications}
    measurement = module.AverageFieldMeasurer(
        card.handle.value, batch * batches, batch, oversampling, mode, layout, **kwargs)
    measurement.set_amplitude(200)
    for line in range(measurement.get_complex_field_count()):
        measurement.set_calibration(line, 1.0, 0.0, 0.0, 0.0)
    measurement.set_firwin([1 + 0j] * segment)
    measurement.set_intermediate_frequency(0.0)
    return measurement


def time_readback(measurement, getters):
    times, outputs = {}, {}
    for name in getters:
        start = time.perf_counter()
        outputs[name] = getattr(measurement, name)()
        times[name] = time.perf_counter() - start
    return times, outputs


def benchmark(module, gpu, card, kind, mode, batch, args):
    segment, averages, layout, oversampling = args.segment, args.averages, args.layout, args.oversampling
    batches = averages // batch
    chunk = max(1, 131072 // batch)
    channels = 2 if layout == "one_complex" else 4
    actual_rate = card.configure(kind, segment, channels=channels, rate=args.rate, delay=args.delay,
                                 external_reference_hz=args.external_reference_hz)
    clock_mode = card.get(CLOCK)
    actual_reference = card.get(REFERENCE_CLOCK) if clock_mode == EXTERNAL_REFERENCE else None
    if actual_reference != args.external_reference_hz:
        raise RuntimeError(f"Unexpected digitizer clock mode {clock_mode:#x} and reference {actual_reference}")
    actual_delay = card.get(DELAY)
    measurement = measurer(module, card, segment, batch, batches, mode, layout, oversampling,
                           args.fifo_notifications)
    fifo_notifications = args.fifo_notifications if args.fifo_notifications is not None else 4
    expected_buffer_bytes = fifo_notifications * channels * segment * batch
    pinned_fifo_bytes = (measurement.get_fifo_buffer_bytes()
                         if hasattr(measurement, "get_fifo_buffer_bytes") else expected_buffer_bytes)
    assert pinned_fifo_bytes == expected_buffer_bytes
    runs, readbacks, fills, first_notification = [], [], [], []
    live_readbacks, final_getters, identity_errors = [], [], []
    getters = ["get_average_field_array", "get_s21_array"]
    if mode != "average":
        getters += ["get_g1_correlator_array"]
    if mode == "all_correlators":
        getters += ["get_g1_other_correlators_array",
                    "get_cross_power_array", "get_cross_spectrum_array"]
    workload = dict(kind=kind, mode=mode, actual_sample_rate_hz=actual_rate, clock_mode=clock_mode,
                    external_reference_hz=actual_reference, segment=segment, batch=batch,
                    layout=layout, physical_channels=channels, sample_bytes=1, second_oversampling=oversampling,
                    averages=averages, batches=batches, delay_samples=actual_delay,
                    notify_bytes=channels * segment * batch,
                    poll_every_batches=args.poll_every_batches,
                    fifo_notifications=fifo_notifications,
                    pinned_fifo_bytes=pinned_fifo_bytes,
                    submission_path="ordinary")
    fill = []
    try:
        measurement.measure_batches(min(batches, max(1, 65536 // batch)))
        gpu.sync()
        if args.cuda_graphs:
            setup_start = time.perf_counter()
            measurement.set_cuda_graph_replay(True)
            workload["graph_setup_s"] = time.perf_counter() - setup_start
            assert measurement.is_cuda_graph_replay_enabled()
            workload["submission_path"] = "cuda_graph"
        for _ in range(args.repeats):
            measurement.reset_output()
            gpu.sync()
            if args.profile:
                gpu.call("cudaProfilerStart")
            try:
                start = time.perf_counter()
                measurement.start_fifo()
                measurement.measure_batches(1)
                first_notification.append(time.perf_counter() - start)
                fill = []
                live_readbacks.append([])
                done = 1
                while done < batches:
                    count = min(chunk, batches - done)
                    if args.poll_every_batches:
                        count = min(count, args.poll_every_batches - done % args.poll_every_batches)
                    measurement.measure_batches(count)
                    done += count
                    if card.get(STATUS) & (OVERRUN | 0x800):
                        raise RuntimeError("Card reported an overrun or DMA error")
                    fill.append(card.get(FILL))
                    if args.poll_every_batches and done < batches and done % args.poll_every_batches == 0:
                        start_poll = time.perf_counter()
                        times, outputs = time_readback(measurement, getters)
                        del outputs
                        poll_complete = time.perf_counter()
                        live_readbacks[-1].append(dict(completed_batches=done, getters_s=times,
                                                       stall_s=poll_complete - start_poll,
                                                       elapsed_s=poll_complete - start,
                                                       fill_after_permille=card.get(FILL)))
                measurement.stop_fifo()
                gpu.sync()
                elapsed = time.perf_counter() - start
            finally:
                if args.profile:
                    gpu.call("cudaProfilerStop")
            runs.append(elapsed)
            fills.append(fill)
            assert measurement.get_batches_done() == batches
            if hasattr(measurement, "get_acquisition_stats"):
                stats = measurement.get_acquisition_stats()
                assert stats["completed_batches"] == batches
                assert stats["fifo_starts"] == 1 and not stats["timeouts"] and not stats["overruns"]
            times, outputs = time_readback(measurement, getters)
            final_getters.append(times)
            readbacks.append(sum(times.values()))
            assert all(np.isfinite(output).all() for output in outputs.values())
            if mode == "all_correlators":
                reordered, creation, annihilation = outputs["get_g1_other_correlators_array"]
                identity_errors.append({
                    "reordered_max_abs": float(np.max(np.abs(reordered - outputs["get_g1_correlator_array"].T))),
                    "creation_max_abs": float(np.max(np.abs(creation - annihilation.T.conj()))),
                })
            del outputs
    except RuntimeError as err:
        stats = measurement.get_acquisition_stats() if hasattr(measurement, "get_acquisition_stats") else {}
        return dict(workload, error=str(err), runs_s=runs, fills_permille=fills,
                    partial_completed_batches=measurement.get_batches_done(), partial_fill_permille=fill,
                    live_readbacks=live_readbacks, overruns=stats.get("overruns"),
                    timeouts=stats.get("timeouts"), acquisition_seconds=stats.get("acquisition_seconds"))
    finally:
        measurement.free()
    seconds = statistics.median(runs)
    return dict(workload, first_notification_s=first_notification,
                runs_s=runs, fills_permille=fills, readbacks_s=readbacks,
                final_getters_s=final_getters, live_readbacks=live_readbacks, identity_errors=identity_errors,
                segments_s=averages / seconds, mib_s=channels * segment * averages / 2**20 / seconds)


def check_timeouts(module, card):
    segment = 4096
    card.configure("triggered", segment, auto=False)
    measurement = measurer(module, card, segment, 1, 2, "average")
    try:
        card.put(TIMEOUT, 200)
        for expected_batches, chunked in ((0, False), (1, False), (1, True)):
            measurement.start_fifo()
            if expected_batches:
                card.put(COMMAND, FORCE_TRIGGER)
            if chunked:
                measurement.measure_batches(1)
                partial = measurement.get_average_field_array()
            try:
                measurement.measure_batches(1 if chunked else 2)
            except RuntimeError as err:
                if "Spectrum error 263:" not in str(err):  # ERR_TIMEOUT (0x107)
                    raise
            else:
                raise AssertionError("Expected a timeout")
            stats = measurement.get_acquisition_stats()
            assert stats["completed_batches"] == measurement.get_batches_done() == expected_batches
            assert stats["completed_segments"] == expected_batches and stats["timeouts"] == 1
            assert stats["last_stop_reason"] == module.FifoStopReason.TIMEOUT
            assert stats["reset_required"] and not measurement.is_fifo_active()
            result = measurement.get_average_field_array()
            assert np.isfinite(result).all()
            if chunked:
                np.testing.assert_array_equal(result, partial)
            try:
                measurement.start_fifo()
            except RuntimeError as err:
                assert "Reset measurement outputs" in str(err)
            else:
                raise AssertionError("Expected restart to require an output reset")
            measurement.reset_output()
            assert measurement.get_batches_done() == 0
            assert measurement.get_acquisition_stats()["timeouts"] == 0
    finally:
        measurement.free()
    return {"timeout_before_data_batches": 0, "timeout_after_data_batches": 1,
            "partial_readback_preserved": True, "reset_and_reuse": True}


def check_overrun(module, card):
    segment, batch = 1248, 1024
    card.configure("continuous", segment, rate=1_250_000_000)
    measurement = measurer(module, card, segment, batch, 1024, "average")
    try:
        measurement.start_fifo()
        deadline = time.monotonic() + 8
        while not card.get(STATUS) & OVERRUN:
            if time.monotonic() >= deadline:
                raise AssertionError("Expected the undrained FIFO to overrun")
            time.sleep(0.01)
        try:
            measurement.measure_batches(128)
        except RuntimeError:
            if measurement.get_acquisition_stats()["last_stop_reason"] != module.FifoStopReason.OVERRUN:
                raise
        else:
            raise AssertionError("Expected the overrun to be reported")
        stats = measurement.get_acquisition_stats()
        assert stats["fifo_starts"] == stats["overruns"] == 1
        assert stats["last_stop_reason"] == module.FifoStopReason.OVERRUN
        assert stats["reset_required"] and not measurement.is_fifo_active()
        assert stats["completed_batches"] == measurement.get_batches_done() < 128
        return {"overruns": 1, "completed_batches": stats["completed_batches"], "fifo_starts": 1}
    finally:
        measurement.free()


def check_buffer_bounds(module, card):
    card.configure("triggered", 1248)
    for batch, capacity, error in ((1024, 0, "positive"), (1024, 2**64 - 1, "transfer buffer"),
                                   (1, 2, "aligned")):
        try:
            measurer(module, card, 1248, batch, 2, "average", fifo_notifications=capacity)
        except RuntimeError as err:
            if error not in str(err):
                raise
        else:
            raise AssertionError(f"Accepted invalid FIFO capacity {capacity} at batch {batch}")
    return {"rejected_zero": True, "rejected_overflow": True, "rejected_unaligned": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--segment", type=int, default=1248)
    parser.add_argument("--batches", type=int, nargs="+", default=[1024])
    parser.add_argument("--averages", type=int, default=1048576)
    parser.add_argument("--layout", choices=["one_complex", "two_complex"], default="two_complex")
    parser.add_argument("--oversampling", type=int, choices=[1, 2, 4], default=1)
    parser.add_argument("--rate", type=int, help="Override the requested sample rate in Hz per physical channel")
    parser.add_argument("--external-reference-hz", type=int,
                        help="Use the connected external reference clock at this frequency")
    parser.add_argument("--delay", type=int, help="Override the trigger delay in samples")
    parser.add_argument("--kinds", nargs="+", choices=["triggered", "continuous"],
                        default=["triggered", "continuous"])
    parser.add_argument("--modes", nargs="+", choices=["average", "average_g1", "all_correlators"],
                        default=["average", "all_correlators"])
    parser.add_argument("--profile", action="store_true", help="Capture one warmed FIFO run with CUDA profiler API")
    parser.add_argument("--cuda-graphs", action="store_true",
                        help="Prepare opt-in CUDA Graphs after warm-up and before timed FIFO capture")
    parser.add_argument("--check-errors", action="store_true")
    parser.add_argument("--poll-every-batches", type=int, default=0,
                        help="Read all selected outputs after each interval while the FIFO runs")
    parser.add_argument("--fifo-notifications", type=int,
                        help="Override the number of notifications in the pinned FIFO buffer")
    parser.add_argument("--errors-only", action="store_true")
    args = parser.parse_args()
    if args.profile and (args.repeats != 1 or len(args.kinds) * len(args.modes) * len(args.batches) != 1
                         or args.errors_only or args.check_errors):
        parser.error("--profile requires one repeat and one workload")
    if args.external_reference_hz is not None and args.external_reference_hz <= 0:
        parser.error("--external-reference-hz must be positive")
    if args.poll_every_batches < 0:
        parser.error("--poll-every-batches must be nonnegative")
    if args.fifo_notifications is not None and args.fifo_notifications < 1:
        parser.error("--fifo-notifications must be positive")
    channels = 2 if args.layout == "one_complex" else 4
    if args.layout == "one_complex" and args.modes != ["average"]:
        parser.error("one_complex supports only --modes average")
    if args.rate is not None and args.rate <= 0 or args.delay is not None and args.delay < 0:
        parser.error("Use a positive sample rate and nonnegative trigger delay")
    if args.repeats < 1 or args.segment <= 32 or args.segment % args.oversampling or args.averages <= 0 or any(
        batch <= 0 or args.averages % batch or not 4096 <= channels * args.segment * batch <= 0xffffffff
        or channels * args.segment * batch % 4096 for batch in args.batches
    ):
        parser.error("Use positive sizes, batch divisors and notifications aligned to 4096 bytes")
    args.output.touch(exist_ok=False)
    path = _find_module(args.build_dir).resolve()
    gpu = Cuda()
    module = _load_module(path)
    card = Card()
    result = {
        "module": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "gpu": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,pci.bus_id,memory.total", "--format=csv"],
            text=True,
        ),
        "card_type": card.get(2000), "cases": [],
    }
    try:
        if not card.get(STATUS) & 4:
            raise RuntimeError("Digitizer is busy")
        saved = {register: card.get(register) for register in SETTINGS}
        try:
            if not args.errors_only:
                for kind in args.kinds:
                    for mode in args.modes:
                        for batch in args.batches:
                            try:
                                case = benchmark(module, gpu, card, kind, mode, batch, args)
                            except RuntimeError as err:
                                case = dict(kind=kind, mode=mode, batch=batch, segment=args.segment,
                                            averages=args.averages, error=str(err))
                            result["cases"].append(case)
                            print(json.dumps(case), flush=True)
            if args.check_errors or args.errors_only:
                result["timeout_checks"] = check_timeouts(module, card)
                result["overrun_check"] = check_overrun(module, card)
                if hasattr(module.AverageFieldMeasurer, "get_fifo_buffer_bytes"):
                    result["fifo_buffer_checks"] = check_buffer_bounds(module, card)
        finally:
            card.put(COMMAND, STOP)
            for register, value in saved.items():
                card.put(register, value)
            card.put(COMMAND, APPLY)
            result["restored_settings"] = all(card.get(register) == value for register, value in saved.items())
            result["card_status_after_restore"] = card.get(STATUS)
    finally:
        card.driver.spcm_vClose(card.handle)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
