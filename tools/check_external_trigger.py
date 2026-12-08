"""Verify counted HDAWG MARK 5 bursts through Spectrum EXT0 and GPU FIFO."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

import numpy as np
from zhinst.core import compile_seqc, ziDAQServer

from benchmark_fifo import (
    APPLY, CARD_MODE, CLOCK, COMMAND, DELAY, EXTERNAL_REFERENCE, FILL, REFERENCE_CLOCK,
    SETTINGS, STATUS, STOP, TIMEOUT, TRIGGER_OR, Card, Cuda, _find_module,
    _load_module, measurer, time_readback,
)


CORE = 2
PROGRAM_NAME = "AverageField-mark5-validation"
MARKER_SOURCE = 4
EXT0_MASK, POSITIVE_EDGE = 2, 1
EXT0_COUPLING, EXT0_MODE, EXT0_LEVEL0, TRIGGER_COUNTER = 40120, 40510, 42320, 200905
SEGMENT, CHANNELS, POLL_SEGMENTS, STARTUP_PULSES = 1248, 4, 131072, 4096


def acquire(card, gpu, module, daq, core, pulses, duration_s, args):
    notifications = args.fifo_segments // args.batch
    measurement = measurer(module, card, SEGMENT, args.batch, pulses // args.batch,
                           "all_correlators", fifo_notifications=None if notifications == 4 else notifications)
    getters = (
        "get_average_field_array", "get_s21_array", "get_g1_correlator_array",
        "get_g1_other_correlators_array", "get_cross_power_array", "get_cross_spectrum_array",
    )
    result = {"programmed_pulses": pulses, "polls": []}
    try:
        if args.cuda_graphs:
            setup_start = time.perf_counter()
            measurement.set_cuda_graph_replay(True)
            result["graph_setup_s"] = time.perf_counter() - setup_start
            if not measurement.is_cuda_graph_replay_enabled():
                raise RuntimeError("CUDA Graph replay did not enable")
        measurement.start_fifo()
        # Allow the pretrigger buffer to fill and test for unexpected edges.
        time.sleep(0.03)
        result["counter_at_arm"] = card.get(TRIGGER_COUNTER)
        if result["counter_at_arm"]:
            raise RuntimeError("EXT0 counted edges before the HDAWG was started")

        start = time.perf_counter()
        daq.syncSetInt(f"{core}/enable", 1)
        remaining = pulses // args.batch
        while remaining:
            count = min(POLL_SEGMENTS // args.batch, remaining)
            measurement.measure_batches(count)
            remaining -= count
            result["polls"].append({"fill_permille": card.get(FILL)})
            if remaining:
                poll_start = time.perf_counter()
                timings, outputs = time_readback(measurement, getters)
                del outputs
                result["polls"][-1].update(
                    getters_s=timings, stall_s=time.perf_counter() - poll_start,
                    fill_after_poll_permille=card.get(FILL),
                )
        gpu.sync()
        result["seconds_through_gpu_completion"] = time.perf_counter() - start

        deadline = start + duration_s + 2.0
        while daq.getInt(f"{core}/enable"):
            if time.perf_counter() >= deadline:
                raise RuntimeError("The finite HDAWG sequence did not finish")
            time.sleep(0.01)
        result["counter_after_burst"] = card.get(TRIGGER_COUNTER)
        result["card_status_after_burst"] = card.get(STATUS)
        stats = measurement.get_acquisition_stats()
        if (result["counter_after_burst"] != pulses or stats["completed_segments"] != pulses
                or stats["fifo_starts"] != 1 or stats["timeouts"] or stats["overruns"]
                or result["card_status_after_burst"] & 0xC00):
            raise RuntimeError("HDAWG burst, Spectrum counter and FIFO output did not agree")
        _, outputs = time_readback(measurement, getters)
        main = outputs["get_g1_correlator_array"]
        reordered, creation, annihilation = outputs["get_g1_other_correlators_array"]
        result["matrix_identities_exact"] = bool(
            np.array_equal(reordered, main.T) and np.array_equal(creation, annihilation.conj().T)
        )
        if not result["matrix_identities_exact"] or not all(np.isfinite(v).all() for v in outputs.values()):
            raise RuntimeError("Correlator output failed its final checks")
    except RuntimeError as err:
        result["error"] = str(err)
        result["counter_on_error"] = card.get(TRIGGER_COUNTER)
    finally:
        try:
            daq.syncSetInt(f"{core}/enable", 0)
            stats = measurement.get_acquisition_stats()
            stats["last_stop_reason"] = stats["last_stop_reason"].name
            result["acquisition"] = stats
        finally:
            try:
                measurement.stop_fifo()
            finally:
                measurement.free()
    return result


def run(args, report):
    daq = ziDAQServer("localhost", 8004, 6, allow_version_mismatch=args.allow_version_mismatch)
    if "DEV8495" not in daq.getString("/zi/devices/connected").upper().replace(",", " ").split():
        daq.connectDevice("dev8495", "1GbE")
    dev = "/dev8495"
    core = f"{dev}/awgs/{CORE}"
    marker = f"{dev}/triggers/out/{2 * CORE}"
    if any(daq.getInt(f"{dev}/awgs/{index}/enable") for index in range(4)):
        raise RuntimeError("The diagnostic needs an idle HDAWG")
    elf_name = f"{core}/elf/name"
    if daq.getInt(f"{core}/elf/length"):
        resident_name = daq.get(elf_name, flat=True)[elf_name][0]["vector"]
        if resident_name not in (PROGRAM_NAME, args.replace_program_named):
            raise RuntimeError(f"Core 2 already has a program named {resident_name!r}")
    if any(daq.getInt(f"{dev}/sigouts/{index}/on") for index in range(8)):
        raise RuntimeError("The diagnostic needs the HDAWG analog outputs disabled")
    if (daq.getInt(f"{dev}/system/awg/channelgrouping") != 0
            or daq.getInt(f"{core}/time") != 0
            or daq.getInt(f"{core}/synchronization/enable")):
        raise RuntimeError("Expected independent two-output cores at the HDAWG base sampling rate")

    sample_rate = daq.getDouble(f"{dev}/system/clocks/sampleclock/freq")
    device_type = daq.getString(f"{dev}/features/devtype")
    device_options = daq.getString(f"{dev}/features/options")
    original_awg = {f"{core}/single": daq.getInt(f"{core}/single"),
                    f"{marker}/source": daq.getInt(f"{marker}/source"),
                    f"{marker}/delay": daq.getDouble(f"{marker}/delay")}
    report["hdawg"] = dict(device="dev8495", core=CORE, marker_output=5,
                           sample_rate_hz=sample_rate, marker_high_samples=32,
                           labone_server_version=daq.getString("/zi/about/version"))
    module_path = _find_module(args.build_dir).resolve()
    report.update(module=str(module_path), sha256=hashlib.sha256(module_path.read_bytes()).hexdigest())
    gpu = Cuda()
    module = _load_module(module_path)
    card = Card()
    try:
        if not card.get(STATUS) & 4:
            raise RuntimeError("Digitizer is busy")
        saved = {register: card.get(register) for register in (*SETTINGS, EXT0_COUPLING, EXT0_MODE, EXT0_LEVEL0)}
        try:
            actual_rate = card.configure("triggered", SEGMENT, auto=False,
                                         delay=0, external_reference_hz=args.external_reference_hz)
            card.put(EXT0_COUPLING, 0)
            card.put(EXT0_MODE, POSITIVE_EDGE)
            card.put(EXT0_LEVEL0, 1000)
            card.put(TRIGGER_OR, EXT0_MASK)
            card.put(TIMEOUT, 1_500)
            card.put(COMMAND, APPLY)
            report["spectrum"] = dict(
                input="EXT0", mode=card.get(CARD_MODE), trigger_mask=card.get(TRIGGER_OR),
                rising_edge_mode=card.get(EXT0_MODE), level_mv=card.get(EXT0_LEVEL0),
                segment=SEGMENT, batch=args.batch, channels=CHANNELS,
                fifo_buffer_bytes=args.fifo_segments * SEGMENT * CHANNELS,
                actual_sample_rate_hz=actual_rate, delay_samples=card.get(DELAY),
                clock_mode=card.get(CLOCK), reference_hz=card.get(REFERENCE_CLOCK)
                if card.get(CLOCK) == EXTERNAL_REFERENCE else None,
            )
            daq.set([(f"{core}/single", 1), (f"{marker}/source", MARKER_SOURCE),
                     (f"{marker}/delay", 0.0)])
            daq.sync()
            workloads = [(STARTUP_PULSES, 4800, 1),
                         *((args.segments, period, args.repeats) for period in args.period_samples)]
            for pulses, period, repeats in workloads:
                seqc = f"""wave marker_only = join(marker(32, 1), zeros({period - 32}));
wave silent = zeros({period});
repeat ({pulses}) {{
    playWave(1, marker_only, 2, silent);
}}
waitWave();
"""
                elf, _ = compile_seqc(seqc, device_type, device_options, index=CORE,
                                      samplerate=sample_rate, filename=PROGRAM_NAME)
                daq.setVector(f"{core}/elf/data", elf)
                daq.sync()
                deadline = time.monotonic() + 5.0
                while not daq.getInt(f"{core}/ready"):
                    if time.monotonic() >= deadline:
                        raise RuntimeError("HDAWG core did not become ready after ELF upload")
                    time.sleep(0.01)
                runs = []
                case = dict(period_samples=period, nominal_trigger_rate_hz=sample_rate / period,
                            seqc=seqc, runs=runs)
                report["cases"].append(case)
                for _ in range(repeats):
                    result = acquire(card, gpu, module, daq, core, pulses, pulses * period / sample_rate, args)
                    runs.append(result)
                    print(f"{period} samples: {result.get('counter_after_burst')} / {pulses} triggers, "
                          f"{result['acquisition']['completed_segments']} GPU segments", flush=True)
                    if "error" in result:
                        raise RuntimeError(result["error"])
                case["median_mib_s"] = pulses * SEGMENT * CHANNELS / 2**20 / statistics.median(
                    result["seconds_through_gpu_completion"] for result in runs
                )
        finally:
            try:
                daq.syncSetInt(f"{core}/enable", 0)
                daq.set(list(original_awg.items()))
                daq.sync()
                readback = {
                    node: daq.get(node, flat=True)[node]["value"][0].item() for node in original_awg
                }
                report["hdawg"]["restored_settings"] = readback == original_awg
                report["hdawg"]["settings_after_run"] = readback
                report["hdawg"]["elf_name_after_run"] = daq.get(elf_name, flat=True)[elf_name][0]["vector"]
            finally:
                card.put(COMMAND, STOP)
                for register, value in saved.items():
                    card.put(register, value)
                card.put(COMMAND, APPLY)
                report["restored_spectrum_settings"] = all(card.get(reg) == value for reg, value in saved.items())
                report["spectrum_status_after_restore"] = card.get(STATUS)
    finally:
        card.driver.spcm_vClose(card.handle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--segments", type=int, default=2**21)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--fifo-segments", type=int, default=4096,
                        help="Host FIFO capacity in segments, independent of batch size")
    parser.add_argument("--cuda-graphs", action="store_true")
    parser.add_argument("--period-samples", nargs="+", type=int, default=[4800, 3840])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--external-reference-hz", type=int, default=10_000_000)
    parser.add_argument("--allow-version-mismatch", action="store_true")
    parser.add_argument("--replace-program-named",
                        help="Replace a known, disabled program with this exact ELF name")
    args = parser.parse_args()
    if (args.batch <= 0 or STARTUP_PULSES % args.batch or args.segments < args.batch or args.segments % args.batch
            or args.fifo_segments < args.batch or args.fifo_segments % args.batch
            or SEGMENT * CHANNELS * args.batch % 4096 or args.repeats < 1):
        parser.error("Use positive repeats, batch-aligned segment counts, and 4096-byte aligned notifications")
    if any(period <= 32 or period % 16 for period in args.period_samples):
        parser.error("Use a marker period greater than 32 and divisible by 16")
    if args.external_reference_hz <= 0:
        parser.error("Use a positive external reference clock frequency")
    args.output.touch(exist_ok=False)
    report = {"cases": [], "poll_every_batches": POLL_SEGMENTS // args.batch,
              "submission_path": "cuda_graph" if args.cuda_graphs else "ordinary"}
    try:
        run(args, report)
    except (RuntimeError, ImportError) as err:
        report["error"] = str(err)
        raise
    finally:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
