"""Check batch-dependent complex64 rounding at a fixed segment count."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from benchmark_pipeline import Cuda, _find_module, _load_module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--segment", type=int, default=1248)
    parser.add_argument("--averages", type=int, default=1048576)
    parser.add_argument("--batches", type=int, nargs="+", default=[256, 512, 1024, 2048, 4096])
    parser.add_argument("--oversampling", type=int, choices=[1, 2, 4], default=1)
    parser.add_argument("--cuda-graphs", action="store_true")
    args = parser.parse_args()
    if args.segment <= 0 or args.segment % args.oversampling or args.averages <= 0 or any(
        batch <= 0 or args.averages % (4 * batch) for batch in args.batches
    ):
        parser.error("Use positive sizes, resampling divisibility and batches that divide each quarter")
    args.output.touch(exist_ok=False)
    cuda = Cuda()
    path = _find_module(args.build_dir).resolve()
    module = _load_module(path)

    rng = np.random.default_rng(42)
    raw_background = rng.integers(-70, 71, (args.segment, 4), dtype=np.int8)
    variation = rng.integers(-3, 4, (args.segment, 4), dtype=np.int8)
    length = args.segment // args.oversampling

    def process(raw):
        values = raw.astype(np.float64)
        fields = (values[:, 0::2] + 1j * values[:, 1::2]).T
        return fields.reshape(2, length, args.oversampling).mean(axis=-1)

    subtraction = (process(raw_background) - (0.001 + 0.002j)).astype(np.complex64)
    inputs = (raw_background + variation, raw_background, raw_background - variation)
    weights = (0.25, 0.5, 0.25)
    processed = [process(raw) - subtraction for raw in inputs]
    average_ref = sum(weight * field for weight, field in zip(weights, processed))
    g1_ref = sum(weight * np.outer(field[1].conj(), field[0]) for weight, field in zip(weights, processed))
    cases = []
    baseline_outputs = None
    for batch in args.batches:
        measurement = module.AverageFieldMeasurer(
            args.averages, batch, args.segment, 1, args.oversampling, "average_g1", "two_complex",
        )
        try:
            measurement.set_amplitude(128)
            measurement.set_firwin([1 + 0j] * args.segment)
            measurement.set_intermediate_frequency(0.0)
            measurement.set_subtraction_trace_array(subtraction)
            for field in range(2):
                measurement.set_calibration(field, 1.0, 0.0, 0.0, 0.0)
            if args.cuda_graphs:
                measurement.set_cuda_graph_replay(True)
                assert measurement.is_cuda_graph_replay_enabled()
            start = time.perf_counter()
            for raw, quarters in zip(inputs, (1, 2, 1)):
                measurement.set_test_input(raw.ravel().tolist())
                measurement.measure_test_batches(quarters * (args.averages // (4 * batch)))
            cuda.sync()
            seconds = time.perf_counter() - start
            average = measurement.get_average_field_array()
            g1 = measurement.get_g1_correlator_array()
            average_passed = np.allclose(average, average_ref, rtol=3e-5, atol=3e-4)
            g1_passed = np.allclose(g1, g1_ref, rtol=3e-5, atol=3e-4)
            if baseline_outputs is None:
                baseline_outputs = (average, g1)
            row = dict(batch=batch, seconds=seconds,
                       average_within_tolerance=bool(average_passed),
                       g1_within_tolerance=bool(g1_passed),
                       average_max_abs_mv=float(np.max(np.abs(average - average_ref))),
                       g1_max_abs_mv2=float(np.max(np.abs(g1 - g1_ref))),
                       average_max_delta_mv=float(np.max(np.abs(average - baseline_outputs[0]))),
                       g1_max_delta_mv2=float(np.max(np.abs(g1 - baseline_outputs[1]))))
            print(json.dumps(row), flush=True)
            cases.append(row)
        finally:
            measurement.free()

    args.output.write_text(json.dumps(dict(
        segment=args.segment, averages=args.averages, second_oversampling=args.oversampling,
        cuda_graphs=args.cuda_graphs,
        binary_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), avg_reference_mv=float(np.max(np.abs(average_ref))),
        cases=cases,
    ), indent=2) + "\n", encoding="utf-8")
    failed_batches = [row["batch"] for row in cases
                      if not (row["average_within_tolerance"] and row["g1_within_tolerance"])]
    if failed_batches:
        raise SystemExit(f"Weak-signal tolerance exceeded at batch sizes {failed_batches}")


if __name__ == "__main__":
    main()
