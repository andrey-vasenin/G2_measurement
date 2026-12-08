"""Recommend a batch from matching synthetic and pinned FIFO reports."""

import argparse
import json
from pathlib import Path
from statistics import median


def fifo_fill_stable(samples, limit):
    return all(
        len(run) >= 2 and max(run) <= limit
        and median(run[-2:]) - median(run[:2]) <= 62
        for run in samples
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fifo", type=Path, required=True, help="Report from benchmark_fifo.py")
    parser.add_argument("--gpu", type=Path, required=True, help="Report from benchmark_pipeline.py")
    parser.add_argument("--kind", choices=("triggered", "continuous"), required=True)
    parser.add_argument("--segment", type=int, required=True)
    parser.add_argument("--averages", type=int, required=True)
    parser.add_argument("--rate", type=int, required=True, help="Actual sample rate in Hz per physical channel")
    parser.add_argument("--delay", type=int, required=True, help="Trigger delay in samples in the FIFO report")
    parser.add_argument("--layout", choices=("one_complex", "two_complex"), required=True)
    parser.add_argument("--mode", choices=("average", "average_g1", "all_correlators"), required=True)
    parser.add_argument("--oversampling", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--batch", type=int, help="Evaluate only this explicit batch size")
    parser.add_argument("--max-device-mib", type=float, default=float("inf"),
                        help="Budget for the sampled GPU allocation delta")
    parser.add_argument("--max-pinned-mib", type=float, default=float("inf"))
    parser.add_argument("--max-first-notification-ms", type=float, default=float("inf"),
                        help="Limit the worst startup-to-input-copy latency observed in the FIFO repeats")
    parser.add_argument("--max-fill-permille", type=int, default=125)
    parser.add_argument("--near-best-percent", type=float, default=2.0)
    args = parser.parse_args()
    if args.averages <= 0 or args.segment <= 0 or args.segment % args.oversampling:
        parser.error("Use positive sizes and a segment divisible by oversampling")
    if args.batch is not None and (args.batch <= 0 or args.averages % args.batch):
        parser.error("The explicit batch must divide the requested average count")
    if not 0 <= args.near_best_percent < 100 or not 0 <= args.max_fill_permille <= 1000:
        parser.error("Invalid throughput tolerance or fill limit")
    fifo = json.loads(args.fifo.read_text(encoding="utf-8"))
    gpu = json.loads(args.gpu.read_text(encoding="utf-8"))
    if fifo["sha256"] != gpu["module_sha256"] or fifo["gpu"].strip() != gpu["gpu"].strip():
        parser.error("FIFO and synthetic reports must use the same binary and GPU")

    workload = dict(segment=args.segment, layout=args.layout, mode=args.mode,
                    second_oversampling=args.oversampling)

    def matches(case, target):
        return all(case.get(key) == value for key, value in target.items())

    synthetic = {case["batch"]: case for case in gpu["cases"] if matches(case, workload)}
    fifo_workload = dict(workload, kind=args.kind, averages=args.averages,
                         actual_sample_rate_hz=args.rate, delay_samples=args.delay)
    eligible = []
    for case in fifo["cases"]:
        if "error" in case or not matches(case, fifo_workload):
            continue
        batch = case["batch"]
        if args.batch is not None and batch != args.batch:
            continue
        if batch <= 0 or args.averages % batch or batch not in synthetic:
            continue
        if not 4096 <= case["notify_bytes"] <= 0xffffffff or case["notify_bytes"] % 4096:
            continue
        fills = case["fills_permille"]
        if not fifo_fill_stable(fills, args.max_fill_permille):
            continue
        device_mib = synthetic[batch]["sampled_device_delta_mib"]
        pinned_mib = 4 * case["notify_bytes"] / 2**20
        worst_first_ms = 1000 * max(case["first_notification_s"])
        if (device_mib > args.max_device_mib or pinned_mib > args.max_pinned_mib
                or worst_first_ms > args.max_first_notification_ms):
            continue
        eligible.append(dict(
            batch=batch, fifo_mib_s=case["mib_s"], segments_s=case["segments_s"],
            gpu_mib_s=synthetic[batch]["input_mib_s"], max_fifo_fill_permille=max(map(max, fills)),
            worst_first_notification_ms=worst_first_ms, sampled_device_mib=device_mib,
            pinned_mib=pinned_mib,
        ))
    if not eligible:
        parser.error("No stable measured batch matches the workload and limits")
    best_rate = max(row["fifo_mib_s"] for row in eligible)
    near_best = [row for row in eligible if row["fifo_mib_s"] >= best_rate * (1 - args.near_best_percent / 100)]
    # Prefer spare processing capacity where synthetic timing shows it.
    with_headroom = [row for row in near_best if row["gpu_mib_s"] >= 1.10 * row["fifo_mib_s"]]
    selected = min(with_headroom or near_best, key=lambda row: (
        row["worst_first_notification_ms"], row["pinned_mib"], -row["fifo_mib_s"],
    ))
    print(json.dumps(dict(
        recommendation=selected, eligible_batches=sorted(eligible, key=lambda row: row["batch"]),
        workload=fifo_workload, binary_sha256=fifo["sha256"], gpu=fifo["gpu"].strip(),
        card_type=fifo["card_type"],
    ), indent=2))


if __name__ == "__main__":
    main()
