"""Summarize one warm CUDA compute range exported by Nsight Systems."""

import argparse
from itertools import accumulate
import json
from pathlib import Path
import sqlite3


def summarize(path, oversampling, samples_per_launch):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        tables = {name for name, in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        activity_names = {
            "CUPTI_ACTIVITY_KIND_KERNEL": "shortName",
            "CUPTI_ACTIVITY_KIND_MEMCPY": "NULL",
            "CUPTI_ACTIVITY_KIND_MEMSET": "NULL",
            "CUPTI_ACTIVITY_KIND_GRAPH_TRACE": "NULL",
        }
        work = " UNION ALL ".join(
            f"SELECT start, end, correlationId, {name} FROM {table}"
            for table, name in activity_names.items() if table in tables
        )
        if not work:
            raise ValueError(f"No CUDA work in {path}")
        rows = db.execute(f"""
            WITH work(start, end, correlationId, name) AS ({work})
            SELECT w.start, w.end, r.start, s.value
            FROM work w
            LEFT JOIN CUPTI_ACTIVITY_KIND_RUNTIME r USING (correlationId)
            LEFT JOIN StringIds s ON s.id = w.name
            ORDER BY w.start, w.end
        """).fetchall()
        h2d = db.execute("""
            SELECT COUNT(*), COALESCE(SUM(bytes), 0), COALESCE(SUM(end - start), 0)
            FROM CUPTI_ACTIVITY_KIND_MEMCPY
            WHERE copyKind = 1
        """).fetchone() if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables else (0, 0, 0)
        runtime = db.execute("""
            SELECT s.value, COUNT(*), SUM(r.end - r.start) / 1e6
            FROM CUPTI_ACTIVITY_KIND_RUNTIME r
            JOIN StringIds s ON s.id = r.nameId
            GROUP BY s.value
            ORDER BY SUM(r.end - r.start) DESC
        """).fetchall()
    if not rows:
        raise ValueError(f"No CUDA work in {path}")
    earliest_submit = reversed(list(accumulate(
        (api if api is not None else -1 for _, _, api, *_ in reversed(rows)), min
    )))
    busy_until = rows[0][0]
    gpu_idle = host_before_submit = longest_gap = 0
    finish_ns = finish_calls = 0
    for (start, end, _, name), submit in zip(rows, earliest_submit):
        if start > busy_until:
            gap = start - busy_until
            gpu_idle += gap
            longest_gap = max(longest_gap, gap)
            host_before_submit += max(0, min(start, submit) - busy_until)
        busy_until = max(busy_until, end)
        if name and "finishFiltered" in name:
            finish_ns += end - start
            finish_calls += 1
    span = busy_until - rows[0][0]
    finish_bytes = samples_per_launch * finish_calls * 8 * (2 * oversampling + 4) if samples_per_launch else None
    return {
        "trace": str(path),
        "gpu_span_ms": span / 1e6,
        "gpu_idle_ms": gpu_idle / 1e6,
        "longest_gpu_idle_us": longest_gap / 1e3,
        "idle_before_next_submission_ms": host_before_submit / 1e6,
        "idle_before_next_submission_pct": 100 * host_before_submit / span,
        "work_activities": len(rows),
        "missing_api_correlation": sum(api is None for _, _, api, *_ in rows),
        "h2d_copies": h2d[0],
        "h2d_bytes": h2d[1],
        "h2d_summed_gpu_ms": h2d[2] / 1e6,
        "cuda_runtime_calls": {name: {"calls": count, "summed_wall_ms": ms}
                               for name, count, ms in runtime},
        "post_filter_kernel_calls": finish_calls,
        "post_filter_logical_gb_s": finish_bytes / finish_ns if finish_ns and finish_bytes else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, nargs="+")
    parser.add_argument("--oversampling", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--samples-per-launch", type=int, help="Processed samples per field per batch")
    args = parser.parse_args()
    if args.samples_per_launch is not None and args.samples_per_launch <= 0:
        parser.error("--samples-per-launch must be positive")
    print(json.dumps([summarize(path, args.oversampling, args.samples_per_launch) for path in args.trace], indent=2))


if __name__ == "__main__":
    main()
