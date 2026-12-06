"""Measure a synthetic table audit. Memory means peak Python allocations."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import tracemalloc
from time import perf_counter

import numpy as np
import pandas as pd

from scidataguard import ColumnSpec, DatasetSchema, ScientificDataset, audit
from scidataguard.provenance import software_metadata


def sample(rows: int, columns: int, seed: int) -> ScientificDataset:
    """Generate seeded normal observations with deterministic missing rows."""
    rng = np.random.default_rng(seed)
    matrix = rng.normal(0, 1, size=(rows, columns))
    matrix[::29] = np.nan
    names = [f"channel_{index}" for index in range(columns)]
    schema = DatasetSchema(
        columns=tuple(
            ColumnSpec(name, "float", unit="m", min_value=-4, max_value=4) for name in names
        )
    )
    return ScientificDataset(pd.DataFrame(matrix, columns=pd.Index(names)), schema)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[1000, 100000])
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(*args.rows, args.columns, args.repeat) <= 0:
        parser.error("Rows, columns, and repetitions must be positive")
    for count in args.rows:
        dataset = sample(count, args.columns, args.seed)
        times = []
        for _ in range(args.repeat):
            start = perf_counter()
            audit(dataset)
            times.append(perf_counter() - start)
        tracemalloc.start()
        try:
            audit(dataset)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        print(
            json.dumps(
                {
                    "rows": count,
                    "columns": args.columns,
                    "seed": args.seed,
                    "repetitions": args.repeat,
                    "median_seconds": statistics.median(times),
                    "min_seconds": min(times),
                    "max_seconds": max(times),
                    "peak_python_allocation_bytes": peak,
                    "platform": platform.system(),
                    "machine": platform.machine(),
                    "software": software_metadata(),
                }
            )
        )


if __name__ == "__main__":
    main()
