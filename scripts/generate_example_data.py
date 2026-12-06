"""Generate the deterministic, deliberately imperfect laboratory example."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def generate(path: Path) -> None:
    """Write a small, seedless synthetic fixture with known anomalies."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["sample_id", "timestamp", "temperature", "pressure", "u_pressure"])
        writer.writerows(
            [
                ("001", "2024-01-01T00:00:00Z", 0, 100, 0.2),
                ("002", "2024-01-01T00:01:00Z", 10, 101, 0.3),
                ("003", "2024-01-01T00:02:00Z", "", 102, 0.2),
                ("004", "2024-01-01T00:03:00Z", 20, -1, 0.1),
            ]
        )


if __name__ == "__main__":
    generate(ROOT / "data" / "synthetic_measurements.csv")
