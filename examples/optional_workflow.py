"""Run a local pipeline twice and recover a known synthetic spectral peak."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scidataguard import ScientificDataset
from scidataguard.pipeline import plan_pipeline, run_pipeline
from scidataguard.signals import fft_amplitude
from scidataguard.timeseries import audit_time, interpolate
from scidataguard.visuals import write_html_report

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="An existing output directory")
    args = parser.parse_args()
    config = ROOT / "examples/pipeline.yaml"
    fingerprints = []
    for name in ("run-1", "run-2"):
        output = args.output / name
        output.mkdir()
        plan_pipeline(config, project_root=ROOT, output_root=output)
        result = run_pipeline(config, project_root=ROOT, output_root=output)
        if result.status != "ok" or result.dataset is None:
            raise SystemExit(result.stages[-1].error)
        report = json.loads(result.artifacts[0].read_text())
        fingerprints.append(report["provenance"]["content_fingerprint"])
        write_html_report(result.dataset, output / "audit.html")
    print(f"Repeated content fingerprints match: {fingerprints[0] == fingerprints[1]}")

    sample_rate, frequency = 128, 8
    time = np.arange(256) / sample_rate
    rng = np.random.default_rng(34)
    signal = np.sin(2 * np.pi * frequency * time) + rng.normal(0, 0.05, len(time))
    spectrum = fft_amplitude(signal, sample_rate, sample_times=time)
    print(f"Synthetic peak: {spectrum.frequency_hz[np.argmax(spectrum.values)]:.1f} Hz")

    environmental = ScientificDataset(
        pd.DataFrame(
            {
                "timestamp": [
                    "2024-01-01T00:00:00Z",
                    "2024-01-01T00:00:01Z",
                    "2024-01-01T00:00:02Z",
                    "2024-01-01T00:00:08Z",
                ],
                "level": [9.0, np.nan, 11.0, 15.0],
            }
        )
    )
    audit = audit_time(environmental, "timestamp", gap_factor=1.4)
    filled = interpolate(environmental, "timestamp", "level", max_gap_seconds=2)
    print(f"Environmental gap rows: {audit.gaps}; imputed rows: {filled.imputed_rows}")


if __name__ == "__main__":
    main()
