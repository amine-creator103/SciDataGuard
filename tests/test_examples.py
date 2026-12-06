import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_lab_example(tmp_path):
    output = tmp_path / "lab.json"
    result = subprocess.run(
        [sys.executable, ROOT / "examples/lab_measurements.py", output],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "out_of_range" in result.stdout
    doc = json.loads(output.read_text())
    assert doc["validation"]["counts_by_rule"] == {"missing_value": 1, "out_of_range": 1}
    assert doc["profile"]["columns"][3]["maximum"] == 102000


def test_uncertainty_example():
    result = subprocess.run(
        [sys.executable, ROOT / "examples/uncertainty_propagation.py"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "20.000 W, standard uncertainty 0.539 W"


def test_optional_workflow(tmp_path):
    import pytest

    pytest.importorskip("yaml")
    result = subprocess.run(
        [sys.executable, ROOT / "examples/optional_workflow.py", tmp_path],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Repeated content fingerprints match: True" in result.stdout
    assert "Synthetic peak: 8.0 Hz" in result.stdout
    assert "Environmental gap rows: (3,); imputed rows: (1,)" in result.stdout
