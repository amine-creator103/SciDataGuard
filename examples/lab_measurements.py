"""Audit synthetic laboratory data, converting pressure and its uncertainty."""

import argparse
from pathlib import Path

from scidataguard import DatasetSchema, audit, convert_units, read_csv
from scidataguard.reporting import write_json_report

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    path = ROOT / "data" / "synthetic_measurements.csv"
    schema_path = ROOT / "data" / "lab-schema.json"
    dataset = read_csv(path, schema=DatasetSchema.from_json(schema_path))
    converted = convert_units(dataset, "pressure", "Pa")
    result = audit(converted)
    write_json_report(result, args.output, protected=(path, schema_path))
    print(result["validation"]["counts_by_rule"])


if __name__ == "__main__":
    main()
