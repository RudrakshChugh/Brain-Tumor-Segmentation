"""Audit the dataset and print the patient-wise split summary.

Usage:
    python scripts/audit_dataset.py --root <dataset-root> --split-out split.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from brainseg.data import (  # noqa: E402
    discover_slices,
    patient_ids,
    save_split,
    split_patients,
    summarise,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-out", default="split.json")
    args = parser.parse_args()

    records = discover_slices(args.root)
    split = split_patients(patient_ids(records), seed=args.seed)
    save_split(split, args.split_out)
    print(json.dumps(summarise(records, split), indent=2))
    print(f"Split written to {args.split_out}")


if __name__ == "__main__":
    main()
