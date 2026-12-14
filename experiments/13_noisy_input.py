#!/usr/bin/env python3
"""Measure RMSE and SSIM for the unprocessed noisy inputs on the BSDS500 test split."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=ROOT / "data" / "study",
        help="parent of the BSDS500 manifest and crops created by run_study.py prepare",
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "runs" / "bsds500_noisy_input.csv",
        help="destination for one row per test photograph",
    )
    args = parser.parse_args()

    from amdi.metrics import rmse, ssim
    from learned_amdi.config import load_json
    from learned_amdi.selector_study.cases import iter_cases

    config = load_json(ROOT / "configs" / "publication.json")
    rows = [
        (
            case.case_id,
            case.noise_seed,
            rmse(case.noisy, case.truth),
            ssim(case.noisy, case.truth, data_range=1.0),
        )
        for case in iter_cases("bsds500", config, args.data_dir)
    ]
    if len(rows) != 200 or len({row[0] for row in rows}) != 200:
        raise ValueError("Expected 200 distinct photographs from the BSDS500 test split")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("case_id", "noise_seed", "noisy_rmse", "noisy_ssim"))
        writer.writerows(rows)
    print(f"Mean noisy-input RMSE {mean(row[2] for row in rows):.9f}")
    print(f"Mean noisy-input SSIM {mean(row[3] for row in rows):.9f}")


if __name__ == "__main__":
    main()
