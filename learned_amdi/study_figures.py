"""Render the six AMDI validation figures from a published or recomputed study."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"Empty figure input: {path}")
    return rows


def _figure_summary(experiments: Path) -> dict:
    # Experiment 09 retains one measurement per test image and training seed.
    seeds = defaultdict(list)
    for row in _rows(experiments / "09_training_seed_robustness/robustness_runs.csv"):
        seeds[int(row["training_seed"])].append(row)
    measures = ("C_rel", "reference_error", "RMSE", "SSIM")
    seed_means = [
        {
            "training_seed": seed,
            **{f"{metric}_mean": fmean(float(row[metric]) for row in cases) for metric in measures},
        }
        for seed, cases in sorted(seeds.items())
    ]
    return {
        "pareto": _rows(experiments / "06_accuracy_occupancy_pareto/pareto_summary.csv"),
        "reward_ablation": _rows(experiments / "08_reward_ablation/ablation_summary.csv"),
        "training_seed_summary": seed_means,
        "vampyr_localization": _rows(experiments / "10_vampyr_localization_crosscheck/regional_localization.csv"),
    }


def build_baseline_figures(
    output: Path,
    *,
    experiment_root: Path | None = None,
    device: str = "cpu",
    checkpoint: Path | None = None,
) -> None:
    """Write six PDF/PNG pairs, taking every computed curve from the given run."""
    output = Path(output).resolve()
    command = [
        sys.executable, str(ROOT / "make_all_manuscript_figures.py"),
        "--outdir", str(output), "--device", device,
    ]
    if experiment_root is None:
        subprocess.run(command, cwd=ROOT, check=True)
        return

    experiments = Path(experiment_root).resolve()
    controls = experiments / "12_section5_controls"
    selected = Path(checkpoint).resolve() if checkpoint else ROOT / "checkpoints/selected/best_policy.pt"
    with TemporaryDirectory() as directory:
        summary = Path(directory) / "figure_data.json"
        summary.write_text(json.dumps(_figure_summary(experiments)), encoding="utf-8")
        command.extend([
            "--summary", str(summary),
            "--diagnostics-dir", str(experiments / "11_section5_diagnostics"),
            "--control-frontiers", str(controls / "pareto_control_frontiers.csv"),
            "--baselines", str(controls / "pareto_baselines.csv"),
            "--transfer-summary", str(controls / "transfer_summary.csv"),
            "--recompute-four-region", "--checkpoint", str(selected),
        ])
        subprocess.run(command, cwd=ROOT, check=True)
