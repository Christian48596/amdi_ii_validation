#!/usr/bin/env python3
"""Train and evaluate Learned Adaptive Multiresolution Diffusion Imaging."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from learned_amdi.selector_study import selected_controls
from tools.results_archive import ensure_for_paths

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
ARCHIVE = ROOT / "results" / "selector_study"
CONFIG = ROOT / "configs" / "publication.json"
CHECKPOINT = ROOT / "checkpoints" / "selected" / "best_policy.pt"
CONTROLS = selected_controls(ROOT)
SUITES = ("holdout", "evolving", "mona_lisa", "bsds500")
SELECTOR_FIGURES = (
    "selector_workflow.pdf",
    "bsds500_128_matched_budgets.pdf",
    "mona_lisa_mona_lisa_allocation.pdf",
    "evolving_tree_sequence.pdf",
)
METHODS = ("retain", "deterministic", "topk", "threshold", "residual", "residual_occ",
           "ppo_first", "ppo", "uniform")


EXPERIMENTS = {
    "environment": (0, "Record the runtime and numerical library versions."),
    "regression": (1, "Check the deterministic AMDI solver against the retained implementation."),
    "alignment": (2, "Check alignment of the propagation and adaptation protocols."),
    "reference": (3, "Validate the uniform-grid reference trajectory."),
    "train-policy": (4, "Train one policy using the specified configuration."),
    "holdout": (5, "Evaluate the selected policy on the nine holdout observations."),
    "pareto": (6, "Measure the accuracy–occupancy tradeoff."),
    "transfer": (7, "Evaluate transfer across spatial resolutions."),
    "ablation": (8, "Compare reward ablations."),
    "robustness": (9, "Evaluate the training-seed ensemble."),
    "localization": (10, "Compare regional refinement and VAMPyR localization."),
    "actions": (11, "Measure adaptation decisions and their energy changes."),
    "controls": (12, "Calibrate and evaluate the classical selection controls."),
    "noisy-input": (13, "Measure RMSE and SSIM of the unprocessed BSDS500 inputs."),
}


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def output_path(value: str | Path) -> Path:
    path = Path(value).expanduser().resolve()
    if path == ROOT or path in ROOT.parents:
        raise argparse.ArgumentTypeError("choose a dedicated output directory")
    if path.is_relative_to(ROOT) and path.relative_to(ROOT).parts[0] in {
        "amdi", "learned_amdi", "experiments", "results", "checkpoints", "configs",
        "tests", "docs", "IMG", "figure_assets", "tools", "data", ".git", ".venv", ".amdi-native",
        ".results-cache", "results.zip",
    }:
        raise argparse.ArgumentTypeError("choose a run directory outside source and archived data")
    return path


def experiment_scripts() -> dict[int, Path]:
    return {int(path.name[:2]): path for path in sorted((ROOT / "experiments").glob("[0-9][0-9]_*.py"))}


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="command", required=True)
    commands = {
        "all": "Train the policies, run the full numerical study, and build the manuscript figures.",
        "train": "Train the distinct policy configurations used in the study.",
        "validate": "Run numerical regression, training, holdout, transfer, and selector controls.",
        "prepare": "Prepare the photographic and painting inputs from downloads or local sources.",
        "evaluate": "Compare selector trajectories on the requested cohorts.",
        "benchmark": "Measure CPU deployment time and peak process memory.",
        "phantom-projection": "Measure the first-tree approximation bound on phantom 8107.",
        "photo-projection": "Check first-tree bounds and first-decision reachability for BSDS500 photos with later refinements.",
        "report": "Regenerate tables and plots from recorded selector measurements.",
        "figures": "Regenerate all ten manuscript figures from recorded measurements.",
        "smoke": "Run a small offline evaluation and generate its report.",
        "experiment": "Run an individual numbered experiment with its own options.",
    }
    default_outputs = {"all": "full", "train": "training", "validate": "experiments",
                       "evaluate": "selector_study", "benchmark": "selector_study",
                       "report": "report", "figures": "figures", "smoke": "smoke",
                       "phantom-projection": "phantom_projection", "photo-projection": "photo_projection"}
    for name, description in commands.items():
        sub = subs.add_parser(name, help=description, description=description)
        if name in default_outputs:
            default = RUNS / default_outputs[name]
            sub.add_argument("--output", type=output_path, default=default,
                             help=f"output directory (default: runs/{default.name})")
        if name in ("train", "all", "validate", "figures"):
            sub.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu",
                             help="device for policy training and coefficient experiments")
        if name in ("all", "validate"):
            sub.add_argument("--use-published-checkpoints", action="store_true",
                             help="evaluate the stored policy family instead of training it")
            sub.add_argument("--vampyr", choices=("auto", "required", "archived"), default="required",
                             help="localization backend (default: compute the projection with VAMPyR)")
        if name == "all":
            sub.add_argument("--plan", action="store_true", help="print the stages and stop before running")
        if name in ("all", "prepare", "evaluate", "benchmark", "smoke", "photo-projection"):
            sub.add_argument("--data-dir", type=Path, default=ROOT / "data" / "study")
        if name in ("all", "prepare"):
            sub.add_argument("--bsds-archive", type=Path, help="local BSDS500 source archive")
            sub.add_argument("--bsds-test-dir", type=Path, help="extracted BSDS500 test images")
            sub.add_argument("--mona-image", type=Path, help="local original C2RMF reproduction")
        if name == "prepare":
            sub.add_argument("--suite", choices=("all", "bsds500", "mona_lisa"), default="all")
        if name in ("all", "validate", "evaluate", "benchmark", "smoke", "train", "phantom-projection", "photo-projection"):
            sub.add_argument("--threads", type=positive_int, default=1, help="CPU numerical threads")
        if name in ("phantom-projection", "photo-projection"):
            sub.add_argument("--config", type=Path, default=CONFIG)
        if name in ("evaluate", "benchmark", "phantom-projection", "photo-projection"):
            sub.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
        if name in ("evaluate", "benchmark", "phantom-projection"):
            sub.add_argument("--controls", type=Path, default=CONTROLS)
        if name == "evaluate":
            sub.add_argument("--suites", choices=SUITES, nargs="+", default=list(SUITES))
            sub.add_argument("--case-limit", type=positive_int, help="evaluate a prefix of each cohort")
        if name in ("benchmark", "all"):
            sub.add_argument("--repetitions", type=positive_int, default=5,
                             help="timed deployments per image following warm-up")
        if name == "benchmark":
            sub.add_argument("--sizes", type=positive_int, nargs="+", default=[32, 64, 128])
            sub.add_argument("--methods", choices=METHODS, nargs="+",
                             default=["deterministic", "threshold", "residual_occ", "ppo_first", "ppo"])
        if name in ("report", "figures", "photo-projection"):
            sub.add_argument("--source", type=Path, default=None if name == "figures" else ARCHIVE,
                             help="selector measurements (default: archived data or the adjacent full run)")
        if name == "figures":
            sub.add_argument("--experiment-root", type=Path, help="fresh results from validate")
            sub.add_argument("--checkpoint", type=Path, help="selected policy for freshly computed panels")
        if name == "experiment":
            scripts = experiment_scripts()
            sub.description += "\n\n" + "\n".join(path.stem.replace("_", " ", 1)
                                                  for path in scripts.values())
            sub.formatter_class = argparse.RawDescriptionHelpFormatter
            sub.add_argument("id", type=int, choices=sorted(scripts), help="experimental protocol number")
            sub.add_argument("arguments", nargs=argparse.REMAINDER, help="options passed to the experiment")
    for name, (_, description) in EXPERIMENTS.items():
        subs.add_parser(name, help=description, description=description, add_help=False)
    return cli


def configure_threads(count: int) -> None:
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = str(count)


def prepare_images(args: argparse.Namespace) -> None:
    from learned_amdi.selector_study.images import main as prepare

    command = ["--output", str(args.data_dir.resolve()), "--suite", getattr(args, "suite", "all")]
    for flag in ("bsds_archive", "bsds_test_dir", "mona_image"):
        value = getattr(args, flag)
        if value is not None:
            command.extend(["--" + flag.replace("_", "-"), str(value.resolve())])
    prepare(command)


def evaluate(args, output, checkpoint, controls, *, smoke=False):
    from learned_amdi.selector_study.protocol import run_study

    suites = ("holdout",) if smoke else tuple(getattr(args, "suites", SUITES))
    run_study(output=output, data_dir=args.data_dir.resolve(), config_path=CONFIG,
              checkpoint=checkpoint, controls_path=controls, suites=suites,
              smoke=smoke, case_limit=getattr(args, "case_limit", None))


def benchmark(args, output, checkpoint, controls):
    from learned_amdi.selector_study.protocol import calibrate_controls
    from learned_amdi.selector_study.timing import run_benchmarks

    calibration = calibrate_controls(output=output, data_dir=args.data_dir.resolve(),
                                     config_path=CONFIG, controls_path=controls)
    subset = {key: getattr(args, key) for key in ("sizes", "methods") if hasattr(args, key)}
    run_benchmarks(output / "timing", config_path=CONFIG, checkpoint_path=checkpoint,
                   controls_path=controls, repetitions=args.repetitions, threads=args.threads,
                   residual_k=calibration["residual_k"],
                   residual_k_occupancy=calibration["residual_k_occupancy"], **subset)


def write_report(source: Path, destination: Path) -> None:
    from learned_amdi.selector_study.report import build_report

    if source.resolve() == destination.resolve():
        raise ValueError("the report directory must differ from the measurement directory")
    build_report(source, report_dir=destination)
    print(f"Tables and figures: {destination}", flush=True)


def write_figures(output, selector_report, *, experiment_root=None, checkpoint=None, device="cpu"):
    from learned_amdi.study_figures import build_baseline_figures

    for filename in SELECTOR_FIGURES:
        if not (selector_report / filename).is_file():
            raise FileNotFoundError(f"Full-cohort figure missing: {selector_report / filename}")
    build_baseline_figures(output, experiment_root=experiment_root, checkpoint=checkpoint, device=device)
    for filename in SELECTOR_FIGURES:
        shutil.copyfile(selector_report / filename, output / filename)
    print(f"Ten manuscript figures: {output}", flush=True)


def full_study(args):
    root = args.output
    selector = root / "selector_study"
    policy_source = ("Load published policy checkpoints" if args.use_published_checkpoints
                     else "Train the selected policy, occupancy-weight family, ablations, and seed ensemble")
    stages = [
        f"Prepare BSDS500 and Mona Lisa inputs in {args.data_dir.resolve()}",
        "Record the environment and check deterministic solver, protocol, and uniform reference",
        policy_source,
        f"Evaluate holdout, Pareto, transfer, ablations, robustness, localization ({args.vampyr}), "
        f"actions, and validation-tuned controls in {root / 'experiments'}",
        f"Evaluate four cohorts and matched budgets in {selector}",
        "Compute the first-tree projection bound and achieved errors on phantom 8107",
        "Measure first-tree bounds and test first-decision replay on photographs with later refinements",
        f"Benchmark CPU time and peak memory with {args.repetitions} repeats per observation",
        "Measure the unprocessed input on all 200 BSDS500 test photographs",
        f"Regenerate cohort tables and report plots in {selector / 'report'}",
        f"Build all ten manuscript figures in {root / 'figures'}",
    ]
    for index, stage in enumerate(stages, start=1):
        print(f"{index}. {stage}", flush=True)
    if args.plan:
        return
    from experiments.validation_suite import run_validation
    from tools.tree_projection import phantom_projection
    from tools.photo_projection import compute_photo_diagnostics

    prepare_images(args)
    checkpoint, controls = run_validation(root / "experiments", device=args.device,
                                          retrain=not args.use_published_checkpoints, vampyr=args.vampyr)
    evaluate(args, selector, checkpoint, controls)
    phantom_projection(config=CONFIG, checkpoint=checkpoint, controls=controls, output=selector / "evolving")
    compute_photo_diagnostics(study=selector, data_dir=args.data_dir.resolve(), config=CONFIG,
                             checkpoint=checkpoint, output=selector / "bsds500")
    benchmark(args, selector, checkpoint, controls)
    noisy_input = selector / "bsds500" / "noisy_input.csv"
    subprocess.run([sys.executable, str(experiment_scripts()[13]), "--data-dir", str(args.data_dir.resolve()),
                    "--output", str(noisy_input)], check=True)
    write_report(selector, selector / "report")
    write_figures(root / "figures", selector / "report", experiment_root=root / "experiments",
                  checkpoint=checkpoint, device=args.device)


def main(argv=None):
    cli = parser()
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in EXPERIMENTS:
        number, _ = EXPERIMENTS[argv[0]]
        argv = ["experiment", str(number), *argv[1:]]
    args = cli.parse_args(argv)
    if hasattr(args, "controls"):
        ensure_for_paths(ROOT, args.controls)
    if args.command in {"report", "photo-projection"}:
        ensure_for_paths(ROOT, args.source)
    if hasattr(args, "threads"):
        configure_threads(args.threads)
    if args.command == "all":
        full_study(args)
    elif args.command == "train":
        from experiments.validation_suite import train_policies

        train_policies(args.output, device=args.device)
    elif args.command == "validate":
        from experiments.validation_suite import run_validation

        run_validation(args.output, device=args.device, retrain=not args.use_published_checkpoints,
                       vampyr=args.vampyr)
    elif args.command == "prepare":
        prepare_images(args)
    elif args.command == "evaluate":
        evaluate(args, args.output, args.checkpoint.resolve(), args.controls.resolve())
    elif args.command == "phantom-projection":
        from tools.tree_projection import phantom_projection

        phantom_projection(config=args.config, checkpoint=args.checkpoint, controls=args.controls, output=args.output)
    elif args.command == "photo-projection":
        from tools.photo_projection import compute_photo_diagnostics

        compute_photo_diagnostics(study=args.source.resolve(), data_dir=args.data_dir.resolve(),
                                 config=args.config, checkpoint=args.checkpoint, output=args.output)
    elif args.command == "benchmark":
        benchmark(args, args.output, args.checkpoint.resolve(), args.controls.resolve())
    elif args.command == "smoke":
        evaluate(args, args.output, CHECKPOINT, CONTROLS, smoke=True)
        write_report(args.output, args.output / "report")
    elif args.command == "report":
        write_report(args.source.resolve(), args.output)
    elif args.command == "figures":
        experiments = args.experiment_root.resolve() if args.experiment_root else None
        bundled_experiments = experiments == ARCHIVE.parent
        default_source = experiments.parent / "selector_study" if experiments and not bundled_experiments else ARCHIVE
        source = (args.source or default_source).resolve()
        ensure_for_paths(ROOT, source, experiments or ARCHIVE)
        checkpoint = CHECKPOINT
        if experiments:
            record = json.loads((experiments / "validation_run.json").read_text(encoding="utf-8"))
            if record["policy_source"] == "trained" and not bundled_experiments:
                checkpoint = experiments / "checkpoints/selected/best_policy.pt"
        if args.checkpoint:
            if not experiments:
                cli.error("--checkpoint requires --experiment-root for fresh validation figures")
            checkpoint = args.checkpoint.resolve()
        plan = json.loads((source / "run_plan.json").read_text(encoding="utf-8"))
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if digest != plan["checkpoint_sha256"] or (experiments and digest != record["checkpoint_sha256"]):
            cli.error("the selected policy must match the policy recorded in the supplied measurements")
        with tempfile.TemporaryDirectory(prefix="amdi-figures-") as tmp:
            report = Path(tmp)
            write_report(source, report)
            write_figures(args.output, report, experiment_root=experiments, checkpoint=checkpoint,
                          device=args.device)
    elif args.command == "experiment":
        script = experiment_scripts()[args.id]
        default = RUNS / "experiments" / script.stem
        option = {4: "--out", 13: "--output"}.get(args.id, "--outdir")
        if args.id == 13:
            default = default / "noisy_input.csv"
        subprocess.run([sys.executable, str(script), option, str(default), *args.arguments], check=True)


if __name__ == "__main__":
    main()
