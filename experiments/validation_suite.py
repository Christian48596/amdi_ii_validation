"""Train the publication policies and run the numbered AMDI validation experiments."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from importlib import metadata

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/publication.json"


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protocol_identity(device: str) -> dict:
    """Identify the numerical implementation and environment for reuse on restart."""
    h = hashlib.sha256()
    for dirname in ("amdi", "learned_amdi", "experiments"):
        for path in sorted((ROOT / dirname).glob("*.py")):
            h.update(path.relative_to(ROOT).as_posix().encode())
            h.update(path.read_bytes())
    return {
        "source": h.hexdigest(), "config": file_hash(CONFIG), "device": device,
        "platform": platform.platform(), "python": platform.python_version(),
        "packages": {name: metadata.version(name) for name in ("numpy", "scipy", "torch", "scikit-image")},
        "threads": {name: os.environ.get(name) for name in
                    ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
    }


def policy_configurations(base: dict):
    """Yield each checkpoint location and its full numerical configuration."""
    yield "selected", base
    for weight in (0.03, 0.08, 0.15, 0.25, 0.30, 0.60):
        cfg = copy.deepcopy(base)
        cfg["reward"]["lambda_occ"] = weight
        yield "pareto/occ_" + f"{weight:.4g}".replace(".", "p"), cfg
    for name, changes in (("full", {}), ("no_occupancy", {"lambda_occ": 0.0}), ("no_switching", {"lambda_sw": 0.0})):
        cfg = copy.deepcopy(base)
        cfg["reward"].update(changes)
        yield f"ablation/{name}", cfg
    for seed in (20260811, 20260817, 20260823):
        cfg = copy.deepcopy(base)
        cfg["training"]["seed"] = seed
        yield f"robustness/{seed}", cfg


def saved_result(folder: Path, settings: dict) -> bool:
    marker = folder / "completed.json"
    if not marker.is_file():
        return False
    try:
        record = json.loads(marker.read_text())
    except (ValueError, OSError):
        return False
    return record.get("settings") == settings and bool(record.get("outputs")) and all(
        (folder / name).is_file() and file_hash(folder / name) == digest
        for name, digest in record["outputs"].items()
    )


def record_result(folder: Path, settings: dict, files) -> None:
    outputs = {str(path.relative_to(folder)): file_hash(path) for path in files}
    temp = folder / "completed.json.tmp"
    temp.write_text(json.dumps({"settings": settings, "outputs": outputs}, indent=2) + "\n")
    temp.replace(folder / "completed.json")


def train_policies(output: Path, *, device: str = "cpu") -> Path:
    """Train each distinct PPO configuration once; return the selected checkpoint."""
    import torch
    from learned_amdi.training import train

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    protocol = protocol_identity(device)
    unique = {}
    for name, config in policy_configurations(json.loads(CONFIG.read_text())):
        folder = output / name
        folder.mkdir(parents=True, exist_ok=True)
        key = json.dumps(config, sort_keys=True)
        if key in unique:
            for filename in ("best_policy.pt", "training_log.json"):
                shutil.copyfile(unique[key] / filename, folder / filename)
            continue
        settings = {"configuration": config, "environment": protocol}
        if saved_result(folder, settings):
            print(f"Using completed training for {name}", flush=True)
        else:
            print(f"Training {name} ({config['ppo']['updates']} PPO updates)", flush=True)
            train(config, folder, torch.device(device))
            record_result(folder, settings, (folder / "best_policy.pt", folder / "training_log.json"))
        unique[key] = folder
    return output / "selected/best_policy.pt"


def run_validation(output: Path, *, device: str = "cpu", retrain: bool = True,
                   vampyr: str = "auto") -> tuple[Path, Path]:
    """Execute the environment audit, training, and all original evaluation studies."""
    if vampyr not in {"auto", "required", "archived"}:
        raise ValueError(f"Unknown VAMPyR source: {vampyr}")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads(CONFIG.read_text())
    checkpoints = output / "checkpoints" if retrain else ROOT / "checkpoints"
    checkpoint = checkpoints / "selected/best_policy.pt"
    holdout = output / "05_holdout_comparison/holdout_summary.csv"
    pareto = output / "06_accuracy_occupancy_pareto/pareto_summary.csv"
    controls = output / "12_section5_controls/selected_on_validation.json"
    protocol = protocol_identity(device)

    def run(number, *options, inputs=None):
        script, = (ROOT / "experiments").glob(f"{number:02d}_*.py")
        folder = output / script.stem
        if number in (11, 12):
            folder = output / ("11_section5_diagnostics" if number == 11 else "12_section5_controls")
        arguments = [str(value) for value in options]
        settings = {"protocol": protocol, "options": arguments, "inputs": inputs or {}}
        if number > 0 and saved_result(folder, settings):
            print(f"Using completed experiment {script.stem}", flush=True)
            return
        print(f"Running experiment {script.stem}", flush=True)
        subprocess.run([sys.executable, str(script), "--outdir", str(folder), *arguments], cwd=ROOT, check=True)
        record_result(folder, settings, sorted(p for p in folder.iterdir() if p.is_file() and p.name != "completed.json"))

    run_state = {"status": "running", "policy_source": "trained" if retrain else "published"}
    state_file = output / "validation_run.json"
    state_file.write_text(json.dumps(run_state, indent=2) + "\n")
    run(0)
    environment = json.loads((output / "00_environment_report/environment.json").read_text())
    if vampyr == "required" and environment["vampyr"] != "import OK":
        raise RuntimeError("The requested VAMPyR calculation requires its 2D binding. "
                           f"Environment reports {environment['vampyr']}")
    for number in (1, 2, 3):
        run(number, "--config", CONFIG)
    source = vampyr
    if vampyr == "auto":
        source = "required" if environment["vampyr"] == "import OK" else "archived"
    if retrain:
        train_policies(checkpoints, device=device)
    # Validate the whole ensemble before any experiment can skip a missing policy.
    weights = {name: file_hash(checkpoints / name / "best_policy.pt") for name, _ in policy_configurations(config)}
    selected = {"policy": weights["selected"]}
    policy_args = ("--checkpoint", checkpoint, "--device", device)
    group_args = ("--config", CONFIG, "--checkpoint-dir", checkpoints, "--device", device)
    run(5, *policy_args, inputs=selected)
    run(6, *group_args, inputs=weights)
    run(7, *policy_args, inputs=selected)
    run(8, *group_args, inputs=weights)
    run(9, *group_args, inputs=weights)
    run(10, *policy_args, "--vampyr-source", source, inputs=selected)
    run(11, *policy_args, "--config", CONFIG, "--include-transfer", "--holdout-reference", holdout,
        inputs={**selected, "holdout": file_hash(holdout)})
    run(12, *policy_args, "--config", CONFIG, "--include-transfer", "--pareto-reference", pareto,
        inputs={**selected, "pareto": file_hash(pareto)})
    run_state.update(status="complete", checkpoint_sha256=weights["selected"], controls_sha256=file_hash(controls))
    state_file.write_text(json.dumps(run_state, indent=2) + "\n")
    return checkpoint, controls
