"""Reference-free CPU deployment benchmarks for the selector study (macOS or Linux).

Each method/resolution runs in its own serial, exec'ed worker process. Wall
time covers construction of the per-image backend, all AMDI steps and final
reconstruction. RSS is the process lifetime high-water mark in MiB, including
imports, checkpoint loading, warm-up and measurement. No legacy evaluation
timers are merged into these results. Training is a separate optional run.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.metadata
import io
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from learned_amdi.selector_study import selected_controls

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METHODS = ("deterministic", "threshold", "residual_occ", "ppo_first", "ppo")
SUPPORTED_METHODS = (*DEFAULT_METHODS, "residual", "topk", "retain", "uniform")
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS")


def _write(path, data):
    """Publish a complete CSV/JSON or leave the previous file intact."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8",
                                     newline="", delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(data)
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _json(path, content):
    _write(path, json.dumps(content, indent=2, allow_nan=False) + "\n")


def _csv(path, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    _write(path, stream.getvalue())


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _peak_rss_mib():
    if sys.platform.startswith("linux"):
        # VmHWM belongs to the current executable image. Unlike a parent/self
        # ru_maxrss value, this does not incorporate pre-exec parent usage.
        with open("/proc/self/status", encoding="ascii") as status:
            for line in status:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024.0
        raise RuntimeError("Missing VmHWM in /proc/self/status")
    if sys.platform == "darwin":
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0**2)
    raise RuntimeError("Process RSS benchmarking requires Linux or macOS")


def _environment():
    cpu, ram = platform.processor() or platform.machine(), None
    if sys.platform == "darwin":
        def sysctl(name):
            return subprocess.check_output(["sysctl", "-n", name], text=True).strip()
        cpu = sysctl("machdep.cpu.brand_string")
        ram = int(sysctl("hw.memsize"))
    elif sys.platform.startswith("linux"):
        cpulines = Path("/proc/cpuinfo").read_text().splitlines()
        cpu = next((line.split(":", 1)[1].strip() for line in cpulines
                    if line.startswith("model name")), cpu)
        raw = next(line for line in Path("/proc/meminfo").read_text().splitlines()
                   if line.startswith("MemTotal:"))
        ram = int(raw.split()[1]) * 1024
    else:
        raise RuntimeError("Process RSS benchmarking requires Linux or macOS")
    versions = {}
    for name in ("numpy", "scipy", "torch", "scikit-image"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"platform": platform.platform(), "architecture": platform.machine(),
            "python": platform.python_version(), "cpu_model": cpu,
            "logical_cpus": os.cpu_count(), "host_ram_bytes": ram,
            "process_cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "packages": versions}


def _thread_env(threads):
    env = os.environ.copy()
    env.update({key: str(threads) for key in THREAD_VARS})
    env.update(OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE", PYTHONHASHSEED="0")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH"))))
    return env


def _uniform_runner(cfg):
    # Same numerical operators/parameters as uniform_reference_trajectory.
    # Keep only the live state and reconstruct the terminal field, as in
    # adaptive deployment. Avoid an adaptive-tree construction for this solver.
    from types import SimpleNamespace
    from amdi.energy import EnergyParameters
    from amdi.graph import GraphParameters
    from amdi.haar import AdaptiveHaarTree, full_coefficients, reconstruct
    from amdi.solver import frozen_weight_fista, safeguard_candidate

    amdi = cfg["amdi"]
    energy = EnergyParameters(alpha=amdi["alpha"], beta=amdi["beta"], tau=amdi["tau"], smooth_l1=False)
    graph = GraphParameters(sigma_c=amdi["sigma_c"], refinement_decay=amdi["refinement_decay"],
                            state_dependent=True)
    steps = int(cfg["training"]["n_steps"])

    def deploy(noisy):
        level = noisy.shape[0].bit_length() - 1
        tree = AdaptiveHaarTree.uniform(dim=2, level=level)
        data = full_coefficients(noisy, max_level=level)
        coeffs = {idx: data.get(idx, 0.0) for idx in tree.basis_indices()}
        for _ in range(steps):
            proposal = frozen_weight_fista(tree, coeffs, data, amdi["h"], energy, graph)
            coeffs, _, _ = safeguard_candidate(tree, coeffs, proposal, data, energy, graph)
        return SimpleNamespace(image=reconstruct(coeffs, tree, noisy.shape), n_active=noisy.size,
                               propagated_dofs=noisy.size * steps)
    return deploy


def _worker(job):
    from ..datasets import noisy_case
    method, n = job["method"], job["resolution"]
    cfg = json.loads(Path(job["config"]).read_text())
    actor_load_s = 0.0
    if method == "uniform":
        deploy = _uniform_runner(cfg)
    else:
        from .selectors import load_actor, load_controls, run_deployment
        controls = load_controls(job["controls"])
        for key in ("residual_k", "residual_k_occupancy"):
            if job[key] is not None:
                controls[key] = job[key]
        actor = None
        if method in {"ppo", "ppo_first"}:
            import torch
            torch.set_num_threads(job["threads"])
            torch.set_num_interop_threads(1)
            start = time.perf_counter()
            actor = load_actor(job["checkpoint"], device="cpu")
            actor_load_s = time.perf_counter() - start

        def deploy(noisy):
            return run_deployment(noisy, cfg, method, policy=actor, controls=controls,
                                  capture=False, record_steps=False)
    setup_peak = _peak_rss_mib()

    def observation(seed):
        return noisy_case("random_multiscale", n, seed, float(cfg["data"]["noise_sigma"]),
                          50000 + seed + n)[1]

    # Use the same resolution, algorithm and first measured case for warm-up;
    # initialize a fresh backend on every invocation, including warm-up.
    for _ in range(job["warmup"]):
        deploy(observation(job["seeds"][0]))
    rows = []
    for rep in range(1, job["repetitions"] + 1):
        # Cycle the first input across repeats; every selector sees the same order.
        seeds = job["seeds"]
        offset = (rep - 1) % len(seeds)
        for seed in seeds[offset:] + seeds[:offset]:
            noisy = observation(seed)
            gc.collect()
            start = time.perf_counter_ns()
            result = deploy(noisy)
            elapsed = (time.perf_counter_ns() - start) / 1.0e9
            rows.append({"method": method, "resolution": n, "image_seed": seed,
                         "noise_seed": 50000 + seed + n, "repeat": rep,
                         "observation_sha256": hashlib.sha256(noisy.tobytes()).hexdigest(),
                         "elapsed_s": elapsed, "terminal_dofs": int(result.n_active),
                         "propagated_dofs": int(result.propagated_dofs)})
            del result, noisy
    return {"rows": rows, "peak_rss_mib": _peak_rss_mib(), "setup_peak_rss_mib": setup_peak,
            "actor_load_s": actor_load_s, "torch_loaded": "torch" in sys.modules}


def _summarize(result):
    rows = result["rows"]
    by_case = {}
    for row in rows:
        by_case.setdefault(row["image_seed"], []).append(row["elapsed_s"])
    medians = [statistics.median(v) for v in by_case.values()]
    if len(medians) == 1:
        q25 = q75 = medians[0]
    else:
        q25, _, q75 = statistics.quantiles(medians, n=4, method="inclusive")
    return {"method": rows[0]["method"], "resolution": rows[0]["resolution"],
            "n_images": len(medians), "n_runs": len(rows), "median_s": statistics.median(medians),
            "q25_s": q25, "q75_s": q75, "peak_rss_mib": result["peak_rss_mib"],
            "setup_peak_rss_mib": result["setup_peak_rss_mib"],
            "actor_load_s": result["actor_load_s"], "torch_loaded": result["torch_loaded"]}


def run_benchmarks(output_dir, *, config_path=ROOT / "configs/publication.json",
                   checkpoint_path=ROOT / "checkpoints/selected/best_policy.pt",
                   controls_path=selected_controls(ROOT),
                   sizes=(32, 64, 128), methods=DEFAULT_METHODS, repetitions=5, warmup=1,
                   threads=1, case_seeds=(1000, 1001, 1002, 1003), device="cpu",
                   residual_k=None, residual_k_occupancy=None, force=False):
    """Save per-image/repeat timings and per-worker peak memory and provenance.

    Each completed worker can be resumed after an interruption. Use force=True
    to remeasure all groups. 'uniform' is an optional costlier full-Haar solve.
    The default repeated residual selector 'residual_occ' uses the quota
    calibrated to the validation occupancy. 'residual' uses the quota chosen
    by validation return. Supply residual_k_occupancy and/or residual_k, or
    use the sibling calibration/selected.json written by the study.
    """
    out = Path(output_dir)
    sizes, methods, seeds = tuple(sizes), tuple(methods), tuple(case_seeds)
    if device != "cpu" or threads < 1 or repetitions < 1 or warmup < 0:
        raise ValueError("Use device='cpu', threads and repetitions >= 1, warmup >= 0")
    if not all((sizes, methods, seeds)) or any(len(set(x)) != len(x) for x in (sizes, methods, seeds)):
        raise ValueError("Provide nonempty, distinct resolutions, methods and image seeds")
    if any(n < 4 or n & (n - 1) for n in sizes) or set(methods) - set(SUPPORTED_METHODS):
        raise ValueError(f"Use dyadic resolutions >=4 and methods from {SUPPORTED_METHODS}")
    quotas = {"residual_k": residual_k, "residual_k_occupancy": residual_k_occupancy}
    calibrated = out.parent / "calibration/selected.json"
    if calibrated.is_file():
        selected = json.loads(calibrated.read_text(encoding="utf-8"))
        for key, supplied in quotas.items():
            if supplied is None:
                quotas[key] = selected.get(key)
    for method, key in (("residual", "residual_k"), ("residual_occ", "residual_k_occupancy")):
        quota = quotas[key]
        if method in methods and quota is None:
            raise ValueError(f"Recalibrate {method} on validation images or provide {key} before timing")
        if quota is not None and (type(quota) is not int or quota < 0):
            raise ValueError(f"{key} must be a nonnegative integer")
    config_path, checkpoint_path, controls_path = map(lambda path: Path(path).resolve(),
                                                     (config_path, checkpoint_path, controls_path))
    env = _environment()
    source = hashlib.sha256()
    for pkg in ("amdi", "learned_amdi", "learned_amdi/selector_study"):
        for path in sorted((ROOT / pkg).glob("*.py")):
            source.update(path.name.encode() + b"\0" + path.read_bytes())
    spec = {"environment": env, "source_sha256": source.hexdigest(),
            "config_sha256": _digest(config_path), "controls_sha256": _digest(controls_path),
            "checkpoint_sha256": _digest(checkpoint_path) if {"ppo", "ppo_first"} & set(methods) else None,
            "threads": threads, "seed_family": "random_multiscale",
            "noise_rule": "50000 + image_seed + resolution", "seeds": list(seeds),
            **quotas, "repetitions": repetitions, "warmup": warmup,
            "device": "cpu", "sizes": list(sizes), "methods": list(methods)}
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    group_dir = out / "workers" / key
    group_dir.mkdir(exist_ok=True, parents=True)
    metadata = {**spec, "protocol_sha256": key,
                "elapsed": ("Wall seconds from noisy pixels to reconstructed output; includes backend initialization, "
                            "all AMDI steps and final reconstruction. Excludes data generation, checkpoint loading "
                            "and warm-up. PPO runs only the greedy actor."),
                "aggregation": "Median and inclusive quartiles of per-image medians across repeats.",
                "rss": ("Process lifetime peak resident memory in MiB, including imports, model, warm-up "
                        "and all images; one fresh executable per method and resolution. The torch_loaded column "
                        "records whether the worker imported PyTorch."),
                "rss_api": ("/proc/self/status VmHWM (KiB)" if sys.platform.startswith("linux")
                            else "getrusage(RUSAGE_SELF).ru_maxrss (bytes)"),
                "threads_environment": {k: str(threads) for k in THREAD_VARS},
                "training": "Offline training and evaluation-only historical timers are excluded."}
    _json(out / "timing_environment.json", {**metadata, "status": "running"})
    all_rows, summaries = [], []
    for n in sizes:
        for method in methods:
            path = group_dir / f"{method}_{n}.json"
            if force or not path.exists():
                job = {**spec, "method": method, "resolution": n,
                       "config": str(config_path), "checkpoint": str(checkpoint_path),
                       "controls": str(controls_path)}
                print(f"Measuring {method} at {n} × {n}", flush=True)
                process = subprocess.run([sys.executable, "-m", "learned_amdi.selector_study.timing", "_worker"],
                                         input=json.dumps(job), stdout=subprocess.PIPE, text=True,
                                         check=True, env=_thread_env(threads), close_fds=False)
                result = json.loads(process.stdout)
                _json(path, result)
            else:
                result = json.loads(path.read_text())
            summaries.append(_summarize(result))
            all_rows.extend(result["rows"])
    _csv(out / "timing_runs.csv", all_rows)
    _csv(out / "timing_summary.csv", summaries)
    _json(out / "timing_environment.json", {**metadata, "status": "complete",
                                           "completed_utc": datetime.now(timezone.utc).isoformat()})
    return summaries


def _training(config, output, threads):
    # Run the full publication optimizer only on explicit request; its output
    # directory must be new so the shipped checkpoint cannot be overwritten.
    from ..training import train
    import torch
    cfg = json.loads(config.read_text())
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    start = time.perf_counter()
    result = train(cfg, output, torch.device("cpu"))
    elapsed = time.perf_counter() - start
    _json(output / "training_timing.json", {"elapsed_s": elapsed, "peak_rss_mib": _peak_rss_mib(),
            "scope": "Offline training, training-reference generation, validation and checkpoint saving",
            "threads": threads, "config_sha256": _digest(config), "environment": _environment(),
            "n_updates": result["n_updates"], "training_seed": cfg["training"]["seed"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("_worker", help=argparse.SUPPRESS)
    training = sub.add_parser("training", help="Time a full, separate CPU retraining run")
    training.add_argument("--config", type=Path, default=ROOT / "configs/publication.json")
    training.add_argument("--output", type=Path, required=True, help="New output directory")
    training.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.command == "_worker":
        print(json.dumps(_worker(json.load(sys.stdin)), allow_nan=False))
    elif args.threads < 1:
        parser.error("--threads must be positive")
    else:
        # Set BLAS thread limits before importing NumPy/PyTorch.
        os.environ.update(_thread_env(args.threads))
        _training(args.config, args.output, args.threads)
