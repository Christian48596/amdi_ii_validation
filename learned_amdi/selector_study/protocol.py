"""Paired selector evaluation using frozen controls and the original AMDI propagator.

Each uniform reference is computed once per observation. It is available only
to the evaluator. The selectors see the noisy observation, their own propagated
field and their own tree. Budget replay supplies counts, never spatial actions.
"""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import scipy
import skimage
import torch

from amdi.metrics import rmse, ssim
from ..config import load_json
from ..features import normalized_error
from . import selected_controls
from .selectors import budget_schedule, load_actor, load_controls, run_deployment
from .cases import iter_cases, reference_region_detail
from ..training import build_backend, make_reference

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/publication.json"
CHECKPOINT = ROOT / "checkpoints/selected/best_policy.pt"
CONTROLS = selected_controls(ROOT)
COHORTS = {"holdout": 9, "evolving": 12, "bsds500": 200, "mona_lisa": 1}
NATIVE = ("retain", "deterministic", "topk", "threshold", "ppo_first", "ppo", "residual", "residual_occ")
RANKED = ("rank_haar", "rank_residual", "rank_ppo")
# Candidate totals for repeated residual marking are selected on validation only.
RESIDUAL_GRID = (0, 4, 8, 16, 24, 32, 36, 48, 64, 96, 128)


def _hash_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _fingerprint(obj):
    payload = json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def _code_fingerprint():
    # Presentation, timing and optional VAMPyR code cannot alter a selector
    # trajectory. A change there must not invalidate an expensive cohort.
    modules = {
        "amdi": ("energy", "graph", "haar", "metrics", "solver", "synthetic"),
        "learned_amdi": ("backend", "config", "datasets", "features", "networks",
                         "reference", "training"),
        "learned_amdi/selector_study": ("selectors", "protocol", "cases"),
    }
    return _fingerprint({f"{module}/{name}.py": _hash_file(ROOT / module / f"{name}.py")
                         for module, names in modules.items() for name in names})


def _environment():
    return {"python": sys.version.split()[0], "numpy_version": np.__version__,
            "torch_version": str(torch.__version__), "scipy_version": scipy.__version__,
            "skimage_version": skimage.__version__,
            "torch_intraop_threads": torch.get_num_threads(),
            "thread_settings": {k: os.environ.get(k) for k in (
                "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}}


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf8", delete=False) as f:
        name = f.name
        try:
            json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
        except BaseException:
            Path(name).unlink(missing_ok=True)
            raise
    os.replace(name, path)


def _read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def _write_csv(path, rows):
    if not rows:
        raise ValueError(f"Empty table {path}")
    # Keep identifiers first and preserve the field order across runs.
    fields = list(dict.fromkeys(key for row in rows for key in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, newline="", encoding="utf8", delete=False) as f:
        name = f.name
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(name, path)


def _signature(case):
    arrays = (case.truth, case.noisy, *(case.regions[k] for k in sorted(case.regions)))
    return _fingerprint({
        "suite": case.suite, "case_id": case.case_id, "image_seed": case.image_seed,
        "noise_seed": case.noise_seed, "regions": sorted(case.regions),
        "arrays": [hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest() for a in arrays],
    })


def _quality(field, reference, truth, cfg):
    # The published reference discrepancy uses raw fields. Only the two
    # clean-image metrics use a reconstructed image clipped to [0, 1].
    clipped = np.clip(field, 0., 1.)
    return {
        "reference_error": normalized_error(field, reference, cfg["reward"]["epsilon_num"]),
        "rmse": rmse(clipped, truth), "ssim": ssim(clipped, truth),
    }


def _reward(error, occupancy, switching, cfg):
    r = cfg["reward"]
    return -(r["lambda_err"] * error + r["lambda_occ"] * occupancy + r["lambda_sw"] * switching)


def calibrate_controls(*, output, data_dir, config_path=CONFIG, controls_path=CONTROLS, smoke=False):
    """Freeze separate return-optimal and occupancy-matched residual quotas on validation."""
    out = Path(output) / "calibration"
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_json(config_path)
    n_steps = int(cfg["training"]["n_steps"])
    cases = list(iter_cases("validation", cfg, Path(data_dir)))
    if len(cases) != len(cfg["data"]["validation_image_seeds"]):
        raise ValueError("Incomplete validation cohort")
    if smoke:
        cases = cases[:1]
    grid = (0, 36) if smoke else RESIDUAL_GRID
    identify = {
        "validation_inputs": [_signature(c) for c in cases], "grid": list(grid),
        "config_sha256": _hash_file(config_path), "archived_controls_sha256": _hash_file(controls_path),
        "source_sha256": _code_fingerprint(), "smoke": bool(smoke), "environment": _environment(),
    }
    signature = _fingerprint(identify)
    selected_path = out / "selected.json"
    if selected_path.exists():
        selected = _read_json(selected_path)
        if selected["fingerprint"] != signature:
            raise ValueError(f"Calibration inputs changed. Choose a separate output directory from {out.parent}.")
        if not (out / "validation_grid.csv").is_file():
            raise ValueError(f"Incomplete calibration archive at {out}")
        return selected

    controls = load_controls(controls_path)
    target_occupancy = float(_read_json(Path(controls_path))["target_learned_validation_C_rel"])
    if not 0 < target_occupancy <= 1:
        raise ValueError("Invalid published PPO validation occupancy")
    rows = []
    for index, case in enumerate(cases, start=1):
        print(f"[calibration] {index}/{len(cases)} {case.case_id}, {len(grid)} residual quotas", flush=True)
        backend = build_backend(case.noisy, cfg)
        refs = make_reference(case.noisy, backend, n_steps)
        for quota in grid:
            res = run_deployment(case.noisy, cfg, "residual", controls={**controls, "residual_k": quota}, capture=True)
            errors = [normalized_error(f, ref, cfg["reward"]["epsilon_num"]) for f, ref in zip(res.fields, refs[1:])]
            rewards = [_reward(e, st["occupancy"], st["switching"], cfg) for e, st in zip(errors, res.steps)]
            if len(rewards) != n_steps:
                raise RuntimeError("Incomplete validation trajectory")
            rows.append({"case_id": case.case_id, "image_seed": case.image_seed, "noise_seed": case.noise_seed,
                         "residual_k": quota, "trajectory_return": sum(rewards),
                         "terminal_occupancy": res.steps[-1]["occupancy"], "reference_error": errors[-1]})
    means = {q: float(np.mean([r["trajectory_return"] for r in rows if r["residual_k"] == q])) for q in grid}
    best = max(grid, key=lambda q: (means[q], -q))
    occupancies = {q: float(np.mean([r["terminal_occupancy"] for r in rows if r["residual_k"] == q])) for q in grid}
    matched = min(grid, key=lambda q: (abs(occupancies[q] - target_occupancy), q))
    selected = {
        **controls, "residual_k": best, "residual_k_occupancy": matched,
        "fingerprint": signature, "protocol": identify,
        "criterion": "Maximum mean six-step validation return, ties resolved by lower total quota.",
        "validation_mean_return": means[best],
        "residual_return_selected_mean_occupancy": occupancies[best],
        "occupancy_criterion": "Minimum absolute difference from published PPO mean validation terminal occupancy, ties resolved by lower total quota.",
        "target_learned_validation_C_rel": target_occupancy,
        "residual_occupancy_selected_mean_occupancy": occupancies[matched],
        "residual_occupancy_selected_mean_return": means[matched],
    }
    print(f"[calibration] validation-return K={best}, validation-occupancy K={matched} "
          f"(achieved {occupancies[matched]:.6f}, target {target_occupancy:.6f})", flush=True)
    _write_csv(out / "validation_grid.csv", rows)
    _write_json(selected_path, selected)
    return selected


def _reference_evolution(case, refs, meta):
    """Movement of fine detail: ROI energies and replacement of strongest blocks."""
    if not case.regions:
        return []
    # Pixelwise ROIs select entire 2x2 Haar blocks for this diagnostic.
    region = np.logical_or.reduce(list(case.regions.values()))
    valid = region.reshape(case.n // 2, 2, case.n // 2, 2).all(axis=(1, 3))
    n_keep = max(1, math.ceil(.1 * int(valid.sum())))
    rows = []
    first = None
    previous = None
    for step, field in enumerate(refs):
        details = reference_region_detail(field, case.regions)
        if step == 0:
            first = details
        blocks = field.reshape(case.n // 2, 2, case.n // 2, 2)
        centered = blocks - blocks.mean(axis=(1, 3), keepdims=True)
        energy = np.mean(centered ** 2, axis=(1, 3))[valid]
        top = set(np.argsort(-energy, kind="stable")[:n_keep].tolist())
        if step == 0:
            initial_top = top
        for key, value in details.items():
            rows.append({**meta, "step": step, "region": key, "detail_energy": float(value),
                         "relative_to_initial": float(value / first[key]) if first[key] > 0 else None,
                         "top_block_turnover_from_initial": len(top - initial_top) / n_keep,
                         "top_block_turnover_from_previous": len(top - previous) / n_keep if previous is not None else None,
                         "top_block_count": n_keep})
        previous = top
    return rows


def _trajectory_rows(case, refs, cfg, ids, result):
    steps = []
    n_steps = len(refs) - 1
    if not len(result.fields) == len(result.steps) == n_steps:
        raise RuntimeError("Incomplete captured trajectory")
    for i, (st, field, ref) in enumerate(zip(result.steps, result.fields, refs[1:])):
        metrics = _quality(field, ref, case.truth, cfg)
        row = {**ids, "step": i + 1, **metrics,
               **{k: st[k] for k in ("active_before", "active_after", "occupancy", "executed_refine",
                                      "executed_coarsen_groups", "budget_target", "switching")},
               "reward": _reward(metrics["reference_error"], st["occupancy"], st["switching"], cfg)}
        for key, mask in case.regions.items():
            row[f"mean_level_{key}"] = float(np.mean(result.level_maps[i][mask]))
            row[f"reference_rmse_{key}"] = rmse(field[mask], ref[mask])
        steps.append(row)
    final = steps[-1]
    summary = {**ids, **{k: final[k] for k in ("reference_error", "rmse", "ssim", "occupancy")},
               "n_active": int(result.n_active), "initial_dofs": int(steps[0]["active_before"]),
               "propagated_dofs": int(result.propagated_dofs), "mean_switching": float(np.mean([s["switching"] for s in steps])),
               "trajectory_return": sum(s["reward"] for s in steps),
               "late_refinements": sum(s["executed_refine"] for s in steps[1:]),
               "late_coarsen_groups": sum(s["executed_coarsen_groups"] for s in steps[1:])}
    return summary, steps


def _set_match(rows, reason):
    for row in rows:
        row.update(budget_matched=not bool(reason), exclusion_reason=reason)


def _case_evaluation(case, cfg, controls, policy, budgets, want_panel):
    n_steps = int(cfg["training"]["n_steps"])
    base = build_backend(case.noisy, cfg)
    initial = int(base.n_active)
    refs = make_reference(case.noisy, base, n_steps)
    meta = {"suite": case.suite, "case_id": case.case_id, "image_seed": case.image_seed,
            "noise_seed": case.noise_seed, "n": case.n}
    natural = {**meta, "comparison": "native", "budget_fraction": None, "terminal_target": None,
               "budget_matched": None, "exclusion_reason": ""}
    terminal, steps = [], []
    reference_rows = _reference_evolution(case, refs, meta)
    panel = {"truth": case.truth, "noisy": case.noisy, "uniform": refs[-1]} if want_panel else {}
    for method in NATIVE:
        result = run_deployment(case.noisy, cfg, method, policy=policy, controls=controls, capture=True)
        summary, path = _trajectory_rows(case, refs, cfg, {**natural, "method": method}, result)
        terminal.append(summary)
        steps.extend(path)
        if method == "ppo":
            ppo_summary, ppo_steps = summary, path
        if want_panel and method in ("threshold", "ppo"):
            panel[method] = result.image
            panel[f"{method}_levels"] = result.level_maps[-1]
            if case.regions:
                panel[f"{method}_levels_steps"] = np.stack(result.level_maps)
        del result
    if want_panel and case.regions:
        panel["uniform_steps"] = np.stack(refs)
        panel.update({f"roi_{k}": m for k, m in case.regions.items()})
    # Uniform solves are a numerical reference and carry a dense DOF count.
    for i, ref in enumerate(refs[1:], start=1):
        q = _quality(ref, ref, case.truth, cfg)
        steps.append({**natural, "method": "uniform", "step": i, **q, "active_before": case.n ** 2,
                      "active_after": case.n ** 2, "occupancy": 1., "switching": 0.,
                      "budget_target": None, "executed_refine": 0, "executed_coarsen_groups": 0,
                      "reward": _reward(0., 1., 0., cfg)})
    terminal.append({**natural, "method": "uniform", **q, "occupancy": 1., "n_active": case.n ** 2,
                     "initial_dofs": case.n ** 2, "propagated_dofs": n_steps * case.n ** 2,
                     "trajectory_return": n_steps * _reward(0., 1., 0., cfg), "mean_switching": 0.,
                     "late_refinements": 0, "late_coarsen_groups": 0})

    # Match only the final size. The first-step ranker receives one scalar
    # from native PPO and chooses its own spatial locations. Work can differ.
    terminal_target = ppo_summary["n_active"]
    ids = {**meta, "comparison": "terminal_match", "budget_fraction": None,
           "terminal_target": terminal_target}
    group_terminal = [{**ppo_summary, **ids}]
    group_steps = [{**st, **ids} for st in ppo_steps]
    comparator = {**ids, "method": "ppo_first_terminal"}
    # Fixed-tree propagation cannot change which leaves may be split at
    # the first decision. A legal 2-D Haar split adds exactly three DOFs.
    first_capacity = initial + 3 * sum(level < base.max_level for level, _ in base.active_leaf_cells())
    reason = ""
    if terminal_target < initial:
        reason = "native terminal tree is smaller than the initial tree"
    elif terminal_target > first_capacity:
        reason = "native terminal size exceeds the single-decision refinement capacity"
    if reason:
        group_terminal.append({**comparator, "initial_dofs": initial})
    else:
        result = run_deployment(case.noisy, cfg, "rank_ppo", policy=policy, controls=controls,
                                budget=[terminal_target] * n_steps, capture=True)
        summary, path = _trajectory_rows(case, refs, cfg, comparator, result)
        if any(st["active_after"] != terminal_target for st in path):
            reason = "single-decision comparator missed the common terminal target"
        elif summary["late_refinements"] or summary["late_coarsen_groups"]:
            reason = "single-decision comparator changed its allocation after decision one"
        group_terminal.append(summary)
        group_steps.extend(path)
    _set_match(group_terminal, reason)
    _set_match(group_steps, reason)
    terminal.extend(group_terminal)
    steps.extend(group_steps)

    ppo_targets = [s["active_after"] for s in ppo_steps]
    specs = [("replay", None, ppo_targets, ("rank_haar", "rank_residual"))]
    for fraction in budgets:
        target_fraction = min(1., initial * (1. + fraction) / case.n ** 2)
        targets = list(budget_schedule(initial, case.n ** 2, n_steps, target_fraction))
        specs.append(("matched", fraction, targets, RANKED))
    for comparison, fraction, targets, methods in specs:
        ids = {**meta, "comparison": comparison, "budget_fraction": fraction, "terminal_target": targets[-1]}
        group_terminal, group_steps = [], []
        reason = ""
        if comparison == "replay":
            group_terminal.append({**ppo_summary, **ids})
            group_steps.extend({**s, **ids, "budget_target": t} for s, t in zip(ppo_steps, targets))
            if any(s["executed_coarsen_groups"] for s in ppo_steps):
                reason = "native PPO coarsened: refinement-only replay cannot reproduce its allowed actions"
        cannot_replay = bool(reason)
        for method in methods:
            if cannot_replay:
                group_terminal.append({**ids, "method": method, "initial_dofs": initial})
                continue
            result = run_deployment(case.noisy, cfg, method, policy=policy, controls=controls,
                                    budget=targets, capture=True)
            summary, path = _trajectory_rows(case, refs, cfg, {**ids, "method": method}, result)
            # Propagate THEN adapt: the final selection contributes zero solves.
            # Verify the entire previous and resulting size path, not just its sum.
            expected_before = [initial, *targets[:-1]]
            if ([s["active_before"] for s in path] != expected_before or
                    [s["active_after"] for s in path] != targets or
                    summary["propagated_dofs"] != sum(expected_before)):
                reason = "one or more ranked selectors could not execute the entire common budget"
            group_terminal.append(summary)
            group_steps.extend(path)
        _set_match(group_terminal, reason)
        _set_match(group_steps, reason)
        steps.extend(group_steps)
        terminal.extend(group_terminal)
    return terminal, steps, reference_rows, panel


def _store_case(case, parent, plan_hash, evaluator, want_panel):
    if Path(case.case_id).name != case.case_id or case.case_id in ("", ".", ".."):
        raise ValueError(f"Invalid case identifier: {case.case_id}")
    target = parent / case.case_id
    signature = _fingerprint({"protocol": plan_hash, "input": _signature(case), "panel": want_panel})
    if target.exists():
        saved = _read_json(target / "completed.json")
        if saved.get("fingerprint") != signature:
            raise ValueError(f"Archived input or procedure differs for {target}. Use a new output directory.")
        expected = {"terminal.csv", "steps.csv"}
        if case.regions:
            expected.add("reference_evolution.csv")
        if want_panel:
            expected.add("panel.npz")
        hashes = saved["files_sha256"]
        if expected != set(hashes) or any(not (target / name).is_file() or _hash_file(target / name) != hashes[name]
                                          for name in expected):
            raise ValueError(f"Corrupt case archive: {target}. Move this case directory aside, then rerun to rebuild it.")
        return target
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as temp:
        # Rename a complete, self-contained directory in one same-filesystem operation.
        work = Path(temp) / "completed"
        work.mkdir()
        terminal, steps, evolution, panel = evaluator()
        _write_csv(work / "terminal.csv", terminal)
        _write_csv(work / "steps.csv", steps)
        if evolution:
            _write_csv(work / "reference_evolution.csv", evolution)
        if panel:
            np.savez_compressed(work / "panel.npz", **panel)
        _write_json(work / "completed.json", {
            "fingerprint": signature, "case_id": case.case_id,
            "files_sha256": {p.name: _hash_file(p) for p in sorted(work.iterdir())},
        })
        try:
            work.rename(target)
        except OSError:
            if not target.is_dir() or _read_json(target / "completed.json").get("fingerprint") != signature:
                raise
    return target


def _assemble(suite_dir, paths):
    """Stream per-case files without loading an entire photographic cohort into RAM."""
    for name in ("terminal.csv", "steps.csv", "reference_evolution.csv"):
        inputs = [p / name for p in paths if (p / name).exists()]
        if not inputs:
            continue
        fields = []
        for p in inputs:
            with p.open(newline="", encoding="utf8") as f:
                for key in next(csv.reader(f)):
                    if key not in fields:
                        fields.append(key)
        with tempfile.NamedTemporaryFile("w", newline="", dir=suite_dir, delete=False, encoding="utf8") as out:
            writer = csv.DictWriter(out, fields)
            writer.writeheader()
            for p in inputs:
                with p.open(newline="", encoding="utf8") as f:
                    writer.writerows(csv.DictReader(f))
        os.replace(out.name, suite_dir / name)
    for p in paths:
        if (p / "panel.npz").exists():
            dest = suite_dir / "panels" / f"{p.name}.npz"
            dest.parent.mkdir(exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as panel_out:
                with (p / "panel.npz").open("rb") as original:
                    shutil.copyfileobj(original, panel_out)
            os.replace(panel_out.name, dest)


def run_study(*, output, data_dir, config_path=CONFIG, checkpoint=CHECKPOINT, controls_path=CONTROLS,
              device="cpu", suites=("holdout", "evolving", "bsds500", "mona_lisa"),
              budgets=(.25, .5, 1.), smoke=False, case_limit=None):
    """Calculate requested cohorts, resuming completed observations with matching inputs."""
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    if case_limit is not None and (not isinstance(case_limit, int) or case_limit < 1):
        raise ValueError("case_limit must be a positive integer")
    budgets = tuple(float(b) for b in budgets)
    if not budgets or len(set(budgets)) != len(budgets) or any(not math.isfinite(b) or b <= 0 for b in budgets):
        raise ValueError("budgets must be distinct positive finite fractions of initial tree size")
    suites = tuple(suites)
    if not suites or len(set(suites)) != len(suites) or set(suites) - COHORTS.keys():
        raise ValueError(f"Choose one or more distinct suites from {tuple(COHORTS)}")
    cfg = load_json(config_path)
    controls = calibrate_controls(output=out, data_dir=data_dir, config_path=config_path,
                                  controls_path=controls_path, smoke=smoke)
    plan = {
        "mode": "smoke" if smoke else "full", "checkpoint_sha256": _hash_file(checkpoint),
        "calibration_fingerprint": controls["fingerprint"], "config_sha256": _hash_file(config_path),
        "code_sha256": _code_fingerprint(), "device": str(device), "budgets": list(budgets),
        "budget_definition": "Additional active DOFs divided by the initial active count; legal per-step counts after rounding.",
        "reference_protocol": "Uniform AMDI field at the identical propagation index; raw-field relative L2.",
        "clean_protocol": "RMSE and unit-range SSIM with the adaptive field clipped to [0,1].",
        "applied_updates": int(cfg["training"]["n_steps"]), **_environment(),
    }
    plan_hash = _fingerprint(plan)
    plan_path = out / "run_plan.json"
    if plan_path.exists() and _read_json(plan_path) != plan:
        raise ValueError(f"Study inputs differ from {plan_path}. Choose a separate output directory.")
    _write_json(plan_path, plan)
    policy = load_actor(checkpoint, device)
    for suite in suites:
        suite_dir = out / suite
        full_count = COHORTS[suite]
        requested = min(case_limit or full_count, full_count)
        if smoke:
            requested = 1
        # A partial follow-up must not discard already assembled cases.
        status_path = suite_dir / "status.json"
        if status_path.exists():
            requested = max(requested, _read_json(status_path)["completed_cases"])
        status = {"suite": suite, "expected_full_cases": full_count, "requested_cases": requested,
                  "completed_cases": 0, "complete": False, "full_cohort": False, "mode": plan["mode"]}
        _write_json(status_path, status)
        paths = []
        for index, case in enumerate(itertools.islice(iter_cases(suite, cfg, Path(data_dir)), requested)):
            if case.suite != suite:
                raise ValueError(f"Wrong dataset label for {case.case_id}: {case.suite}")
            want_panel = index == 0 and suite in ("evolving", "mona_lisa")
            path = _store_case(case, suite_dir / "cases", plan_hash,
                               lambda: _case_evaluation(case, cfg, controls, policy, budgets, want_panel), want_panel)
            if path in paths:
                raise ValueError(f"Duplicate observation {case.case_id}")
            paths.append(path)
            status["completed_cases"] = len(paths)
            _write_json(status_path, status)
            print(f"[{suite}] {len(paths)}/{requested}  {case.case_id}", flush=True)
        if len(paths) != requested:
            raise ValueError(f"{suite}: expected {requested} cases, received {len(paths)}")
        _assemble(suite_dir, paths)
        status.update(complete=True, full_cohort=not smoke and len(paths) == full_count)
        _write_json(status_path, status)
