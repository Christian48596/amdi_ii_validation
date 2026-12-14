"""Replay photographic trajectories with late native splits and test their first accepted Haar space."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from amdi.haar import AdaptiveHaarTree
from learned_amdi.backend import COARSEN, REFINE, build_backend
from learned_amdi.features import normalized_error
from learned_amdi.selector_study.cases import iter_cases
from learned_amdi.selector_study.protocol import _quality
from learned_amdi.selector_study.selectors import load_actor, run_deployment
from learned_amdi.training import make_reference
from tools.tree_projection import project_on_leaf_map


COLUMNS = (
    "case_id", "noise_seed", "initial_dofs", "first_dofs", "terminal_dofs",
    "late_splits", "late_coarsen_groups", "late_initially_eligible",
    "late_children_of_first_splits", "late_other_cells", "late_split_cells",
    "first_tree_floor", "native_error", "floor_minus_native", "native_propagated_dofs",
    "upfront_status", "upfront_reason", "upfront_error", "upfront_minus_native",
    "upfront_propagated_dofs", "extra_propagated_dofs", "max_replay_metric_difference",
)


def _native_records(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return [row for row in csv.DictReader(stream)
                if row["method"] == "ppo" and row["comparison"] == "native"]


def _refined_cells(depths, max_level):
    # A dyadic square is split exactly when the depth at its corner
    # exceeds the square's level. Shallower leaves assign smaller depths.
    refined = set()
    for level in range(max_level):
        width = depths.shape[0] // 2**level
        refined.update((level, (int(i), int(j)))
                       for i, j in np.argwhere(depths[::width, ::width] > level))
    return refined


def _one_decision_actions(initial, terminal, min_level):
    """Proposals on initial leaves that produce exactly the requested terminal tree."""
    additions = terminal.refined - initial.refined
    removals = initial.refined - terminal.refined
    leaves = set(initial.leaves())
    if not additions <= leaves:
        return None, "A required split lies below an initial leaf."
    prunable = {cell for cell in initial.prunable_cells() if cell[0] >= min_level}
    if not removals <= prunable:
        return None, "The required merges exceed the initial legal sibling groups."
    actions = {child: COARSEN for group in removals for child in initial.children(group)}
    if actions.keys() & additions:
        return None, "The terminal tree requires incompatible initial actions."
    actions.update((cell, REFINE) for cell in additions)
    return actions, ""


def _frontload(noisy, cfg, target, reference, epsilon):
    backend = build_backend(noisy, cfg)
    actions, reason = _one_decision_actions(backend.tree, target, backend.min_level)
    if actions is None:
        return {"upfront_status": "unreachable", "upfront_reason": reason}
    cost = 0
    for step in range(cfg["training"]["n_steps"]):
        cost += backend.n_active
        backend.propagate_for_adaptation()
        if step == 0:
            backend.apply_actions(actions)
        if backend.tree.refined != target.refined:
            raise ValueError("Computed first-decision actions did not reproduce the terminal support.")
    return {"upfront_status": "computed", "upfront_reason": "",
            "upfront_error": normalized_error(backend.current_field(), reference, epsilon),
            "upfront_propagated_dofs": cost}


def _case_diagnostic(case, cfg, actor, steps, terminal, tolerance):
    base = build_backend(case.noisy, cfg)
    initial = base.tree
    n_steps = cfg["training"]["n_steps"]
    if len(steps) != n_steps or case.noise_seed != int(terminal["noise_seed"]):
        raise ValueError(f"Incomplete history or wrong noise seed for {case.case_id}.")
    result = run_deployment(case.noisy, cfg, "ppo", policy=actor, capture=True)
    refs = make_reference(case.noisy, base, n_steps)
    initial_leaves = set(initial.leaves())
    previous = initial.refined
    first_splits = set()
    late_cells = []
    metric_delta = 0.
    for step, (field, ref, depth, stats, recorded) in enumerate(
            zip(result.fields, refs[1:], result.level_maps, result.steps, steps), 1):
        if int(recorded["step"]) != step or any(stats[key] != int(recorded[key]) for key in (
                "active_before", "active_after", "executed_refine", "executed_coarsen_groups")):
            raise ValueError(f"Replayed tree counts differ for {case.case_id} at step {step}.")
        for key, value in _quality(field, ref, case.truth, cfg).items():
            saved = float(recorded[key])
            if not math.isfinite(value) or not math.isfinite(saved) or abs(value - saved) > tolerance:
                raise ValueError(f"Replayed {key} differs for {case.case_id} at step {step}.")
            metric_delta = max(metric_delta, abs(value - saved))
        current = _refined_cells(depth, initial.max_level)
        added = current - previous
        if (len(added) != stats["executed_refine"] or
                len(previous - current) != stats["executed_coarsen_groups"]):
            raise ValueError(f"Leaf-depth map disagrees with the tree changes for {case.case_id}.")
        if step == 1:
            first_splits = added
        else:
            for level, translation in sorted(added):
                cell = level, translation
                kind = ("initial_leaf" if cell in initial_leaves else
                        "child_of_first_split" if initial.parent(cell) in first_splits else "other")
                late_cells.append({"step": step, "level": level, "translation": translation, "origin": kind})
        previous = current

    epsilon = cfg["reward"]["epsilon_num"]
    reference = refs[-1]
    native = normalized_error(result.image, reference, epsilon)
    floor = normalized_error(project_on_leaf_map(reference, result.level_maps[0]), reference, epsilon)
    terminal_tree = AdaptiveHaarTree(initial.dim, initial.max_level, previous)
    if (result.n_active != terminal_tree.basis_size() or result.n_active != int(terminal["n_active"])
            or initial.basis_size() != int(terminal["initial_dofs"])
            or abs(native - float(terminal["reference_error"])) > tolerance
            or result.propagated_dofs != int(terminal["propagated_dofs"])
            or len(late_cells) != int(terminal["late_refinements"])):
        raise ValueError(f"Terminal trace or measurement mismatch for {case.case_id}.")

    upfront = _frontload(case.noisy, cfg, terminal_tree, reference, epsilon)
    if upfront["upfront_status"] == "computed":
        upfront["upfront_minus_native"] = upfront["upfront_error"] - native
        upfront["extra_propagated_dofs"] = upfront["upfront_propagated_dofs"] - result.propagated_dofs
    return {
        "case_id": case.case_id, "noise_seed": case.noise_seed, "initial_dofs": initial.basis_size(),
        "first_dofs": result.steps[0]["active_after"], "terminal_dofs": result.n_active,
        "late_splits": len(late_cells), "late_coarsen_groups": int(terminal["late_coarsen_groups"]),
        "late_initially_eligible": sum(c["origin"] == "initial_leaf" for c in late_cells),
        "late_children_of_first_splits": sum(c["origin"] == "child_of_first_split" for c in late_cells),
        "late_other_cells": sum(c["origin"] == "other" for c in late_cells),
        "late_split_cells": json.dumps(late_cells, separators=(",", ":")),
        "first_tree_floor": floor, "native_error": native, "floor_minus_native": floor-native,
        "native_propagated_dofs": result.propagated_dofs, **upfront,
        "max_replay_metric_difference": metric_delta,
    }


def compute_photo_diagnostics(*, study: Path, data_dir: Path, config: Path, checkpoint: Path,
                              output: Path, tolerance=1e-9):
    """Write per-photo measurements and cohort counts; zero late events yields a header-only CSV."""
    study, output = Path(study), Path(output)
    config, checkpoint = Path(config), Path(checkpoint)
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("The replay tolerance must be finite and positive.")
    plan = json.loads((study / "run_plan.json").read_text(encoding="utf-8"))
    for path, key in ((checkpoint, "checkpoint_sha256"), (config, "config_sha256")):
        if hashlib.sha256(path.read_bytes()).hexdigest() != plan[key]:
            raise ValueError(f"{path.name} does not match {key} in the run plan.")
    cfg = json.loads(config.read_text(encoding="utf-8"))
    suite = study / "bsds500"
    status = json.loads((suite / "status.json").read_text(encoding="utf-8"))
    terminal_rows = _native_records(suite / "terminal.csv")
    terminal = {r["case_id"]:r for r in terminal_rows}
    if (not status["complete"] or len(terminal_rows) != len(terminal)
            or len(terminal) != int(status["completed_cases"])):
        raise ValueError("Incomplete cohort or duplicate native photographic record.")
    histories = {case_id: [] for case_id in terminal}
    for r in _native_records(suite / "steps.csv"):
        histories[r["case_id"]].append(r)
    selected = set()
    for case_id, history in histories.items():
        history.sort(key=lambda r:int(r["step"]))
        if [int(r["step"]) for r in history] != list(range(1, cfg["training"]["n_steps"]+1)):
            raise ValueError(f"Incomplete or duplicated native step in {case_id}.")
        for key, total in (("executed_refine", "late_refinements"), ("executed_coarsen_groups", "late_coarsen_groups")):
            if sum(int(r[key]) for r in history[1:]) != int(terminal[case_id][total]):
                raise ValueError(f"Step and terminal counts for {total} disagree for {case_id}.")
        if int(terminal[case_id]["late_refinements"]) > 0:
            selected.add(case_id)
    rows = []
    if selected:
        actor = load_actor(checkpoint)
        for case in iter_cases("bsds500", cfg, Path(data_dir)):
            if case.case_id in selected:
                print(f"[photo-projection] {len(rows)+1}/{len(selected)} {case.case_id}", flush=True)
                rows.append(_case_diagnostic(case, cfg, actor, histories[case.case_id],
                                             terminal[case.case_id], tolerance))
        if {r["case_id"] for r in rows} != selected or len(rows) != len(selected):
            raise ValueError("The supplied photographic inputs do not cover every selected case.")
    computed = [r for r in rows if r["upfront_status"] == "computed"]
    summary = {
        "suite": "bsds500", "checkpoint_sha256": plan["checkpoint_sha256"],
        "config_sha256": plan["config_sha256"], "eligible_native_images": len(terminal),
        "images_with_late_refinements": len(rows),
        "late_splits": sum(r["late_splits"] for r in rows),
        "late_splits_initially_eligible":sum(r["late_initially_eligible"] for r in rows),
        "late_splits_on_children_of_first_splits":sum(r["late_children_of_first_splits"] for r in rows),
        "late_splits_other":sum(r["late_other_cells"] for r in rows),
        "native_below_first_floor":sum(r["floor_minus_native"] > tolerance for r in rows),
        "upfront_reachable":len(computed),
        "upfront_lower_reference_error":sum(r["upfront_minus_native"] < -tolerance for r in computed),
        "max_replay_metric_difference":max((r["max_replay_metric_difference"] for r in rows), default=None),
        "absolute_comparison_tolerance":tolerance,
    }
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        temp = Path(tmp)
        with (temp / "photo_projection.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f,fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        (temp/"photo_projection.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        for name in ("photo_projection.csv","photo_projection.json"):
            (temp/name).replace(output/name)
    print(f"Photographic projection and front-loaded tree comparison for {len(rows)} images: {output / 'photo_projection.csv'}", flush=True)
    return summary
