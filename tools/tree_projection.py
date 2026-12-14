"""Project the terminal uniform reference onto a recorded adaptive Haar tree."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import json

import numpy as np

from amdi.haar import refinement_level_map
from experiments.validation_suite import file_hash
from learned_amdi.backend import build_backend
from learned_amdi.features import normalized_error
from learned_amdi.reference import uniform_reference_trajectory
from learned_amdi.selector_study.cases import iter_cases
from learned_amdi.selector_study.selectors import load_actor, load_controls, run_deployment


def project_on_leaf_map(reference: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Return the orthogonal pixel-L2 projection by averaging each dyadic leaf."""
    field = np.asarray(reference, dtype=float)
    height, width = field.shape
    if levels.shape != field.shape:
        raise ValueError("The reference and leaf map must have the same dimensions")
    projected = np.empty_like(field)
    for level in np.unique(levels):
        tiles = 2 ** int(level)
        tile_height, tile_width = height // tiles, width // tiles
        blocks = field.reshape(tiles, tile_height, tiles, tile_width)
        means = blocks.mean(axis=(1, 3))
        tiled_means = means.repeat(tile_height, axis=0).repeat(tile_width, axis=1)
        mask = levels == level
        projected[mask] = tiled_means[mask]
    return projected


def phantom_projection(*, config: Path, checkpoint: Path, controls: Path, output: Path) -> None:
    """Compute the first-tree bound and the achieved terminal errors for phantom 8107."""
    cfg = json.loads(config.read_text(encoding="utf-8"))
    case = next(c for c in iter_cases("evolving", cfg) if c.case_id == "edge_texture_8107")
    solver = build_backend(case.noisy, cfg)
    initial_levels = refinement_level_map(solver.tree, case.noisy.shape)
    n_steps = int(cfg["training"]["n_steps"])
    trajectory, _ = uniform_reference_trajectory(
        case.noisy, eparams=solver.eparams, gparams=solver.gparams, h=solver.h, n_steps=n_steps
    )
    reference = trajectory[-1]
    epsilon = cfg["reward"]["epsilon_num"]
    actor = load_actor(checkpoint, device="cpu")
    native = run_deployment(case.noisy, cfg, "ppo", policy=actor, capture=True)
    frozen = run_deployment(case.noisy, cfg, "ppo_first", policy=actor, capture=True)
    threshold = run_deployment(case.noisy, cfg, "threshold", controls=load_controls(controls))

    first_levels = native.level_maps[0]
    result = {
        "case_id": case.case_id,
        "image_seed": case.image_seed,
        "noise_seed": case.noise_seed,
        "steps": n_steps,
        "config_sha256": file_hash(config),
        "checkpoint_sha256": file_hash(checkpoint),
        "controls_sha256": file_hash(controls),
        "native_active_dofs_by_decision": [step["active_after"] for step in native.steps],
        "native_executed_refinements_by_decision": [step["executed_refine"] for step in native.steps],
        "native_executed_coarsenings_by_decision": [step["executed_coarsen_groups"] for step in native.steps],
        "first_tree_terminal_projection_floor": normalized_error(
            project_on_leaf_map(reference, first_levels), reference, epsilon
        ),
        "final_tree_terminal_projection_floor": normalized_error(
            project_on_leaf_map(reference, native.level_maps[-1]), reference, epsilon
        ),
        "native_terminal_reference_error": normalized_error(native.image, reference, epsilon),
        "first_decision_only_terminal_reference_error": normalized_error(frozen.image, reference, epsilon),
        "threshold_terminal_reference_error": normalized_error(threshold.image, reference, epsilon),
        "threshold_terminal_dofs": threshold.n_active,
        "native_minus_first_decision_only_field_l2_by_step": [
            float(np.linalg.norm(a - b)) for a, b in zip(native.fields, frozen.fields)
        ],
    }
    if n_steps >= 2:
        refined = native.level_maps[1] > first_levels
        result["second_decision_refined_pixels"] = int(refined.sum())
        result["second_decision_refined_pixels_on_new_children"] = int(
            np.count_nonzero(refined & (first_levels > initial_levels))
        )
        result["second_decision_refined_pixels_in_edge_region"] = int(
            np.count_nonzero(refined & case.regions["edge"])
        )

    output.mkdir(parents=True, exist_ok=True)
    path = output / "phantom_8107_projection.json"
    with TemporaryDirectory(dir=output) as temporary:
        staged = Path(temporary) / path.name
        staged.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staged.replace(path)
    print(f"Phantom 8107 projection and terminal errors: {path}", flush=True)
