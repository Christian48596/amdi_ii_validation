"""Reference-free deployment of the published selector and its comparison rules.

All selectors use the same propagated field, coefficient transfer and admissible
Haar tree update. The three rank_* methods are controlled spatial-ranking
experiments: only their ranking changes, while a prescribed schedule sets the
requested number of active coefficients at every decision.
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from amdi.haar import refinement_level_map
from ..backend import REFINE, RETAIN, build_backend
from ..config import FeatureScales
from ..features import build_feature_matrix

if TYPE_CHECKING:
    import torch
    from ..networks import SharedLocalActor


NATIVE_METHODS = ("retain", "deterministic", "topk", "threshold", "residual", "residual_occ",
                  "ppo_first", "ppo")
RANK_METHODS = ("rank_haar", "rank_residual", "rank_ppo")


@dataclass(frozen=True)
class ActorPolicy:
    actor: SharedLocalActor
    scales: FeatureScales
    device: torch.device


@dataclass
class DeploymentResult:
    image: np.ndarray
    n_active: int
    propagated_dofs: int
    steps: list[dict]
    fields: list[np.ndarray]
    level_maps: list[np.ndarray]

    @property
    def levels(self) -> np.ndarray | None:
        return self.level_maps[-1] if self.level_maps else None


def load_actor(checkpoint: str | Path, device: str | torch.device = "cpu") -> ActorPolicy:
    """Load the actor and its training feature scales without constructing a critic."""
    import torch
    from ..networks import SharedLocalActor

    device = torch.device(device)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    network = state["config"]["network"]
    actor = SharedLocalActor(network["actor_hidden"], network["activation"])
    actor.load_state_dict(state["actor"])
    actor.requires_grad_(False).eval().to(device)
    return ActorPolicy(actor, FeatureScales(**state["scales"]), device)


def load_controls(json_path: str | Path) -> dict:
    """Read the published one-time controls selected by validation occupancy."""
    params = json.loads(Path(json_path).read_text(encoding="utf-8"))
    return {
        "topk": int(params["topk_matched_validation_occupancy"]["parameter"]),
        "threshold": float(params["threshold_matched_validation_occupancy"]["parameter"]),
    }


def budget_schedule(initial_dofs: int, n_full: int, n_steps: int, fraction: float) -> tuple[int, ...]:
    """Ramp to a requested fraction of the full image by the last useful decision.

    A two-dimensional Haar split adds three DOFs. Retain the initial tree if
    it already occupies the requested fraction. Refining after the last solve
    cannot reduce field error under the published zero-detail transfer.
    """
    if n_steps < 1 or not 1 <= initial_dofs <= n_full or not 0 <= fraction <= 1:
        raise ValueError("expected positive sizes and an occupancy fraction in [0, 1]")
    if n_steps == 1:
        return (initial_dofs,)
    splits = max(0, (int(n_full * fraction) - initial_dofs) // 3)
    useful_steps = n_steps - 1
    return tuple(initial_dofs + 3 * (splits * min(i, useful_steps) // useful_steps)
                 for i in range(1, n_steps + 1))


def _actor_logits(backend, records, policy, step, n_steps):
    import torch

    features = build_feature_matrix(
        backend.current_field(), records, backend.active_leaf_cells(),
        backend.max_level, step, n_steps, policy.scales,
    )
    masks = np.stack([record.mask for record in records])
    with torch.inference_mode():
        inputs = torch.as_tensor(features, device=policy.device)
        raw = policy.actor(inputs)
        valid = torch.as_tensor(masks, device=policy.device)
        return raw.masked_fill(~valid, -torch.inf).cpu().numpy()


def _refinement_actions(backend, method, step, n_steps, policy, controls, target, quota):
    """Compute proposals on leaves of the pre-decision tree, using deterministic tie breaks."""
    if method == "retain" or (step != 1 and method in ("topk", "threshold", "ppo_first")):
        return {}
    count = None
    if method in RANK_METHODS:
        count = (target - backend.n_active) // 3
    elif method in ("residual", "residual_occ"):
        # Newly opened coefficients start at zero. Allocate the total K over
        # decisions followed by another solve, re-scoring the current field
        # whenever the schedule admits refinement. The final tree is retained.
        useful_steps = n_steps - 1
        if step > useful_steps:
            return {}
        count = quota * step // useful_steps - quota * (step - 1) // useful_steps
    elif method == "topk":
        count = quota
    if count == 0:
        return {}

    records = backend.candidate_records()
    if method in ("ppo", "ppo_first", "rank_ppo"):
        logits = _actor_logits(backend, records, policy, step, n_steps)
        if method != "rank_ppo":
            return {rec.cell: int(action) for rec, action in zip(records, logits.argmax(axis=1))}
        # Rank by log odds of refine versus retain. Both actions are legal on
        # every refinable leaf. This experiment leaves deployed PPO unchanged.
        scores = logits[:, REFINE] - logits[:, RETAIN]
    elif method in ("residual", "residual_occ", "rank_residual"):
        # A propagated Haar field is constant inside a leaf, so its unopened
        # wavelet coefficient is always zero. The L2 residual also includes the
        # evolving difference of cell means. Common pixel-area scaling cancels
        # in a rank comparison on the same image.
        residual = backend.noisy - backend.current_field()
        scores = []
        for rec in records:
            r0, r1, c0, c1 = rec.support
            scores.append(np.linalg.norm(residual[r0:r1, c0:c1]))
    else:
        scores = [np.linalg.norm(rec.coeff_block) for rec in records]

    eligible = [(float(score), rec.cell) for score, rec in zip(scores, records) if rec.mask[REFINE]]
    if method == "threshold":
        return {cell: REFINE for score, cell in eligible if score > controls["threshold"]}
    eligible.sort(key=lambda item: (-item[0], item[1]))
    return {cell: REFINE for _, cell in eligible[:count]}


def run_deployment(
    noisy: np.ndarray, cfg: dict, method: str, *,
    policy: ActorPolicy | None = None, controls: Mapping | None = None,
    budget: Sequence[int] | None = None, capture: bool = False, record_steps: bool = True,
) -> DeploymentResult:
    """Run a fresh deployment including initialization and terminal reconstruction.

    No clean image or uniform reference enters this interface. Only the actor
    runs during a learned step. With capture=True, fields and level maps store
    post-decision states, beginning at decision 1. The time/memory benchmark
    sets capture=False and record_steps=False to omit audit-only work.
    """
    if method not in NATIVE_METHODS + RANK_METHODS:
        raise ValueError(f"unknown method {method!r}")
    if method in ("ppo", "ppo_first", "rank_ppo") and policy is None:
        raise ValueError(f"{method} requires a loaded actor policy")
    controls = {} if controls is None else controls
    if method == "threshold" and not np.isfinite(controls.get("threshold", np.nan)):
        raise ValueError("threshold requires a finite observed-detail cutoff")
    quota = None
    if method in ("residual", "residual_occ", "topk"):
        key = {"topk": "topk", "residual": "residual_k", "residual_occ": "residual_k_occupancy"}[method]
        if method == "residual" and key not in controls:
            key = "topk"
        if not isinstance(controls.get(key), (int, np.integer)) or controls[key] < 0:
            raise ValueError(f"{method} requires a nonnegative integer {key} quota")
        quota = int(controls[key])
    n_steps = int(cfg["training"]["n_steps"])
    if n_steps < 1:
        raise ValueError("n_steps must be positive")
    backend = build_backend(noisy, cfg)
    initial = backend.n_active
    if method in RANK_METHODS:
        if budget is None or len(budget) != n_steps:
            raise ValueError("supply a post-decision active-DOF count for every step")
        previous = initial
        for target in budget:
            if (not isinstance(target, (int, np.integer)) or target < previous
                    or target > backend.n_full or (target - initial) % 3 != 0):
                raise ValueError("rank budgets must be nondecreasing Haar counts within the full grid")
            previous = target
    elif budget is not None:
        raise ValueError("an explicit budget is valid only for a rank method")

    steps, fields, level_maps = [], [], []
    propagated_dofs = 0
    for step in range(1, n_steps + 1):
        before = backend.n_active
        propagated_dofs += before
        target = int(budget[step - 1]) if budget is not None else None
        if record_steps:
            old_refined = set(backend.tree.refined)
        propagation = backend.propagate_for_adaptation()
        if method == "deterministic":
            backend.deterministic_adapt(propagation)
        else:
            actions = _refinement_actions(backend, method, step, n_steps, policy, controls, target, quota)
            # The same coefficient transfer and sibling/ancestry resolution as
            # learned_adapt. Its extra post-update energy is an audit quantity.
            if any(action != RETAIN for action in actions.values()):
                backend.apply_actions(actions)
        if record_steps:
            refined = len(backend.tree.refined - old_refined)
            coarsened = len(old_refined - backend.tree.refined)
            active = backend.n_active
            steps.append({
                "step": step, "active_before": before, "active_after": active,
                "occupancy": active / backend.n_full,
                "executed_refine": refined, "executed_coarsen_groups": coarsened,
                "switching": 3 * (refined + coarsened) / backend.n_full,
                "budget_target": target, "budget_matched": active == target if target is not None else None,
            })
        if capture:
            fields.append(backend.current_field())
            level_maps.append(refinement_level_map(backend.tree, backend.shape))

    image = fields[-1] if capture else backend.current_field()
    return DeploymentResult(image, backend.n_active, propagated_dofs, steps, fields, level_maps)
