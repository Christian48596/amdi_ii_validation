"""Regression checks for allocation, work accounting and evidence reuse."""
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from tools.results_archive import ensure_results
from amdi.metrics import rmse, ssim
from learned_amdi.backend import build_backend
from learned_amdi.selector_study import protocol
from learned_amdi.selector_study.cases import evolving_image, iter_cases, reference_region_detail
from learned_amdi.selector_study.report import _interval
from learned_amdi.selector_study.selectors import budget_schedule, load_actor, run_deployment


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cfg():
    return json.loads((ROOT / "configs/publication.json").read_text())


def test_checkpoint_reproduces_holdout_and_first_decision_freeze(cfg):
    case = next(iter_cases("holdout", cfg))
    ensure_results(ROOT)
    records = ROOT / "results/12_section5_controls/holdout_runs.csv"
    with records.open(newline="", encoding="utf8") as stream:
        expected = next(row for row in csv.DictReader(stream)
                        if row["case_id"] == case.case_id and row["method"] == "Learned AMDI")

    actor = load_actor(ROOT / "checkpoints/selected/best_policy.pt")
    full = run_deployment(case.noisy, cfg, "ppo", policy=actor, capture=True)
    once = run_deployment(case.noisy, cfg, "ppo_first", policy=actor, capture=True)
    image = np.clip(full.image, 0, 1)
    assert full.n_active == int(expected["active_dofs"])
    assert rmse(image, case.truth) == pytest.approx(float(expected["RMSE"]), abs=1.e-9, rel=0)
    assert ssim(image, case.truth) == pytest.approx(float(expected["SSIM"]), abs=1.e-9, rel=0)

    np.testing.assert_array_equal(full.level_maps[0], once.level_maps[0])
    np.testing.assert_array_equal(full.fields[0], once.fields[0])
    assert full.steps[0]["executed_refine"] > 0
    assert sum(step["executed_refine"] for step in full.steps[1:]) > 0
    for step, levels in zip(once.steps[1:], once.level_maps[1:]):
        assert step["executed_refine"] == step["executed_coarsen_groups"] == 0
        np.testing.assert_array_equal(levels, once.level_maps[0])
    assert full.n_active > once.n_active


def test_ranked_budgets_count_trees_used_for_propagation(cfg):
    noisy = np.full((16, 16), 0.5)
    initial = build_backend(noisy, cfg).n_active
    n_steps = cfg["training"]["n_steps"]
    targets = budget_schedule(initial, noisy.size, n_steps, (initial + 12) / noisy.size)
    expected_before = [initial, *targets[:-1]]
    for method in ("rank_haar", "rank_residual"):
        result = run_deployment(noisy, cfg, method, budget=targets)
        assert [s["active_before"] for s in result.steps] == expected_before
        assert [s["active_after"] for s in result.steps] == list(targets)
        assert all(s["budget_matched"] for s in result.steps)
        assert result.propagated_dofs == sum(expected_before)
        assert result.propagated_dofs < sum(targets)
        for s in result.steps:
            assert s["active_after"] - s["active_before"] == 3 * s["executed_refine"]

    # At most the pre-decision leaves can split. A legal count in the Haar
    # lattice can still be unreachable in a single pass.
    immediate_full = (noisy.size,) * n_steps
    failed = run_deployment(noisy, cfg, "rank_haar", budget=immediate_full)
    assert not failed.steps[0]["budget_matched"]
    assert failed.steps[0]["active_after"] < failed.steps[0]["budget_target"]
    assert failed.propagated_dofs == sum(s["active_before"] for s in failed.steps)


def test_evolving_detail_uses_only_whole_blocks_in_fixed_regions():
    truth, regions = evolving_image(8100)
    assert not np.any(regions["edge"] & regions["texture"])
    field = np.zeros_like(truth)
    checkerboard = 2 * (np.indices(truth.shape).sum(axis=0) % 2) - 1
    field[regions["texture"]] = checkerboard[regions["texture"]]
    assert reference_region_detail(field, regions) == {"edge": 0.0, "texture": 1.0}
    field[~(regions["texture"] | regions["edge"])] = 1.e4
    assert reference_region_detail(field, regions) == {"edge": 0.0, "texture": 1.0}


def test_corrupted_and_incompatible_case_cache_is_rejected(cfg, tmp_path):
    case = next(iter_cases("holdout", cfg))

    def evaluate():
        return [{"rmse": 0.1}], [{"step": 1}], [], {}

    def cache_only():
        pytest.fail("A complete case must be reused without recomputation")

    directory = protocol._store_case(case, tmp_path, "protocol1", evaluate, False)
    assert protocol._store_case(case, tmp_path, "protocol1", cache_only, False) == directory
    with pytest.raises(ValueError, match="differs"):
        protocol._store_case(case, tmp_path, "protocol2", cache_only, False)
    (directory / "terminal.csv").write_text("rmse\n0.9\n")
    with pytest.raises(ValueError, match="Corrupt case archive"):
        protocol._store_case(case, tmp_path, "protocol1", cache_only, False)


def test_bootstrap_preserves_numeric_group_key_representation():
    group = (("bsds500", np.int64(128), "matched", np.float64(0.35)), "rank_haar")
    values = np.arange(1.0, 8.0)
    interval = _interval(values, samples=100, seed=762031, group_name=group)
    np.testing.assert_allclose(interval, [2.4964285714285714, 5.142857142857143])


def test_historical_times_belong_to_the_published_transfer_runs():
    ensure_results(ROOT)
    with (ROOT / "results/validation/archived_transfer_evaluation.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    submitted = json.loads((ROOT / "results/publication_summary_FINAL/publication_summary_FINAL.json").read_text())
    groups = defaultdict(list)
    for row in rows:
        assert float(row["runtime_s"]) > 0
        groups[(row["method"], int(row["n"]))].append(row)
    assert len(groups) == 6
    for (method, size), cases in groups.items():
        assert len({c["image_seed"] for c in cases}) == len(cases) == 4
        expected = next(r for r in submitted["resolution_transfer"] if r["method"] == method and int(r["n"]) == size)
        for column in ("reference_error", "C_rel", "RMSE", "SSIM"):
            assert abs(sum(float(c[column]) for c in cases) / len(cases) - float(expected[column + "_mean"])) < 1e-11


def test_first_tree_projection_averages_each_dyadic_leaf():
    from tools.tree_projection import project_on_leaf_map

    reference = np.arange(16.0).reshape(4, 4)
    levels = np.ones(reference.shape, dtype=int)
    levels[:2, :2] = 2
    projected = project_on_leaf_map(reference, levels)
    expected = np.array([[0, 1, 4.5, 4.5], [4, 5, 4.5, 4.5],
                         [10.5, 10.5, 12.5, 12.5], [10.5, 10.5, 12.5, 12.5]])
    np.testing.assert_array_equal(projected, expected)
    np.testing.assert_array_equal(project_on_leaf_map(projected, levels), projected)
