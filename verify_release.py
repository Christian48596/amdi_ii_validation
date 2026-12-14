#!/usr/bin/env python3
"""Fast integrity and manuscript-number checks for the Learned AMDI release."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys

from tools.results_archive import ensure_results

ROOT = Path(__file__).resolve().parent

EXPECTED_SHA256 = {
    "checkpoints/ablation/full/best_policy.pt": "fe49ac8905b1aadec1f38b30a98866c6b17ffd0366de6593d2b367823e53bf6c",
    "checkpoints/ablation/no_occupancy/best_policy.pt": "9899a3c7caf76cd9a250139586e85602785ab67bf8db18f7fd77e939d305effe",
    "checkpoints/ablation/no_switching/best_policy.pt": "df6d5340f18380dd073ed00ccc5e65fa6ba0bdfc300df996505db2b6514051b4",
    "checkpoints/pareto/occ_0p03/best_policy.pt": "c66e13ba7ffe748e0f03d3b0a91f8141fc18239a7ef77228cf876289cd8e60e1",
    "checkpoints/pareto/occ_0p08/best_policy.pt": "f4b00bdd4cd4575bf51e418b665d2d31db9e7d4278bded86bb3654b249387688",
    "checkpoints/pareto/occ_0p15/best_policy.pt": "fe49ac8905b1aadec1f38b30a98866c6b17ffd0366de6593d2b367823e53bf6c",
    "checkpoints/pareto/occ_0p25/best_policy.pt": "272be55c95168b61cd991599a01e07a38c9112b427a2cdbc1e2608fefe7cb6a7",
    "checkpoints/pareto/occ_0p3/best_policy.pt": "5a5b949d6495937ad476c21d08b53e61ca5cb6bb30416d808f41b99110c3a69d",
    "checkpoints/pareto/occ_0p6/best_policy.pt": "48a68f93f25fd71a8d74a10e3816d6b2c576ccc277782f3d07ded05edd5839f5",
    "checkpoints/robustness/20260811/best_policy.pt": "fe49ac8905b1aadec1f38b30a98866c6b17ffd0366de6593d2b367823e53bf6c",
    "checkpoints/robustness/20260817/best_policy.pt": "9e81a89b0e3b0e2b60595df46dff8ebe5c015c38f75a0ea285fb96f1bf0d8668",
    "checkpoints/robustness/20260823/best_policy.pt": "4d778066965b6acb14e7d5cd4f6e3ac05e6541f0169b4bfb2fc5829d3f1eeae7",
    "checkpoints/selected/best_policy.pt": "fe49ac8905b1aadec1f38b30a98866c6b17ffd0366de6593d2b367823e53bf6c",
}

REQUIRED_RESULT_FILES = (
    "results/selector_study/evolving/phantom_8107_projection.json",
    "results/selector_study/bsds500/photo_projection.json",
    "results/selector_study/bsds500/photo_projection.csv",
    "results/11_section5_diagnostics/action_energy_by_step.csv",
    "results/11_section5_diagnostics/deterministic_candidates.csv",
    "results/11_section5_diagnostics/status.json",
    "results/11_section5_diagnostics/step_diagnostics.csv",
    "results/11_section5_diagnostics/summary.csv",
    "results/11_section5_diagnostics/terminal_metrics.csv",
    "results/12_section5_controls/holdout_paired_differences.csv",
    "results/12_section5_controls/holdout_runs.csv",
    "results/12_section5_controls/holdout_summary.csv",
    "results/12_section5_controls/pareto_baselines.csv",
    "results/12_section5_controls/pareto_control_frontiers.csv",
    "results/12_section5_controls/pareto_control_runs.csv",
    "results/12_section5_controls/selected_on_validation.json",
    "results/12_section5_controls/transfer_paired_differences.csv",
    "results/12_section5_controls/transfer_runs.csv",
    "results/12_section5_controls/transfer_summary.csv",
    "results/12_section5_controls/validation_grid.csv",
)

FIGURE_STEMS = (
    "Fig_four_region_reconstruction_and_refinement",
    "Fig_section5_action_energy_audit",
    "Fig_section5_matched_frontiers",
    "Fig_resolution_transfer",
    "Fig_robustness_ablation",
    "Fig_vampyr_localization",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def assert_close(actual, expected, name, atol=5e-13):
    if not abs(float(actual) - float(expected)) <= atol + 5e-12 * abs(float(expected)):
        raise AssertionError(f"{name}: {actual} != {expected}")


def read_csv(relative_path: str) -> list[dict[str, str]]:
    with (ROOT / relative_path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def row_for(rows, **criteria):
    return next(
        row for row in rows
        if all(str(row[key]) == str(value) for key, value in criteria.items())
    )


SELECTOR_FIGURES = (
    "selector_workflow.pdf", "bsds500_128_matched_budgets.pdf",
    "mona_lisa_mona_lisa_allocation.pdf", "evolving_tree_sequence.pdf",
)


def figure_directory() -> Path:
    archived = ROOT / "results/manuscript_figures"
    return archived if (ROOT / "results.zip").exists() or archived.is_dir() else ROOT / "IMG"


def verify_figures() -> None:
    folder = figure_directory()
    expected = {f"{stem}.{suffix}" for stem in FIGURE_STEMS for suffix in ("pdf", "png")}
    expected.update(SELECTOR_FIGURES)
    actual = {path.name for path in folder.iterdir() if path.is_file()}
    if actual != expected:
        raise AssertionError(
            f"{folder} contents differ from the required manuscript figures: "
            f"missing={sorted(expected - actual)}, extra={sorted(actual - expected)}"
        )
    for name in sorted(expected):
        data = (folder / name).read_bytes()
        if name.endswith(".png"):
            if not data.startswith(b"\x89PNG\r\n\x1a\n"):
                raise AssertionError(f"invalid PNG signature: {folder}/{name}")
            if not data.endswith(b"IEND\xaeB\x60\x82"):
                raise AssertionError(f"truncated PNG: {folder}/{name}")
        else:
            if not data.startswith(b"%PDF-") or b"%%EOF" not in data[-2048:]:
                raise AssertionError(f"invalid PDF: {folder}/{name}")


def verify_selector_study() -> None:
    study = ROOT / "results" / "selector_study"
    report = study / "report"
    expected = {"holdout": 9, "evolving": 12, "bsds500": 200, "mona_lisa": 1}
    for suite, count in expected.items():
        state = json.loads((study / suite / "status.json").read_text(encoding="utf-8"))
        assert state["full_cohort"] and state["complete"] and state["completed_cases"] == count
        assert len(list((study / suite / "cases").glob("*/completed.json"))) == count
    reports = json.loads((report / "report.json").read_text(encoding="utf-8"))
    assert {entry["suite"]: entry["n_images"] for entry in reports["suites"]} == expected
    audits = read_csv("results/selector_study/report/budget_audit.csv")
    replay_counts = {"holdout": 4, "evolving": 7, "bsds500": 198, "mona_lisa": 1}
    for suite, count in expected.items():
        for comparison, total, accepted in (("matched", 3 * count, 3 * count),
                                            ("terminal_match", count, count),
                                            ("replay", count, replay_counts[suite])):
            rows = [r for r in audits if r["suite"] == suite and r["comparison"] == comparison]
            assert len(rows) == total and sum(r["matched_all"] == "True" for r in rows) == accepted

    photo_steps = read_csv("results/selector_study/bsds500/steps.csv")
    native = [r for r in photo_steps if r["comparison"] == "native" and r["method"] == "ppo"]
    assert len(native) == 200 * 6
    assert sum(int(r["executed_refine"]) for r in native if r["step"] == "1") == 854
    assert sum(int(r["executed_refine"]) for r in native) == 865
    means = read_csv("results/selector_study/report/terminal_means.csv")
    for method, expected_error in (("rank_haar", 0.207915097657),
                                   ("ppo", 0.208015660271),
                                   ("rank_residual", 0.209703073371)):
        row = row_for(means, suite="bsds500", comparison="replay", method=method)
        assert row["n_images"] == "198"
        assert_close(row["reference_error"], expected_error, f"photographic replay {method}")
    with (study / "timing" / "timing_runs.csv").open(encoding="utf-8", newline="") as stream:
        timed = list(csv.DictReader(stream))
    assert len(timed) == 300 and all(float(row["elapsed_s"]) > 0 for row in timed)
    for suite in ("bsds500", "mona_lisa"):
        source = json.loads((ROOT / "data" / "manifests" / f"{suite}.json").read_text(encoding="utf-8"))
        assert len(source["images"]) == expected[suite]
    for name in SELECTOR_FIGURES:
        assert sha256(report / name) == sha256(figure_directory() / name), name

    run = json.loads((study / "run_plan.json").read_text(encoding="utf-8"))
    timing = json.loads((study / "timing/timing_environment.json").read_text(encoding="utf-8"))
    validation = json.loads((ROOT / "results/validation_run.json").read_text(encoding="utf-8"))
    policy = sha256(ROOT / "checkpoints/selected/best_policy.pt")
    controls = sha256(ROOT / "results/12_section5_controls/selected_on_validation.json")
    assert run["checkpoint_sha256"] == timing["checkpoint_sha256"] == validation["checkpoint_sha256"] == policy
    assert timing["controls_sha256"] == validation["controls_sha256"] == controls
    assert run["config_sha256"] == timing["config_sha256"] == sha256(ROOT / "configs/publication.json")
    assert validation["policy_source"] == "trained" and timing["status"] == "complete"

    projection = json.loads((study / "evolving/phantom_8107_projection.json").read_text())
    assert projection["checkpoint_sha256"] == policy and projection["controls_sha256"] == controls
    assert projection["config_sha256"] == run["config_sha256"]
    assert_close(projection["first_tree_terminal_projection_floor"], 0.12108403096452071,
                 "terminal projection onto the first tree of phantom 8107")
    terminal = read_csv("results/selector_study/evolving/cases/edge_texture_8107/terminal.csv")
    for method, field in (("ppo", "native_terminal_reference_error"),
                          ("ppo_first", "first_decision_only_terminal_reference_error"),
                          ("threshold", "threshold_terminal_reference_error")):
        recorded = row_for(terminal, method=method, comparison="native")
        assert_close(projection[field], recorded["reference_error"], f"phantom 8107 {method}")
    assert projection["second_decision_refined_pixels"] == 4
    assert projection["second_decision_refined_pixels_on_new_children"] == 4
    assert projection["second_decision_refined_pixels_in_edge_region"] == 4

    photo_projection = json.loads((study / "bsds500/photo_projection.json").read_text())
    assert photo_projection["checkpoint_sha256"] == policy and photo_projection["config_sha256"] == run["config_sha256"]
    assert photo_projection["eligible_native_images"] == 200
    assert photo_projection["late_splits"] == photo_projection["late_splits_initially_eligible"] == 11
    assert photo_projection["late_splits_on_children_of_first_splits"] == 0
    assert photo_projection["images_with_late_refinements"] == photo_projection["native_below_first_floor"] == 10
    assert photo_projection["upfront_reachable"] == photo_projection["upfront_lower_reference_error"] == 10
    cases = read_csv("results/selector_study/bsds500/photo_projection.csv")
    later_ids = {row["case_id"] for row in native if int(row["step"]) > 1 and int(row["executed_refine"]) > 0}
    assert len(cases) == 10 and {r["case_id"] for r in cases} == later_ids
    assert all(float(row["upfront_minus_native"]) < 0 and int(row["extra_propagated_dofs"]) > 0 for row in cases)


def verify_manifest() -> None:
    manifest = ROOT / "MANIFEST.sha256"
    if not manifest.exists():
        raise FileNotFoundError("MANIFEST.sha256")
    listed = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, relative = line.split("  ", 1)
        relative = relative.removeprefix("./")
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(f"manifest entry missing: {relative}")
        actual = sha256(path)
        if actual != expected:
            raise AssertionError(f"manifest mismatch: {relative}")
        listed.add(relative)
    if (ROOT / "results.zip").is_file() and "results.zip" not in listed:
        raise AssertionError("results.zip is absent from MANIFEST.sha256")
    # Authenticate the complete archive before using any of its scientific records.
    listed.update(ensure_results(ROOT, verify=True))
    required = set(REQUIRED_RESULT_FILES)
    folder = figure_directory().relative_to(ROOT)
    required.update(str(folder / name) for name in SELECTOR_FIGURES)
    required.update(str(folder / f"{stem}.{suffix}") for stem in FIGURE_STEMS for suffix in ("pdf", "png"))
    if "results.zip" in listed:
        required.update(("configs/selected_on_validation.json", "results/figure_assets/four_region_fields.npz"))
    if missing := required - listed:
        raise AssertionError(f"Release files absent from the manifest or archive: {sorted(missing)}")


def verify_training_records() -> None:
    folder = ROOT / "results/training_records"
    checkpoints = ROOT / "checkpoints"
    for relative in EXPECTED_SHA256:
        path = Path(relative)
        record = folder / path.parent.relative_to("checkpoints")
        if not (record / "training_log.json").is_file():
            raise FileNotFoundError(record / "training_log.json")
    receipts = sorted(folder.rglob("completed.json"))
    if len(receipts) != 10:
        raise AssertionError("Expected one completion record for each of the ten distinct training runs")
    for receipt in receipts:
        hashes = json.loads(receipt.read_text(encoding="utf-8"))["outputs"]
        assert sha256(receipt.parent / "training_log.json") == hashes["training_log.json"], receipt
        weight = checkpoints / receipt.parent.relative_to(folder) / "best_policy.pt"
        assert sha256(weight) == hashes["best_policy.pt"], receipt


def main() -> None:
    verify_manifest()
    if (ROOT / "results.zip").is_file():
        verify_training_records()
        assert sha256(ROOT / "configs/selected_on_validation.json") == sha256(
            ROOT / "results/12_section5_controls/selected_on_validation.json"
        )
    for relative, expected in EXPECTED_SHA256.items():
        path = ROOT / relative
        if not path.exists():
            raise FileNotFoundError(relative)
        actual = sha256(path)
        if actual != expected:
            raise AssertionError(f"SHA-256 mismatch for {relative}: {actual}")

    config = json.loads((ROOT / "configs/publication.json").read_text(encoding="utf-8"))
    assert config["training"]["seed"] == 20260811
    assert config["training"]["n_steps"] == 6
    assert config["ppo"]["updates"] == 400
    assert config["ppo"]["trajectories_per_update"] == 16
    assert_close(config["ppo"]["epsilon_ppo"], 0.10, "epsilon_ppo")
    assert_close(config["ppo"]["learning_rate"], 5e-5, "learning_rate")
    assert_close(config["ppo"]["c_h"], 0.02, "entropy coefficient")
    assert_close(config["reward"]["lambda_occ"], 0.15, "selected lambda_occ")

    summary = json.loads(
        (ROOT / "results/publication_summary_FINAL/publication_summary_FINAL.json")
        .read_text(encoding="utf-8")
    )
    holdout = {row["method"]: row for row in summary["holdout"]}
    assert set(holdout) == {"AMDI", "Learned AMDI", "Uniform AMDI reference"}
    assert_close(holdout["AMDI"]["reference_error_mean"], 0.17496419044413442, "AMDI E_ref")
    assert_close(holdout["AMDI"]["C_rel_mean"], 0.13736979166666666, "AMDI C_rel")
    assert_close(holdout["Learned AMDI"]["reference_error_mean"], 0.14654217146144652, "Learned E_ref")
    assert_close(holdout["Learned AMDI"]["C_rel_mean"], 0.22428385416666666, "Learned C_rel")
    assert_close(holdout["Learned AMDI"]["RMSE_mean"], 0.052429345562798595, "Learned RMSE")
    assert_close(holdout["Learned AMDI"]["SSIM_mean"], 0.8053667771023174, "Learned SSIM")

    weights = [round(float(row["lambda_occ"]), 2) for row in summary["pareto"]]
    assert weights == [0.03, 0.08, 0.15, 0.25, 0.30, 0.60]
    selected_pareto = next(
        row for row in summary["pareto"]
        if abs(float(row["lambda_occ"]) - 0.25) <= 1e-8 + 1e-5 * 0.25
    )
    assert_close(selected_pareto["RMSE_mean"], 0.05177894977833458, "Pareto 0.25 RMSE")
    assert_close(selected_pareto["SSIM_mean"], 0.8183477616073724, "Pareto 0.25 SSIM")

    for relative in REQUIRED_RESULT_FILES:
        if not (ROOT / relative).is_file():
            raise FileNotFoundError(relative)
    status = json.loads(
        (ROOT / "results/11_section5_diagnostics/status.json").read_text(encoding="utf-8")
    )
    assert status["holdout_reference_check"] == "PASS"
    assert status["mismatches"] == []

    diagnostic = read_csv("results/11_section5_diagnostics/summary.csv")
    deterministic = row_for(diagnostic, dataset="holdout", n="32", method="AMDI")
    learned = row_for(diagnostic, dataset="holdout", n="32", method="Learned AMDI")
    decision_one = row_for(
        diagnostic, dataset="holdout", n="32", method="Learned: decision 1 only"
    )
    assert int(float(deterministic["total_executed_refine"])) == 0
    assert int(float(deterministic["total_executed_coarsen_groups"])) == 4
    assert int(float(learned["total_executed_refine"])) == 270
    assert int(float(learned["total_executed_coarsen_groups"])) == 7
    assert int(float(learned["adaptation_energy_increases"])) == 20
    assert_close(decision_one["reference_error"], 0.14714295333805705, "decision-1 E_ref")

    action_rows = read_csv("results/11_section5_diagnostics/action_energy_by_step.csv")
    learned_steps = {
        int(row["step"]): int(float(row["executed_refine_total"]))
        for row in action_rows
        if row["dataset"] == "holdout" and row["n"] == "32"
        and row["method"] == "Learned AMDI"
    }
    assert learned_steps == {1: 255, 2: 9, 3: 6, 4: 0, 5: 0, 6: 0}

    candidates = read_csv("results/11_section5_diagnostics/deterministic_candidates.csv")
    selected_candidates = [
        row for row in candidates
        if row["dataset"] == "holdout" and row["n"] == "32" and row["selected"] == "1"
    ]
    assert len(selected_candidates) == 54
    assert not any(row["candidate_type"] == "refine" for row in selected_candidates)

    controls = read_csv("results/12_section5_controls/holdout_summary.csv")
    threshold = row_for(
        controls, dataset="holdout", n="32",
        method="Threshold: matched validation occupancy",
    )
    topk = row_for(
        controls, dataset="holdout", n="32",
        method="Top-K: matched validation occupancy",
    )
    retain = row_for(controls, dataset="holdout", n="32", method="Retain initial tree")
    assert_close(threshold["reference_error"], 0.14616956027003805, "threshold E_ref")
    assert_close(threshold["C_rel"], 0.22330729166666666, "threshold C_rel")
    assert_close(topk["reference_error"], 0.15352720341532247, "top-K E_ref")
    assert_close(topk["C_rel"], 0.197265625, "top-K C_rel")
    assert_close(retain["reference_error"], 0.17493927881362292, "retain E_ref")

    selection = json.loads(
        (ROOT / "results/12_section5_controls/selected_on_validation.json")
        .read_text(encoding="utf-8")
    )
    assert selection["validation_image_seeds"] == [100, 101, 102, 103]
    assert selection["topk_matched_validation_occupancy"]["parameter"] == 20
    assert_close(
        selection["threshold_matched_validation_occupancy"]["parameter"],
        0.006875338911534438,
        "selected threshold",
    )

    protocol = summary["protocol_alignment"]
    assert protocol["pass"] is True
    assert float(protocol["final_relative_difference"]) < 1e-14
    assert int(protocol["tree_distance"]) == 0
    reference = summary["reference_check"]
    assert (
        reference["pass"] is True
        and reference["basis_size"] == 1024
        and reference["energy_monotone"] is True
    )

    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert "family-names: Beck" in citation
    assert "given-names: Joakim Henrik" in citation
    assert "family-names: Frediani" not in citation
    assert (ROOT / "LICENSE").is_file()

    verify_figures()
    verify_selector_study()

    print("Learned AMDI release verification: PASS")
    print("- checkpoint hashes and frozen configuration: PASS")
    print("- manuscript and Section 5 numerical values: PASS")
    print("- deterministic, control, and reference records: PASS")
    print("- first-tree projection and retrospective photographic replay: PASS")
    print("- ten manuscript figures: PASS")
    print("- four cohorts, matched budgets and 300 deployment timings: PASS")
    print("- citation, license, and SHA-256 manifest: PASS")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Learned AMDI release verification: FAIL\n{exc}", file=sys.stderr)
        raise
