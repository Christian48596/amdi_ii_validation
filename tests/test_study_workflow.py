"""Check that one complete run carries its selected policy and controls into each evaluation."""
from pathlib import Path

import pytest

import run_study as study
from experiments import validation_suite
from tools import photo_projection, tree_projection


@pytest.mark.parametrize("use_stored", [False, True])
def test_full_study_passes_its_own_training_and_results(monkeypatch, tmp_path, use_stored):
    stages = []
    selected = tmp_path / "selected.pt"
    controls = tmp_path / "controls.json"
    selector = tmp_path / "selector_study"
    full_data = tmp_path / "prepared_images"

    def validate(output, *, device, retrain, vampyr):
        assert output == tmp_path / "experiments"
        assert retrain is not use_stored
        stages.append("validation")
        return selected, controls

    def measure(args, output, policy, parameters):
        assert (output, policy, parameters) == (selector, selected, controls)
        stages.append("measure")

    def project(*, config, checkpoint, controls, output):
        assert config == study.CONFIG and checkpoint == selected
        assert controls == tmp_path / "controls.json" and output == selector / "evolving"
        stages.append("projection")

    def project_photographs(*, study, data_dir, config, checkpoint, output):
        assert study == selector and data_dir == full_data
        assert config.name == "publication.json" and checkpoint == selected
        assert output == selector / "bsds500"
        stages.append("photographic projection")

    def noisy_input(command, *, check):
        assert check and Path(command[1]).name == "13_noisy_input.py"
        assert Path(command[-1]) == selector / "bsds500" / "noisy_input.csv"
        stages.append("noisy input")

    def report(source, output):
        assert (source, output) == (selector, selector / "report")
        stages.append("report")

    def figures(output, report_dir, **options):
        assert output == tmp_path / "figures" and report_dir == selector / "report"
        assert options["checkpoint"] == selected
        assert options["experiment_root"] == tmp_path / "experiments"
        stages.append("figures")

    monkeypatch.setattr(study, "prepare_images", lambda args: stages.append("prepare"))
    monkeypatch.setattr(validation_suite, "run_validation", validate)
    monkeypatch.setattr(study, "evaluate", measure)
    monkeypatch.setattr(study, "benchmark", measure)
    monkeypatch.setattr(tree_projection, "phantom_projection", project)
    monkeypatch.setattr(photo_projection, "compute_photo_diagnostics", project_photographs)
    monkeypatch.setattr(study.subprocess, "run", noisy_input)
    monkeypatch.setattr(study, "write_report", report)
    monkeypatch.setattr(study, "write_figures", figures)
    args = ["all", "--output", str(tmp_path), "--data-dir", str(full_data)]
    if use_stored:
        args.append("--use-published-checkpoints")
    study.full_study(study.parser().parse_args(args))
    assert stages == ["prepare", "validation", "measure", "projection", "photographic projection",
                      "measure", "noisy input", "report", "figures"]


def test_plan_has_no_side_effect_and_archive_is_protected(tmp_path, capsys):
    output = tmp_path / "new-run"
    study.full_study(study.parser().parse_args(["all", "--plan", "--output", str(output)]))
    assert not output.exists()
    assert "Train the selected policy" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        study.parser().parse_args(["all", "--output", str(study.ARCHIVE)])
