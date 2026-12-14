"""Paired selector experiments and reference-free deployment benchmarks."""

from pathlib import Path


def selected_controls(root: Path) -> Path:
    """Locate the fixed control parameters in a current or earlier checkout."""
    config = root / "configs/selected_on_validation.json"
    if config.is_file():
        return config
    return root / "results/12_section5_controls/selected_on_validation.json"
