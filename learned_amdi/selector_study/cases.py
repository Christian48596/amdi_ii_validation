"""Paired observations and region diagnostics for the selector comparisons."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np

from amdi.synthetic import add_gaussian_noise
from ..datasets import noisy_case

# SHA-256 of sorted 'filename git_blob_sha1\n' records for the 200 original
# JPEGs in BIDS/BSDS500 test tree 290589d7aba23c27839a7b82bb1b3b079b4ab87a.
BSDS_TEST_DIGEST = "0771a9d0a015e8f74a453fe6cc590365b4ddc7b5a4c072f3bbe4a3e53ef5b66e"
MONA_SHA1 = "9dd1ef62e956756ac03c33b373d9d839c4894a3d"
IMAGE_PROTOCOL = "amdi-real-images-v1"
REAL_SUITES = ("bsds500", "mona_lisa")
EVOLVING_SEEDS = tuple(range(8100, 8112))


@dataclass(frozen=True)
class StudyCase:
    suite: str
    case_id: str
    image_seed: int
    noise_seed: int
    truth: np.ndarray
    noisy: np.ndarray
    regions: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return self.truth.shape[0]


def evolving_image(seed: int, n: int = 64) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Fixed-observation phantom with separate persistent-edge and texture ROIs.

    Fractions are in unit-square coordinates at pixel centers. Edge orientation,
    texture phase, and patch center vary reproducibly across the image seeds.
    The full-grid AMDI trajectory determines whether detail actually migrates.
    """
    rng = np.random.default_rng(seed)
    y, x = (np.indices((n, n), dtype=float) + 0.5) / n
    edge_x = rng.uniform(0.23, 0.30) + rng.uniform(-0.18, 0.18) * (y - 0.5)
    cx, cy = rng.uniform(0.70, 0.78), rng.uniform(0.43, 0.57)
    phi_x, phi_y = rng.uniform(0, 2 * np.pi, 2)
    # A soft window keeps the oscillatory patch spatially separate from the edge.
    dx, dy = (x - cx) / 0.20, (y - cy) / 0.25
    window = np.maximum(0, 1 - dx * dx) ** 2 * np.maximum(0, 1 - dy * dy) ** 2
    cycles = rng.integers(12, 16)
    texture = np.cos(2 * np.pi * cycles * x + phi_x) * np.sin(2 * np.pi * 8 * y + phi_y)
    truth = 0.24 + 0.08 * y + 0.38 * (x > edge_x) + 0.19 * window * texture
    regions = {
        "edge": (np.abs(x - edge_x) < 0.065) & (y > 0.15) & (y < 0.85),
        "texture": (np.abs(dx) <= 0.65) & (np.abs(dy) <= 0.65),
    }
    return truth, regions


def reference_region_detail(field: np.ndarray, regions: dict[str, np.ndarray]) -> dict[str, float]:
    """Mean squared Haar-detail energy per pixel in wholly contained 2x2 cells.

    For block B, sum (u - mean(B))² equals the sum of the three squared
    orthonormal Haar detail coefficients. Divide by four for energy per pixel.
    The fixed ROI masks are independent of every selector and reference field.
    """
    u = np.asarray(field, dtype=float)
    height, width = u.shape
    if height % 2 or width % 2:
        raise ValueError("region detail requires even image dimensions")
    blocks = u.reshape(height // 2, 2, width // 2, 2)
    energy = np.mean((blocks - blocks.mean(axis=(1, 3), keepdims=True)) ** 2, axis=(1, 3))
    result = {}
    for name, region in regions.items():
        if region.shape != u.shape:
            raise ValueError(f"{name} region and field shapes differ")
        inside = region.reshape(blocks.shape).all(axis=(1, 3))
        if not inside.any():
            raise ValueError(f"no complete 2x2 blocks in the {name} region")
        result[name] = float(energy[inside].mean())
    return result


def bsds_digest(records) -> str:
    lines = sorted(f"{r['source_name']} {r['git_blob_sha1']}\n" for r in records)
    return hashlib.sha256("".join(lines).encode("ascii")).hexdigest()


def _manifest(suite: str, data_dir: Path) -> list[dict]:
    path = data_dir / suite / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Prepare {suite} with python run_study.py prepare "
            f"--suite {suite} --data-dir {data_dir}"
        )
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc["protocol"] != IMAGE_PROTOCOL or doc["suite"] != suite:
        raise ValueError(f"unexpected image protocol or suite in {path}")
    rows = doc["images"]
    if suite == "bsds500":
        if len(rows) != 200 or bsds_digest(rows) != BSDS_TEST_DIGEST:
            raise ValueError(f"original BSDS500 test split identity mismatch in {path}")
    elif len(rows) != 1 or rows[0]["source_sha1"] != MONA_SHA1:
        raise ValueError(f"C2RMF source identity mismatch in {path}")
    return rows


def _load_crop(suite: str, data_dir: Path, row: dict) -> np.ndarray:
    digest = row["crop_sha256"]
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("invalid crop checksum in image manifest")
    path = data_dir / suite / "crops" / f"{digest}.npy"
    arr = np.load(path, allow_pickle=False)
    if arr.dtype != np.uint8 or arr.shape != (128, 128) or hashlib.sha256(arr.tobytes()).hexdigest() != digest:
        raise ValueError(f"image shape, dtype or checksum mismatch: {path}")
    return arr


def check_images(suite: str, data_dir: Path) -> int:
    rows = _manifest(suite, data_dir)
    for row in rows:
        _load_crop(suite, data_dir, row)
    return len(rows)


def iter_cases(suite: str, cfg: dict, data_dir: Path = Path("data/study")) -> Iterator[StudyCase]:
    """Yield each prescribed case exactly once, with its clipped paired noise draw."""
    data = cfg["data"]
    sigma = float(data["noise_sigma"])
    if suite in ("validation", "holdout"):
        validation = suite == "validation"
        seeds = data["validation_image_seeds" if validation else "test_image_seeds"]
        shift = 20000 if validation else 30000
        specs = [("random_multiscale", f"random_{s}", int(s), shift + int(s)) for s in seeds]
        if not validation:
            specs.append(("four_region", "four_region", 0, 137))
        for kind, label, seed, noise in specs:
            truth, noisy = noisy_case(kind, int(data["train_n"]), seed, sigma, noise)
            yield StudyCase(suite, label, seed, noise, truth, noisy)
    elif suite == "evolving":
        for seed in EVOLVING_SEEDS:
            truth, regions = evolving_image(seed)
            noise_seed = 80000 + seed
            noisy = add_gaussian_noise(truth, sigma, seed=noise_seed)
            yield StudyCase(suite, f"edge_texture_{seed}", seed, noise_seed, truth, noisy, regions)
    elif suite in REAL_SUITES:
        root = Path(data_dir)
        for row in _manifest(suite, root):
            truth = _load_crop(suite, root, row).astype(float) / 255.0
            seed = int(Path(row["source_name"]).stem) if suite == "bsds500" else 0
            label = f"bsds_{seed}" if suite == "bsds500" else "mona_lisa"
            noise_seed = 2000000 + seed if suite == "bsds500" else 3000000
            noisy = add_gaussian_noise(truth, sigma, seed=noise_seed)
            yield StudyCase(suite, label, seed, noise_seed, truth, noisy)
    else:
        raise ValueError(f"unknown study suite: {suite}")
