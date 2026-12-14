# Numerical provenance

## Solver and checkpoint

The deterministic implementation in `amdi/` originated in the companion AMDI validation archive, `amdi_validation_v0.4.zip`, with SHA-256 `f6ebe3d477f617f647a6cb523a9ad72196b753b1fe4a1e5ebed348315139b95a`. Both classical and learned allocation use the adaptive tensor-product Haar solver. The selected policy file has SHA-256 `fe49ac8905b1aadec1f38b30a98866c6b17ffd0366de6593d2b367823e53bf6c`. The verification records in `results/validation/` accompany the production configuration. [Configuration](../configs/publication.json) · [Recorded outputs](../results.zip)

## Images

Each BSDS500 observation uses a central 128 × 128 grayscale crop from the official test split. Original image IDs, source dimensions, coordinates and hashes appear in the [photographic manifest](../data/manifests/bsds500.json). Cite P. Arbeláez, M. Maire, C. Fowlkes and J. Malik, *Contour Detection and Hierarchical Image Segmentation*, IEEE TPAMI **33**, 898–916 (2011). [Berkeley dataset](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html)

The painting is Leonardo da Vinci’s *Mona Lisa*, Musée du Louvre, digital reproduction by C2RMF. The experiment crops the source rectangle (1350, 1500) to (6550, 6700) measured from the upper left, converts it to grayscale and resamples it to 128 × 128 with Lanczos interpolation. [Painting manifest](../data/manifests/mona_lisa.json) · [Source and image-use information](https://commons.wikimedia.org/wiki/File:Mona_Lisa,_by_Leonardo_da_Vinci,_from_C2RMF.jpg)

## Recorded calculations

The four-cohort dataset contains completed per-image trajectories, metrics, panel arrays for selected examples, budget-eligibility records and the same-run report. The run plan records the settings, code fingerprints and numerical environment at the time of measurement. Fresh runs generate their own fingerprints. The published run plan is `results/selector_study/run_plan.json`. The case measurements sit in the cohort directories under `results/selector_study/`.

The Apple M3 Max run on 11–12 December 2026 trained ten policy configurations, evaluated the recorded policies and produced the VAMPyR/MRCPP projection. The 300 deployments use a single numerical thread, with inventory, package versions, clock scope and process RSS definitions in `results/selector_study/timing/timing_environment.json`. Experiment 07 separately times transfer evaluation, which includes reference-based evaluation steps on the learned path. Those timings are in `results/07_resolution_transfer/resolution_transfer_runs.csv`.

### Offline training time

Elapsed times for the original Mac training phase were estimated from completion-file timestamps. The following are UTC modification times from the original run archive. The table gives the original run paths. The distributed copies of the training records are in `results/training_records/`. Use the UTC times below, since archive extraction can change local file times.

| Phase boundary | File from the original run | UTC |
|---|---|---|
| Uniform-reference check completed, immediately before training | `03_uniform_reference_check/completed.json` | 2026-12-11 12:13:04 |
| Principal fit completed | `checkpoints/selected/completed.json` | 2026-12-11 14:24:28 |
| Final distinct training configuration completed | `checkpoints/robustness/20260823/completed.json` | 2026-12-12 14:13:46 |

Measured from the first boundary, the intervals are 2 h 11 min 24 s for the selected policy and 26 h 00 min 42 s for all ten configurations. They include rollouts, optimization, validation, checkpoint writing and intervening overhead. The 300 deployment timings use the separate per-image benchmark clock.
