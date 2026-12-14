# Reproducing the calculations

## Check the published results

The recorded run is distributed in [results.zip](results.zip). From the repository root, run the following command with Python 3.10 or later. It uses only the Python standard library.

```bash
python3 verify_release.py
```

The verifier expands the archive into `results/`, checks the release files and verifies numerical values reported in the manuscript. For inspection alone, `python3 tools/results_archive.py` expands the same archive using Python's standard library. The [figure and table index](docs/RESULTS_MAP.md) gives paths within the archive. The manuscript figures are under `results/manuscript_figures/` and the recorded training histories are under `results/training_records/`.

## Reproduce the calculations

Use the launcher from the repository root. It prepares its Python environment. The default full run trains from the distributed source and configuration, prepares the two external image sources, and writes fresh outputs to `runs/full/`. It can run without the published results archive. The first installation requires access to the dependency packages. The [distributed checkpoints](checkpoints/) and [frozen selector settings](configs/selected_on_validation.json) are available directly for evaluations using the published policies.

| Goal | Command | Default output |
|---|---|---|
| Train the policies and run the complete calculation | `./run_all.sh all` | `runs/full/` |
| Run the calculation with the exact distributed checkpoints | `./run_all.sh all --use-published-checkpoints --output runs/manuscript-replay` | `runs/manuscript-replay/` |
| Exercise the numerical path on a synthetic image | `./run_all.sh smoke` | `runs/smoke/` |
| Regenerate the selector report from stored measurements | `./run_all.sh report` | `runs/report/` |
| Regenerate the ten manuscript figures | `./run_all.sh figures` | `runs/figures/` |

The recorded study ran on an Apple M3 Max with 64 GiB of memory and used one numerical thread. The selected checkpoint SHA-256 is `fe49ac8905b1aadec1f38b30a98866c6b17ffd0366de6593d2b367823e53bf6c`. Training can produce different policies across numerical environments even with the same seeds. Use `--use-published-checkpoints` to evaluate these exact weights. The measured configuration is recorded in `results/selector_study/run_plan.json` and `results/selector_study/timing/timing_environment.json`.

Completed training configurations and numerical experiments can be reused when their stored checksums, configuration and run settings match. Separate runs with different settings, machines or environments by setting `--output` to a distinct directory. The report and figure commands expand the published archive automatically when they need its measurements or panel arrays. Both commands can run without fetching photographs or repeating training. The dependency files select pandas 2.x to preserve the published counts of exact ties when per-image CSV values are read back into floating-point arrays. For the individual calculation names and available options, run `./run_all.sh --help` and then `./run_all.sh COMMAND --help`.

## Individual experiment names

Call the tasks as `./run_all.sh NAME`. Each also has a numbered entry, for example `./run_all.sh experiment 07` for resolution transfer.

| Name | Number | Calculation |
|---|---:|---|
| `environment` | 00 | Record numerical packages and platform |
| `regression` | 01 | Compare the direct and wrapped deterministic solver |
| `alignment` | 02 | Audit propagate-then-adapt ordering |
| `reference` | 03 | Check the uniform fixed-tree trajectory |
| `train-policy` | 04 | Train one policy from the specified configuration |
| `holdout` | 05 | Evaluate deterministic and learned methods on nine inputs |
| `pareto` | 06 | Evaluate the accuracy–occupancy frontier |
| `transfer` | 07 | Compare deployment at three resolutions |
| `ablation` | 08 | Evaluate removal of the occupancy and switching penalties |
| `robustness` | 09 | Measure sensitivity to the training seed |
| `localization` | 10 | Compare regional AMDI and VAMPyR/MRCPP depth |
| `actions` | 11 | Record accepted actions, active trees and energies |
| `controls` | 12 | Tune conventional selectors and evaluate paired comparisons |
| `noisy-input` | 13 | Measure BSDS500 RMSE and SSIM before denoising |

## Inputs and evaluation

The public image sources can be prepared before the solver is run. To use local copies of both sources, run

```bash
./run_all.sh prepare --bsds-archive /path/to/BSR_bsds500.tgz --mona-image /path/to/Mona_Lisa_C2RMF.jpg
```

An extracted official test-image directory can be supplied with `--bsds-test-dir`. The default prepared-input location is `data/study/`. A full run accepts the same image-source options.

```bash
./run_all.sh evaluate --suites holdout evolving --output runs/selector_study
./run_all.sh evaluate --suites bsds500 mona_lisa --output runs/selector_study
./run_all.sh benchmark --output runs/selector_study
./run_all.sh report --source runs/selector_study --output runs/local_report
```

Run commands sequentially if they write to the same output directory. Completed selector cases and timing workers can be reused when the numerical protocol and environment match. A pilot using `--case-limit` on `evaluate` records how many of the requested cases completed. The shipped selector report contains the full cohorts. [Selector protocols](docs/SELECTOR_STUDY.md)

## First-tree approximation and replay

`./run_all.sh phantom-projection` generates the synthetic phantom 8107, deploys the selected actor and projects the terminal uniform AMDI reference onto the leaves of its first tree. Each projected value is the mean of the reference pixels in that leaf, which minimizes their sum of squared residuals. The relative error uses the same denominator as the deployment metrics. On this archived case the first tree admits a minimum terminal error of 0.121084. The native actor reached 0.120575 after a second split, whereas the one-decision threshold reached 0.120552 on a different tree of the same final size. The output also gives the unrestricted PPO trajectory, the first-decision-only PPO error and the error and size for the validation-selected Haar threshold. This calculation uses only the supplied code, configuration and weights. The published comparison is in `results/selector_study/evolving/phantom_8107_projection.json`.

`./run_all.sh photo-projection` reads the recorded native BSDS500 study and the prepared crops under `data/study/`. It identifies photographs with an executed refinement after decision one. After image preparation, the task can run locally without fetching any images. Choose `--source`, `--data-dir` and `--checkpoint` to use the corresponding data from a different completed evaluation.

For each selected photograph, `first_tree_floor` is the terminal error of the orthogonal projection onto the native first tree and `native_error` is the achieved native error. The later split locations and their initial eligibility are recorded in `late_split_cells`. The retrospective replay attempts to open exactly the native final tree at decision one and keep it fixed. `upfront_status` records whether that one-step transition is legal. For a reachable tree, `upfront_minus_native` gives the difference in terminal reference error and `extra_propagated_dofs` gives the additional sum of active coefficients entering the solves. This replay uses the final tree observed in hindsight and can increase cumulative work. The recorded cohort has ten photographs with eleven later splits. Each site was initially eligible, and on all ten the replay attained a lower reference error while using more cumulative coefficients. The per-image measurements are in `results/selector_study/bsds500/photo_projection.csv` and the cohort counts are in `results/selector_study/bsds500/photo_projection.json`.

Both diagnostics run as part of `./run_all.sh all` with that run's checkpoint. The full workflow writes the results under `runs/full/selector_study/evolving/` and `runs/full/selector_study/bsds500/`. Separate commands write under `runs/phantom_projection/` and `runs/photo_projection/`. The stored report can still be regenerated directly from the recorded measurements.

## Backend checks, training and controls

The deterministic regression compares direct and wrapped trajectories, tree identity and coefficient error on the same image. The protocol-alignment calculation independently compares propagation followed by adaptation within the same backend. The uniform-reference calculation checks the full 1,024-coefficient basis at 32 × 32 pixels and energy evolution over the six fixed-tree steps. The archived reference measurements are in `results/validation/`.

A complete fresh run trains ten distinct policy configurations. The selected actor is reused wherever the configuration and seed coincide, covering thirteen checkpoint roles. PPO training uses sixteen trajectories per update for 400 updates, with the selected training seed 20260811. The six occupancy weights are 0.03, 0.08, 0.15, 0.25, 0.30 and 0.60. The selected actor also supplies the full-reward ablation and the matching seed in the training-seed sensitivity analysis. The code compares holdout performance, occupancy frontiers, transfer to 64 × 64 and 128 × 128, removal of each reward penalty and independent training seeds. See the [fixed configuration](configs/publication.json) and [numerical protocol](docs/NUMERICAL_PROTOCOL.md).

For the action audit, the stored trajectories distinguish policy proposals from executed tree changes and record the energies before propagation, after propagation and after adaptation. For the classical controls, the number of top-ranked Haar details and fixed detail threshold are tuned on validation images 100–103 and frozen before the holdout and resolution-transfer tests. The archive contains the action records under `results/11_section5_diagnostics/` and both the validation-return and validation-occupancy choices in `results/12_section5_controls/selected_on_validation.json`.

The VAMPyR/MRCPP calculation projects the clean four-region analytic target with order five, precision 0.001 and maximum depth eight. The regional effective depths characterize spatial localization. With the archived projection, the run reads the external projection columns and tree summary and recomputes the deterministic and learned AMDI columns. The complete run supports `--vampyr auto`, `--vampyr required` and `--vampyr archived`. By default the launcher computes a fresh native projection. If the active Python environment lacks VAMPyR, the launcher creates a local conda-forge environment in `.amdi-native/`. It can obtain a checksum-verified micromamba executable when a package manager is needed. Use `--vampyr archived` to select the stored projection, or `--vampyr auto` to use the available backend. The stored reference tree is described in `results/validation/vampyr_tree_summary.json`.

## Noise and test images

The clean synthetic generator uses seeds 0–15 for training, 100–103 for validation and 1000–1007 for the random holdouts. The ninth holdout is the analytic four-region image. Every observation uses Gaussian noise of standard deviation 0.08 in unit intensity, followed by clipping to [0, 1].

| Evaluation | Noise seed |
|---|---|
| Validation control selection | 20000 + image seed |
| Random holdout | 30000 + image seed |
| Analytic four-region holdout | 137 |
| Common four-image frontier | 40000 + image seed |
| Resolution transfer and deployment timing | 50000 + image seed + side length |
| Reward ablation | 60000 + image seed |
| Policy-seed sensitivity | 70000 + image seed |
| Edge–texture phantoms | 80000 + image seed |
| BSDS500 | 2000000 + official image ID |
| Mona Lisa crop | 3000000 |

## Updating the same GitHub repository

Work from an existing clone of [Christian48596/amdi_ii_validation](https://github.com/Christian48596/amdi_ii_validation), or clone it once. Keep the repository files at the top level of that checkout. Make future edits on a branch and stage only the source, data and documentation that belong in the published version. A new result used in the manuscript should have a corresponding entry in the [figure and table index](docs/RESULTS_MAP.md).

For a source-only update, `python3 tools/generate_manifest.py` refreshes the checksum manifest. To publish revised measurements, first run `python3 tools/results_archive.py` to expand the complete current archive. Copy the specific outputs from your verified new run into their corresponding paths inside `results/`. Keep its directory structure and update the figure and table index for any newly published files. Then rebuild the archive and manifest, and run the checks.

```bash
python3 tools/generate_manifest.py --pack-results
python3 -m pytest -q
python3 verify_release.py
git status --short
git diff --stat
```

Commit the updated `results.zip`, `MANIFEST.sha256` and any corresponding source or documentation changes to the existing repository. The expanded `results/` and new `runs/` directories stay local. The Git history identifies which source and recorded measurements were used for each version.
