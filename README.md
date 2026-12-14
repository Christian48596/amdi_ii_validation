# Learned Adaptive Multiresolution Diffusion Imaging

This repository reproduces the experiments in *Learned Adaptive Multiresolution Diffusion Imaging*. A deterministic diffusion solver advances the image on an adaptive Haar tree. After each propagation step, a learned policy or a classical indicator chooses where to refine, retain or coarsen the tree. The experiments compare reconstruction error, denoising quality and computational cost on synthetic images, BSDS500 photographs and a crop of the *Mona Lisa*.

## Check the published results

The measurements used in the manuscript are in [results.zip](results.zip). It contains the case-by-case numerical outputs, derived tables, training histories, timing records, and the ten manuscript figures. The solver, scripts, configurations, trained policy weights and image-source manifests are ordinary files in this repository.

Download the repository or clone it, open its top-level directory, and run the following with Python 3.10 or later:

```bash
python3 verify_release.py
```

This check uses only the Python standard library. It expands the archived records into a local `results/` directory, checks file integrity, and compares selected manuscript values with the saved measurements. A successful check prints **Learned AMDI release verification: PASS**. It takes no new simulations, policy training or image downloads. To open the files by hand, expand `results.zip` in the repository root. The [figure and table index](docs/RESULTS_MAP.md) gives their paths.

## Reproduce the study

From the same directory, run

```bash
bash run_all.sh all
```

This command prepares the image inputs, runs the solver checks, trains all ten distinct policies, evaluates the selectors, measures CPU time and peak memory, and produces the tables and figures in `runs/full/`. The first run requires internet access for dependencies and the external images. By default it computes a fresh VAMPyR/MRCPP localization reference. The full calculation can run with the supplied code and inputs even if the published results archive has been set aside.

To repeat the evaluation with the exact policy weights used in the manuscript, run

```bash
bash run_all.sh all --use-published-checkpoints --output runs/manuscript-replay
```

For example, compare the photographic budget results in `results/selector_study/report/paired_differences.csv` with `runs/manuscript-replay/selector_study/report/paired_differences.csv`. For a newly trained run, the corresponding path starts with `runs/full/`. Training outcomes can vary with the numerical environment, and deployment times and memory depend on the hardware.

To rebuild the report or the figures directly from the published measurements, run

```bash
bash run_all.sh report
bash run_all.sh figures
```

The commands read the archived data and write to `runs/report/` and `runs/figures/`, respectively. The release records the policies trained on an Apple M3 Max on 11–12 December 2026.

## Run individual calculations

| Command | Calculation |
|---|---|
| `bash run_all.sh --help` | List commands and individual calculations |
| `bash run_all.sh all --plan` | Print the stages and output paths without starting a calculation |
| `bash run_all.sh smoke` | Exercise the solver, checkpoint, selector and report on one synthetic case |
| `bash run_all.sh train` | Train the selected policy and the policy families for occupancy, ablation and training-seed comparisons |
| `bash run_all.sh validate --use-published-checkpoints` | Run the deterministic checks and checkpoint-based validation experiments |
| `bash run_all.sh prepare` | Obtain both external image sources, verify them and prepare the luminance crops |
| `bash run_all.sh evaluate --suites holdout evolving` | Compare selectors on the nine holdouts and twelve edge–texture phantoms |
| `bash run_all.sh evaluate --suites bsds500 mona_lisa` | Compare selectors on all photographs and the painting crop after preparation |
| `bash run_all.sh phantom-projection` | Compare phantom 8107's terminal error with the best possible fit on the actor's first tree |
| `bash run_all.sh photo-projection` | Test first-tree bounds and the timing of later refinements on photographs using the prepared BSDS500 crops |
| `bash run_all.sh benchmark` | Measure deployment time and process memory at three resolutions |
| `bash run_all.sh report` | Rebuild the selector tables and plots from the recorded case measurements |
| `bash run_all.sh figures` | Regenerate all ten manuscript figures from the archived data |

Each numerical experiment also has a direct command. For example, `bash run_all.sh transfer` evaluates the frozen selector across resolutions, and `bash run_all.sh noisy-input` scores the prepared BSDS500 observations before denoising. Append `--help` to any command for its options. The [reproducibility guide](REPRODUCIBILITY.md) lists the individual experiments and explains offline image preparation and run outputs.

## Find the data

| Location | Contents |
|---|---|
| [configs](configs/) and [checkpoints](checkpoints/) | Solver and training settings, the selected actor, and the occupancy, reward-ablation and seed families |
| [amdi](amdi/) and [learned_amdi](learned_amdi/) | Haar diffusion, tree updates, PPO training, selector comparisons and timing |
| [experiments](experiments/) | Environment, backend, training, holdout, transfer, robustness, action, control and noisy-input experiments |
| [results.zip](results.zip) | Published records, including numerical comparisons, training histories and manuscript figures |
| `results/selector_study/report/` inside the archive | Numerical tables and plots for 222 observations across four cohorts |
| [Image manifests](data/manifests/) | Source identifiers, crop coordinates and hashes for the photographs and painting |
| [Figure and table index](docs/RESULTS_MAP.md) | Exact data and figure files for each numbered manuscript item |

On 200 photographs, the learned policy made 854 of its 865 refinements at the first decision. On the 198 photographs eligible for replay at identical tree sizes, the mean reference error was 0.207915 for observed Haar detail, 0.208016 for PPO and 0.209703 for residual ranking. The report also gives clean-image RMSE and SSIM. The CPU benchmark measures time and peak memory directly. [Selector protocol](docs/SELECTOR_STUDY.md) · [Validation records](VALIDATION_STATUS.md)

## Maintain the repository

Fresh calculations go under `runs/`. To publish an updated set of measurements, first expand the current archive with `python3 tools/results_archive.py`. Copy the selected new outputs to their corresponding paths under `results/`, update the figure and table index, and run `python3 tools/generate_manifest.py --pack-results` followed by `python3 verify_release.py`. Commit the resulting `results.zip` and `MANIFEST.sha256` alongside any changed scripts or documentation. The expanded `results/` directory is ignored by Git.

The code is distributed under the [MIT License](LICENSE). The [citation metadata](CITATION.cff) identify the authors.
