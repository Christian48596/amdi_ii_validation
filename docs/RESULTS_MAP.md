# Manuscript figures and tables

The PDFs used in the manuscript are under `results/manuscript_figures/` in [results.zip](../results.zip). The first table lists the filenames in that directory. To inspect them locally, run `python3 tools/results_archive.py`. To produce the figure set from the recorded data, run `bash run_all.sh figures` from the repository root and open `runs/figures/`.

| Figure | Contents | PDF filename |
|---|---|---|
| 1 | Propagation, tree selection and offline training | `selector_workflow.pdf` |
| 2 | Four-region image and final tree maps | `Fig_four_region_reconstruction_and_refinement.pdf` |
| 3 | Nine-case trajectory, accepted actions and energy | `Fig_section5_action_energy_audit.pdf` |
| 4 | Accuracy–occupancy frontiers on four common inputs | `Fig_section5_matched_frontiers.pdf` |
| 5 | Frozen-policy transfer to finer resolutions | `Fig_resolution_transfer.pdf` |
| 6 | Training-seed sensitivity and reward ablation | `Fig_robustness_ablation.pdf` |
| 7 | Regional localization on the four-region target | `Fig_vampyr_localization.pdf` |
| 8 | Photographic errors at three prescribed growth budgets | `bsds500_128_matched_budgets.pdf` |
| 9 | Reconstructions and tree depths on the painting crop | `mona_lisa_mona_lisa_allocation.pdf` |
| 10 | Phantom 8100 after decisions 1, 2 and 6 | `evolving_tree_sequence.pdf` |

Figure 2 uses the saved 32 × 32 clean and observed images, the deterministic and learned reconstructions before display clipping, and the two leaf-depth maps. These arrays were recomputed with the distributed checkpoint, six propagation steps, and noise seed 137. Each of the six displayed grids matches the original run at every cell. The arrays are stored in `results/figure_assets/four_region_fields.npz`.

| Table | Calculation | Inputs or recorded measurements |
|---|---|---|
| 1 | Notation for the tree-selection problem | [Numerical protocol](NUMERICAL_PROTOCOL.md) |
| 2 | Principal training and solver settings | [Publication configuration](../configs/publication.json) |
| 3 | Nine-case holdout comparison | `results/11_section5_diagnostics/summary.csv`, `results/12_section5_controls/holdout_summary.csv` |
| 4 | Accepted actions and energies at each decision | `results/11_section5_diagnostics/action_energy_by_step.csv`, `results/11_section5_diagnostics/step_diagnostics.csv` |
| 5 | Paired differences on the holdouts | `results/12_section5_controls/holdout_paired_differences.csv` |
| 6 | Absolute active coefficients and refinements by resolution | `results/11_section5_diagnostics/summary.csv`, `results/12_section5_controls/transfer_summary.csv` |
| 7 | Reward ablation | `results/validation/reward_ablation_summary.csv` |
| 8 | Native BSDS500 terminal measures, including the noisy input | `results/selector_study/report/terminal_means.csv`, `results/selector_study/bsds500/noisy_input.csv` |
| 9 | Paired photographic errors under equal tree sizes | `results/selector_study/report/paired_differences.csv`, `results/selector_study/report/budget_audit.csv` |
| 10 | CPU deployment time and peak RSS | `results/selector_study/timing/timing_summary.csv`, `results/selector_study/timing/timing_runs.csv` |

For the nine-case holdout, Table 5 uses control minus learned. In Table 9 the differences are PPO minus comparator, multiplied by 10,000 for display. The two tables also use different cohorts and uncertainty summaries.

Additional records include the validation grid and frozen choices under `results/12_section5_controls/`, checkpoint-derived means under `results/publication_summary_FINAL/`, deterministic and uniform references under `results/validation/`, and phantom trajectories in `results/selector_study/evolving/reference_evolution.csv`.

The first-decision tree bounds and retrospective timing comparisons in Section 6 use the phantom record in `results/selector_study/evolving/phantom_8107_projection.json` and the photographic measurements in `results/selector_study/bsds500/photo_projection.csv`.
