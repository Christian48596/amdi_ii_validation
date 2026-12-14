# Validation records

The evidence paths below refer to files in [results.zip](results.zip). Run `python3 verify_release.py` from the repository root to expand the archive and check the published results.

| Calculation | Recorded outcome | Evidence |
|---|---|---|
| Direct and wrapped AMDI | Identical final trees and coefficient vectors for the reference comparison, with 190 active coefficients on both paths | `results/validation/deterministic_backend_regression_reference.json` |
| Within-backend protocol alignment | Zero final tree distance and relative field discrepancy 7.88 × 10⁻¹⁸, with occupancy 0.15625 on both paths | `results/validation/protocol_alignment.json` |
| Uniform trajectory | Initial state and six propagated states, all on the full 1,024-coefficient basis, with monotone energy | `results/validation/uniform_reference_check.json` |
| Nine holdouts | Deterministic AMDI executed zero refinements and four coarsened groups across 54 decisions. PPO executed 255, 9 and 6 refinements on decisions 1–3, plus seven coarsened groups on decision 2. The learned tree update increased energy in 20 of the 54 image–decision pairs. | `results/11_section5_diagnostics/action_energy_by_step.csv` |
| Photographic transfer | PPO performed 854 of 865 refinements at the first decision. Two images used native coarsening and were ineligible for refinement-only replay. | `results/selector_study/bsds500/steps.csv`, `results/selector_study/report/budget_audit.csv` |
| Common budgets | All 666 prescribed-growth comparisons matched the requested counts. With replay and terminal matching included, 1,098 of 1,110 comparisons qualified. | `results/selector_study/report/budget_audit.csv` |
| Matched-schedule reference error | On the 198 eligible photographs, mean reference discrepancy was 0.207915 for Haar, 0.208016 for PPO and 0.209703 for residual selection. | `results/selector_study/bsds500/terminal.csv` |
| Clean-image quality | Mean noisy-input RMSE and SSIM were 0.078316 and 0.551242 across all 200 photographs. Full PPO gave 0.091274 and 0.456567 at its native occupancy. | `results/selector_study/bsds500/noisy_input.csv`, `results/selector_study/report/terminal_means.csv` |
| CPU measurements | 300 timed deployments cover five selectors, three resolutions, four images and five repetitions per image on the Apple M3 Max. | `results/selector_study/timing/timing_runs.csv` |

The nine-case holdout and the photographic cohort answer different questions. The nine-case full-PPO mean terminal reference error was 0.14654 at mean occupancy 0.22428. The validation-occupancy-selected threshold gave 0.14617 at occupancy 0.22331. On the photographic cohort the native mean reference error was 0.209528 for PPO and 0.202855 for the threshold, with occupancies 1.837% and 2.079%. Reference error measures agreement with uniform AMDI. RMSE and SSIM measure agreement with the clean image after clipping the reconstruction. The corresponding means are in `results/12_section5_controls/holdout_summary.csv` and `results/selector_study/report/terminal_means.csv`.
