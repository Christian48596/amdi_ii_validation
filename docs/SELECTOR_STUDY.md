# Tree allocation, image transfer and deployment cost

The measurement paths in this protocol refer to [results.zip](../results.zip).

The selector experiments compare *where* each rule allocates coefficients and *when* it changes the tree. A common six-step AMDI propagator advances every method. The study reports both native trajectories and comparisons where the coefficient counts are fixed in advance. Training, evaluation and timing use different information. Offline training uses a uniform reference for the reward. During deployment, the actor receives the noisy observation, the propagated field and tree features. Evaluation calculates accuracy against the uniform field and the clean image after the trajectory.

## Images

| Cohort | Observations | Preparation |
|---|---:|---|
| Validation | 4 synthetic images, 32 × 32 | Select residual quotas on seeds 100–103 |
| Holdout | 9 images, 32 × 32 | Eight random multiscale images and the four-region target |
| Edge–texture phantoms | 12 images, 64 × 64 | Seeds 8100–8111, each with a slanted edge and a separate oscillatory texture |
| BSDS500 test photographs | 200 images, 128 × 128 | Use the central luminance crop at native resolution |
| C2RMF Mona Lisa reproduction | 1 image, 128 × 128 | Crop the fixed source rectangle and resize with Lanczos interpolation |

The 222 test observations use a single fixed noisy realization per image across all methods. The clean crops, noise distribution and seed formulas are specified in the [reproducibility guide](../REPRODUCIBILITY.md). The two [source manifests](../data/manifests/) contain original dimensions, crop bounds and checksums.

## Native and matched-budget comparisons

| Comparison | What is held fixed | What changes |
|---|---|---|
| Native selection | Input, initial tree, settings and six propagations | Each method chooses its own tree |
| Prescribed growth | Entire attainable count schedule through decision 6, for growth of 25%, 50% or 100% over the initial size | Locations chosen by observed Haar detail, current residual or the frozen actor’s refine-minus-retain logit |
| Replay of native PPO | Six successive sizes observed in the native trajectory | Locations chosen independently by the Haar and residual rules |
| One decision at the terminal size | Actual terminal size achieved by PPO on each input | First-decision actor ranking allocates the entire budget at once and freezes the resulting tree |

Native methods include the fixed initial tree, the deterministic variational rule, the validation-selected observed-detail threshold and top-*K* selectors, first-decision PPO, full PPO and repeated residual marking. The residual is the local L² discrepancy between observation and propagated reconstruction. Its quota is calibrated on the four validation images with two criteria. One maximizes mean return and one matches the selected PPO validation occupancy as closely as possible. The selected quotas are 0 for return and 24 for occupancy. A tie selects the smaller quota. The observed-detail threshold and top-*K* use the published [frozen control values](../configs/selected_on_validation.json).

Each legal 2D Haar split adds three active coefficients. Prescribed growth caps the final size at full resolution, rounds down to an attainable count, distributes the quota through decision 5 and holds it at decision 6. If the tree sizes are A₀ through A₆, the six solves use A₀ through A₅. Their sum measures the cumulative number of coefficients entering propagation. Terminal occupancy uses A₆ divided by the full grid size. Two trees with identical counts may have different graph assembly costs and selector overhead.

All three prescribed budgets matched for all 222 observations. Native PPO coarsened in two photographs (BSDS500 IDs 130066 and 296058), five phantoms and five holdouts. The refinement-only replay therefore covered 198 of 200 photographs, 7 of 12 phantoms, 4 of 9 holdouts and the painting. All 222 terminal-size controls reached the requested count. Each eligibility decision and its reason appears in `results/selector_study/report/budget_audit.csv`.

## Errors, uncertainty and phantom diagnostics

At each step, reference discrepancy is the relative L² error of the raw reconstruction against uniform AMDI at the same step. RMSE and unit-range SSIM compare the clipped reconstruction with the clean image. The per-image noisy-input scores provide a denoising baseline. The terminal means and noisy-input measurements are in `results/selector_study/report/terminal_means.csv` and `results/selector_study/bsds500/noisy_input.csv`.

For the matched comparisons, the code takes the within-image difference before averaging. The report gives the order of subtraction for each contrast. The pointwise 95% percentile intervals use 2,000 resamples of whole images, base seed 762031. They quantify across-image variation for the fixed actor and noise realization and are unadjusted for multiple comparisons. The single painting has descriptive measurements. The paired results are in `results/selector_study/report/paired_differences.csv`.

The phantom diagnostic uses separate fixed edge and texture regions. In each 2 × 2 block wholly inside a region, the mean squared deviation from the block mean equals one quarter of the summed squared orthonormal Haar details. Regional averages track the decrease of detail during diffusion. Turnover is calculated from the highest-energy 10% of blocks in the union of the regions. The stored trajectories also contain regional reconstruction errors and tree depths. The corresponding records are in `results/selector_study/evolving/reference_evolution.csv` and `results/selector_study/report/evolving_regional_allocation.csv`.

## Deployment time and memory

Five native selectors were timed on four synthetic transfer images at each of 32 × 32, 64 × 64 and 128 × 128. The comparison uses one warm-up followed by five measured deployments per image. Each method and resolution runs in its own process. Reported time is the median of four per-image median times. The timer starts with the noisy image in memory and includes per-image initialization, the six propagation and selection steps, and final reconstruction. Policy loading is recorded separately. The critic, reward, reference solve and quality assessment are outside the timed region.

Peak RSS is the lifetime maximum of the worker, including imports, model loading, warm-up and repetitions. Measured time and RSS depend on the machine, libraries and thread settings. The stored measurements use one thread on an Apple M3 Max. The settings and all 300 repeat-level observations are included in `results/selector_study/timing/`.

## Reading or rerunning the study

```bash
./run_all.sh report
./run_all.sh prepare
./run_all.sh evaluate --suites holdout evolving bsds500 mona_lisa
./run_all.sh benchmark
./run_all.sh report --source runs/selector_study --output runs/local_report
```

The first command rebuilds the published selector report from stored data. The remaining commands prepare inputs, generate fresh trajectories and timings, and build the corresponding local report. Run the two calculations against the same output directory before generating a complete report. `./run_all.sh figures` recreates the ten manuscript figures from archived inputs.
