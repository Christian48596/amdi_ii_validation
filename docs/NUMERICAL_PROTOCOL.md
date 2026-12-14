# Diffusion solver and learned policy

Both selectors use the same deterministic propagation parameters and transfer operators. For each of six outer steps, AMDI first propagates the accepted field on its current tree. The selector then scores legal local actions. Hierarchy enforcement resolves the proposed refinements or coarsenings, and the solver transfers coefficients to the accepted tree. The calculation ends with the sixth tree update. [Publication configuration](../configs/publication.json)

## Fixed propagation parameters

| Parameter | Value | Parameter | Value |
|---|---:|---|---:|
| alpha | 0.010 | minimum level | 2 |
| beta | 0.0002 | refinement fraction | 0.10 |
| tau | 1 × 10⁻⁷ | coarsening fraction | 0.10 |
| sigma_c | 0.12 | initial threshold | 0.012 |
| refinement decay | 0.35 | zeta | 1 × 10⁻⁶ |
| h | 0.60 | number of outer steps | 6 |

The selected policy trains at 32 × 32 pixels. Transfer studies reuse it at 64 × 64 and 128 × 128 pixels.

## Actor, critic and reward

The actor maps six local features through two 64-unit tanh layers to three action logits. Coarsening executes only when all four admissible siblings agree. The critic takes a 14-component descriptor comprising feature means, componentwise feature maxima, global occupancy and normalized time. It has two 64-unit tanh layers and one scalar output. Deployment uses the actor under masked greedy action selection. [Policy and feature code](../learned_amdi/)

| PPO parameter | Value |
|---|---:|
| Discount | 1.0 |
| GAE lambda | 0.95 |
| PPO clipping parameter | 0.10 |
| Value coefficient | 0.5 |
| Entropy coefficient | 0.02 |
| Learning rate | 5 × 10⁻⁵ |
| Epochs per update | 4 |
| Trajectories per update | 16 |
| Updates | 400 |
| Maximum gradient norm | 0.5 |

Training collects complete trajectories, computes generalized advantage estimates within each trajectory, then pools the decisions and normalizes advantages across the rollout batch. Each optimization epoch permutes the pooled steps. The principal reward weights for reference error, occupancy and switching are 1.0, 0.15 and 0.02. The accuracy–occupancy frontier varies the occupancy weight over 0.03, 0.08, 0.15, 0.25, 0.30 and 0.60. The point at 0.15 uses the selected actor.

## Accuracy and controls

Terminal reference discrepancy uses the raw adaptive field and the uniform AMDI field. Terminal occupancy is the final number of active coefficients divided by the full representation size. Reported switching is the arithmetic mean over six adaptive decisions. RMSE and SSIM compare the reconstruction clipped to [0, 1] with the clean image.

The retain-tree control keeps the threshold-initialized tree throughout. The top-*K* and fixed-threshold controls refine after the first propagation and retain thereafter. Their parameters are chosen on validation images 100–103 using noise seed 20000 + image seed. The frontier comparisons use the same four test images and noise realizations for all methods. Transfer uses the parameter values selected at 32 × 32. The prescribed-budget, replay and evolving-structure comparisons are described in the [selector protocol](SELECTOR_STUDY.md).

## Independent localization diagnostic

The VAMPyR/MRCPP calculation projects the clean analytic target with order five, precision 0.001 and maximum depth eight. Its method-specific effective levels quantify where the independent projection is locally finer. The Haar depth and VAMPyR effective level have distinct numerical definitions. The regional measurements are in `results/validation/vampyr_localization.csv` inside [results.zip](../results.zip).
