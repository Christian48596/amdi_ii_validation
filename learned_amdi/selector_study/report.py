"""Paired, image-level analysis of the AMDI selector study."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.patches import FancyBboxPatch

SUITES = ("holdout", "evolving", "bsds500", "mona_lisa")
RANK = ("rank_haar", "rank_residual", "rank_ppo")
MATCHED_METHODS = {
    "matched": set(RANK), "replay": {"ppo", "rank_haar", "rank_residual"},
    "terminal_match": {"ppo", "ppo_first_terminal"},
}
LABEL = {
    "rank_haar": "Observed Haar detail", "rank_residual": "Residual detail",
    "rank_ppo": "PPO ranking", "retain": "Initial tree",
    "deterministic": "Deterministic AMDI", "topk": "Top-K detail",
    "threshold": "Threshold", "ppo": "Full PPO",
    "ppo_first": "First-decision PPO", "ppo_first_terminal": "First-decision PPO at terminal budget",
    "residual": "Residual (validation return)", "residual_occ": "Residual (validation occupancy)",
    "uniform": "Uniform AMDI",
}
CASE = ["suite", "n", "case_id", "noise_seed"]
STRATUM = ["suite", "n", "comparison", "budget_fraction"]
METRICS = ["reference_error", "rmse", "ssim", "occupancy", "propagated_dofs"]
STEP_METRICS = ["reference_error", "rmse", "ssim", "occupancy", "active_before",
                "active_after", "executed_refine", "executed_coarsen_groups", "switching"]


def _read(path, required):
    if not path.is_file():
        raise FileNotFoundError(f"Missing study output: {path}")
    frame = pd.read_csv(path, dtype={"case_id": str}, keep_default_na=True)
    missing = set(required).difference(frame.columns)
    if missing or frame.empty:
        raise ValueError(f"{path}: missing columns {sorted(missing)} or empty table")
    if "budget_fraction" in frame:
        # Native deployments have no prescribed growth budget.
        frame["budget_fraction"] = frame["budget_fraction"].fillna(-1.0)
    if "case_id" in frame:
        # All current case IDs identify an individual source image. Use explicit
        # source ID, when available, for repeats with different noise seeds.
        ids = frame["image_id"] if "image_id" in frame else frame["image_seed"]
        frame["image_key"] = ids.astype("string").fillna(frame["case_id"])
    return frame


def _unique(frame, cols, name):
    if frame.duplicated(cols).any():
        row = frame.loc[frame.duplicated(cols), cols].iloc[0].to_dict()
        raise ValueError(f"Duplicate {name} record: {row}")


def _finite(frame, cols, label):
    if not np.isfinite(frame[cols].to_numpy(dtype=float)).all():
        raise ValueError(f"Missing or nonfinite {label} in {cols}")


def _matched_audit(terminal, steps, n_steps):
    """Audit executed paths under the budget contract declared for each comparison."""
    keys = CASE + ["comparison", "budget_fraction"]
    rank = terminal.loc[terminal.comparison.isin(MATCHED_METHODS)]
    step_rank = steps.loc[steps.comparison.isin(MATCHED_METHODS)]
    raw_steps = {key: group for key, group in step_rank.groupby(keys, sort=False)}
    rows = []
    for key, group in rank.groupby(keys, sort=True):
        profiles = []
        issues = []
        current_steps = raw_steps.get(key)
        comparison = key[-2]
        terminal_only = comparison == "terminal_match"
        expected = MATCHED_METHODS[comparison]
        if "exclusion_reason" in group:
            issues.extend(sorted(set(group.exclusion_reason.dropna().astype(str)) - {""}))
        if set(group.method) != expected:
            issues.append("missing or unexpected selector")
        for row in group.itertuples(index=False):
            if current_steps is None:
                issues.append(f"{row.method}: no steps")
                continue
            path = current_steps.loc[current_steps.method.eq(row.method)].sort_values("step")
            if path.empty:
                issues.append(f"{row.method}: no steps")
                continue
            if path[["active_before", "active_after"]].isna().any().any():
                issues.append(f"{row.method}: missing step counts")
                continue
            before = tuple(path.active_before)
            after = tuple(path.active_after)
            target = tuple(path.budget_target)
            indexes = tuple(path.step)
            if indexes != tuple(range(1, n_steps + 1)):
                issues.append(f"{row.method}: incomplete decision sequence")
            if before[1:] != after[:-1]:
                issues.append(f"{row.method}: inconsistent successive trees")
            if str(row.budget_matched).lower() not in {"true", "1", "1.0"}:
                issues.append(f"{row.method}: declared ineligible")
            if terminal_only:
                if after[-1] != row.terminal_target:
                    issues.append(f"{row.method}: terminal target missed")
                if row.method == "ppo_first_terminal":
                    later = path.loc[path.step.gt(1), ["executed_refine", "executed_coarsen_groups"]]
                    if len(set(after)) != 1 or not later.eq(0).all().all():
                        issues.append(f"{row.method}: tree changed after first decision")
                profiles.append((before[0], after[-1]))
            elif after != target:
                issues.append(f"{row.method}: target missed")
            if sum(before) != row.propagated_dofs or after[-1] != row.n_active:
                issues.append(f"{row.method}: terminal/trajectory cost conflict")
            if not terminal_only:
                profiles.append((indexes, before, after, target))
        if len(set(profiles)) > 1:
            issues.append("different initial or terminal counts" if terminal_only
                          else "different solve sizes or budget schedules")
        rows.append({
            **dict(zip(keys, key)), "matched_all": not issues,
            "methods_present": len(group), "reason": " | ".join(issues),
            "min_terminal_dofs": group.n_active.min(), "max_terminal_dofs": group.n_active.max(),
            "min_propagated_dofs": group.propagated_dofs.min(),
            "max_propagated_dofs": group.propagated_dofs.max(),
        })
    return pd.DataFrame(rows, columns=keys + ["matched_all", "methods_present", "reason",
                        "min_terminal_dofs", "max_terminal_dofs", "min_propagated_dofs",
                        "max_propagated_dofs"])


def _usable(frame, audit):
    native = frame.loc[frame.comparison.eq("native")]
    if audit.empty:
        return native
    keys = CASE + ["comparison", "budget_fraction"]
    valid = audit.loc[audit.matched_all, keys]
    matched = frame.loc[frame.comparison.isin(MATCHED_METHODS)].merge(valid, on=keys, validate="many_to_one")
    return pd.concat([native, matched], ignore_index=True)


def _means(frame, keys, metrics):
    """Equal weight per source image even when images have several noise realizations."""
    per_image = frame.groupby(keys + ["image_key"], as_index=False, dropna=False)[metrics].mean()
    result = per_image.groupby(keys, as_index=False, dropna=False)[metrics].mean()
    counts = per_image.groupby(keys, as_index=False, dropna=False).size().rename(columns={"size": "n_images"})
    return result.merge(counts, on=keys)


def _interval(differences, samples, seed, group_name):
    if len(differences) < 2:
        return np.nan, np.nan
    # The recorded bootstrap hashed native Python group values. Pandas can
    # supply NumPy scalars whose repr changed in NumPy 2.
    keys, comparator = group_name
    keys = tuple(value.item() if isinstance(value, np.generic) else value for value in keys)
    group_name = (keys, str(comparator))
    digest = hashlib.sha256(f"{seed}|{group_name}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    indices = rng.integers(0, len(differences), (samples, len(differences)))
    return np.quantile(differences[indices].mean(axis=1), [.025, .975])


def _pairs(frame, samples, seed, *, metrics=METRICS, include_steps=False):
    rows = []
    strata = STRATUM + (["step"] if include_steps else [])
    for key, group in frame.groupby(strata):
        focal = "rank_ppo" if key[2] == "matched" else "ppo"
        pair_keys = ["case_id", "noise_seed", "image_key"]
        if focal not in set(group.method):
            raise ValueError(f"{key}: missing focal selector {focal}")
        focal_rows = group.loc[group.method.eq(focal), pair_keys + metrics]
        for comparator, other in group.loc[~group.method.isin([focal, "uniform"])].groupby("method"):
            pair = focal_rows.merge(other[pair_keys + metrics], on=pair_keys, suffixes=("_f", "_c"),
                                   validate="one_to_one")
            for metric in metrics:
                delta = pair[f"{metric}_f"] - pair[f"{metric}_c"]
                images = delta.groupby(pair.image_key).mean()
                values = images.to_numpy(dtype=float)
                lo, hi = _interval(values, samples, seed, (key, comparator)) if len(values) else (np.nan, np.nan)
                rows.append({
                    **dict(zip(strata, key)), "focal": focal, "comparator": comparator,
                    "metric": metric, "n_paired_images": len(images), "n_paired_runs": len(pair),
                    "n_focal_runs": len(focal_rows), "n_comparator_runs": len(other),
                    "mean_difference": values.mean() if len(values) else np.nan,
                    "ci_low": lo, "ci_high": hi,
                    "images_lower": int((values < 0).sum()), "images_higher": int((values > 0).sum()),
                    "images_equal": int((values == 0).sum()),
                })
    return pd.DataFrame(rows)


def _save_table(frame, path):
    frame = frame.copy()
    if "budget_fraction" in frame:
        frame.loc[frame.budget_fraction.eq(-1), "budget_fraction"] = np.nan
    frame.to_csv(path, index=False, float_format="%.12g")


def _letter(ax, i, *, inside=False):
    ax.text(.02 if inside else -.17, .98 if inside else 1.03, f"({chr(97 + i)})",
            transform=ax.transAxes, ha="left", va="top" if inside else "bottom",
            weight="bold", bbox=dict(facecolor="white", edgecolor="none", alpha=.86,
                                     pad=1.7) if inside else None)


def _write_figure(fig, path):
    fig.savefig(path, bbox_inches="tight", metadata={"Creator": "Learned AMDI"})
    plt.close(fig)


def _workflow_plot(out):
    fig, (loop, training) = plt.subplots(2, 1, figsize=(8.4, 3.55), layout="constrained")
    for i, ax in enumerate((loop, training)):
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.set_axis_off()
        ax.text(.005, .97, f"({chr(97+i)})", weight="bold", va="top")

    def box(ax, x, y, width, height, label, color):
        ax.add_patch(FancyBboxPatch((x-width/2, y-height/2), width, height,
                                    boxstyle="round,pad=0.004,rounding_size=0.016",
                                    facecolor=color, edgecolor="#465460", linewidth=.8))
        ax.text(x, y, label, ha="center", va="center", fontsize=9)

    def arrow(ax, start, end):
        ax.annotate("", xy=end, xytext=start, arrowprops={
            "arrowstyle": "-|>", "linewidth": 1, "color": "#465460", "shrinkA": 0, "shrinkB": 0,
        })

    gray, blue, tan = "#eef1f3", "#d9eaf6", "#f4e7cb"
    for x, label, color in [
        (.17, "Propagate on the\ncurrent AMDI tree", gray),
        (.50, "Select masked local actions\nfrom the propagated field", blue),
        (.83, "Enforce the hierarchy\nand transfer coefficients", gray),
    ]:
        box(loop, x, .62, .27, .34, label, color)
    arrow(loop, (.311, .62), (.36, .62))
    arrow(loop, (.641, .62), (.69, .62))
    loop.plot([.83, .83, .17, .17], [.44, .15, .15, .25], color="#465460", lw=1)
    arrow(loop, (.17, .25), (.17, .44))
    loop.text(.50, .20, "Accepted tree and field for the next diffusion step",
              ha="center", va="bottom", fontsize=8)

    box(training, .125, .70, .185, .24, "Uniform trajectory", gray)
    box(training, .125, .28, .185, .24, "Adaptive trajectory", gray)
    box(training, .38, .49, .21, .33, "Trajectory reward", tan)
    box(training, .65, .49, .215, .33, "PPO actor and critic\ntraining", tan)
    box(training, .90, .49, .17, .33, "Frozen actor\nat deployment", blue)
    arrow(training, (.222, .70), (.27, .55))
    arrow(training, (.222, .28), (.27, .43))
    arrow(training, (.49, .49), (.538, .49))
    arrow(training, (.762, .49), (.81, .49))
    training.text(.38, .10, "Reference discrepancy · occupancy · switching",
                  ha="center", va="top", fontsize=8)
    _write_figure(fig, out / "selector_workflow.pdf")


def _tree_sequence(panel_dir, out):
    files = sorted(panel_dir.glob("*.npz"))
    if len(files) != 1:
        raise ValueError(f"Expected one archived evolving example in {panel_dir}, found {len(files)}")
    source = files[0]
    decisions = np.array([1, 2, 6])
    with np.load(source, allow_pickle=False) as z:
        fields = z["uniform_steps"][decisions]  # The uniform trajectory includes step zero.
        threshold = z["threshold_levels_steps"][decisions - 1]
        ppo = z["ppo_levels_steps"][decisions - 1]
    if fields.shape != threshold.shape or threshold.shape != ppo.shape:
        raise ValueError(f"Inconsistent uniform-field and tree-depth grids in {source}")
    count, h, w = fields.shape
    blocks = fields.reshape(count, h//2, 2, w//2, 2)
    detail = np.sqrt(np.mean((blocks - blocks.mean(axis=(2, 4), keepdims=True))**2, axis=(2, 4)))
    depths = np.arange(int(min(threshold.min(), ppo.min())), int(max(threshold.max(), ppo.max()))+1)
    tree_cmap = plt.get_cmap("viridis", len(depths))
    tree_norm = BoundaryNorm(np.r_[depths-.5, depths[-1]+.5], len(depths))
    rows = (
        ("Uniform field", fields, dict(cmap="gray", vmin=0, vmax=1)),
        ("Finest Haar detail", detail, dict(cmap="magma", vmin=0, vmax=float(detail.max()) or 1.)),
        ("Threshold tree", threshold, dict(cmap=tree_cmap, norm=tree_norm)),
        ("PPO tree", ppo, dict(cmap=tree_cmap, norm=tree_norm)),
    )
    fig = plt.figure(figsize=(6.15, 6.95), layout="constrained")
    grid = fig.add_gridspec(4, 4, width_ratios=[1, 1, 1, .065])
    artists = []
    for r, (name, arrays, style) in enumerate(rows):
        for c, step in enumerate(decisions):
            ax = fig.add_subplot(grid[r, c])
            artist = ax.imshow(arrays[c], interpolation="nearest", **style)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if c == 0:
                ax.set_ylabel(name, fontsize=9)
            if r == 0:
                ax.xaxis.set_label_position("top")
                ax.set_xlabel(f"Decision {step}", labelpad=5)
            _letter(ax, 3*r+c, inside=True)
        artists.append(artist)
    fig.colorbar(artists[0], cax=fig.add_subplot(grid[0, 3]), label="Intensity", ticks=[0, .5, 1])
    fig.colorbar(artists[1], cax=fig.add_subplot(grid[1, 3]), label="Block RMS")
    fig.colorbar(artists[2], cax=fig.add_subplot(grid[2:, 3]), label="Tree level", ticks=depths)
    _write_figure(fig, out / "evolving_tree_sequence.pdf")
    return f"evolving/panels/{source.name}"


def _budget_plot(table, out):
    subset = table.loc[table.comparison.eq("matched")]
    for (suite, n), group in subset.groupby(["suite", "n"]):
        fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), layout="constrained")
        for i, (ax, metric, label) in enumerate(zip(axes, ["reference_error", "rmse"],
                                                     ["Uniform-reference error", "Clean-image RMSE"])):
            for method, style in zip(RANK, ["o-", "s--", "^-."]):
                data = group.loc[group.method.eq(method)].sort_values("budget_fraction")
                if not data.empty:
                    ax.plot(100 * data.budget_fraction, data[metric], style,
                            markersize=4, label=LABEL[method])
            ax.set(xlabel="Allowed growth over initial tree (%)", ylabel=label)
            _letter(ax, i)
        axes[0].legend(fontsize=8, frameon=False)
        _write_figure(fig, out / f"{suite}_{n}_matched_budgets.pdf")


def _photo_plot(pairs, out):
    if pairs.empty:
        return
    subset = pairs.loc[pairs.suite.eq("bsds500") & pairs.comparison.eq("native")]
    for n, group in subset.groupby("n"):
        residual_method = "residual_occ" if "residual_occ" in set(group.comparator) else "residual"
        compare = [s for s in ("retain", "deterministic", "topk", "threshold", residual_method, "ppo_first")
                   if s in set(group.comparator)]
        if not compare:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.4), sharey=True, layout="constrained")
        for i, (ax, metric, label) in enumerate(zip(axes, ["reference_error", "rmse", "ssim"],
                                                     ["Δ reference error", "Δ RMSE", "Δ SSIM"])):
            data = group.loc[group.metric.eq(metric)].set_index("comparator").reindex(compare)
            pos = np.arange(len(data))
            ax.axvline(0, color=".55", lw=.9)
            ax.hlines(pos, data.ci_low, data.ci_high, color="#335b7c")
            ax.plot(data.mean_difference, pos, "o", color="#16446a", ms=4)
            ax.set(xlabel=label, yticks=pos, yticklabels=[LABEL[s] for s in compare])
            ax.ticklabel_format(axis="x", style="sci", scilimits=(-2, 2))
            _letter(ax, i)
        _write_figure(fig, out / f"bsds500_{n}_paired_differences.pdf")


def _evolution_plot(steps, uniform, out):
    temporal = steps.loc[steps.suite.eq("evolving") & steps.comparison.eq("native")]
    for n, group in temporal.groupby("n"):
        fig, axes = plt.subplots(2, 2, figsize=(7.8, 6.1), layout="constrained")
        ax = axes.flat[0]
        for region, curve in uniform.loc[uniform.n.eq(n)].groupby("region"):
            curve = curve.sort_values("step")
            ax.plot(curve.step, curve.relative_to_initial, marker=".", label=region.replace("_", " "))
        ax.set(xlabel="Uniform diffusion step", ylabel="Detail energy / initial energy")
        ax.legend(fontsize=8, frameon=False)
        _letter(ax, 0)
        residual_method = "residual_occ" if "residual_occ" in set(group.method) else "residual"
        methods = ["threshold", "ppo_first", residual_method, "ppo"]
        fields = ["executed_refine", "reference_error", "rmse"]
        labels = ["Executed refinements / image", "Uniform-reference error", "Clean-image RMSE"]
        for i, (ax, field, label) in enumerate(zip(axes.flat[1:], fields, labels), start=1):
            for method, style in zip(methods, ["o:", "s--", "D-.", "^-"]):
                curve = group.loc[group.method.eq(method)].sort_values("step")
                ax.plot(curve.step, curve[field], style, ms=3, label=LABEL[method])
            ax.set(xlabel="Decision", ylabel=label)
            _letter(ax, i)
        axes.flat[1].legend(fontsize=8, frameon=False)
        _write_figure(fig, out / f"evolving_{n}_decisions.pdf")


def _painting(panel_dir, out):
    for path in sorted(panel_dir.glob("*.npz")):
        with np.load(path, allow_pickle=False) as arrays:
            keys = ("truth", "noisy", "threshold", "ppo", "threshold_levels", "ppo_levels")
            missing = set(keys) - set(arrays.files)
            if missing:
                raise ValueError(f"{path}: missing panel arrays {sorted(missing)}")
            levels = np.stack([arrays[k] for k in keys[-2:]])
            depth = np.arange(int(levels.min()), int(levels.max()) + 1)
            cm = plt.get_cmap("viridis", len(depth))
            norm = BoundaryNorm(np.r_[depth - .5, depth[-1] + .5], len(depth))
            fig, axes = plt.subplots(2, 3, figsize=(7.3, 4.8), layout="constrained")
            for i, (ax, name) in enumerate(zip(axes.flat, keys)):
                if i < 4:
                    ax.imshow(arrays[name], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
                else:
                    im = ax.imshow(arrays[name], cmap=cm, norm=norm, interpolation="nearest")
                ax.set_axis_off()
                _letter(ax, i, inside=True)
            fig.colorbar(im, ax=axes[1, 1:], ticks=depth, shrink=.75, label="Tree level")
            _write_figure(fig, out / f"mona_lisa_{path.stem}_allocation.pdf")


def _timing(frame, out):
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.6), layout="constrained")
    for method, group in frame.groupby("method"):
        group = group.sort_values("resolution")
        line, = axes[0].plot(group.resolution, group.median_s, "o-", ms=3, label=LABEL.get(method, method))
        axes[0].fill_between(group.resolution, group.q25_s, group.q75_s, color=line.get_color(), alpha=.13)
        axes[1].plot(group.resolution, group.peak_rss_mib, "o-", ms=3, color=line.get_color())
    for i, (ax, label) in enumerate(zip(axes, ("Wall time per image (s)", "Peak process RSS (MiB)"))):
        ax.set(xlabel="Image side (pixels)", ylabel=label, xticks=sorted(frame.resolution.unique()))
        _letter(ax, i)
    axes[0].legend(fontsize=7, ncol=2, frameon=False)
    _write_figure(fig, out / "deployment_time_and_memory.pdf")


def _report_text(scope, audit, has_timing, samples, seed, sequence_source):
    text = [
        "# AMDI selector study", "",
        "Each row below describes the assembled data used in this report.", "",
        "| Suite | Source images | Completed runs | Requested runs | Full cohort |",
        "|---|---:|---:|---:|---|",
    ]
    for rec in scope:
        text.append(f"| {rec['suite']} | {rec['n_images']} | {rec['completed_cases']} | "
                    f"{rec['requested_cases']} | {rec['cohort_label']} |")
    text.extend([
        "", "## Reading the results", "",
        "The terminal and trajectory tables average equally over source images within each suite "
        "and resolution. RMSE and SSIM use the uncorrupted image. Reference error uses the "
        "uniform AMDI trajectory. Results from the painting refer to one crop. "
        "The repeated residual selector is tabulated at both its validation-return setting "
        "(residual) and its validation-occupancy setting (residual_occ) when available. The "
        "occupancy-tuned rule appears in the evolving and photographic comparisons.",
        "",
        "In paired_differences.csv a difference is the PPO result minus the indicated comparator. "
        "Negative differences favor PPO for error and RMSE, and positive differences favor PPO for SSIM. "
        "Each pair uses the same image and noise realization. Differences are averaged over repetitions "
        "of each source image before the image-level mean is calculated. The pointwise 95% percentile "
        f"intervals resample images with replacement ({samples} draws, random seed {seed}). "
        "An interval is left blank when there is only one source image. Training-seed uncertainty "
        "is outside these intervals.",
        "",
        "The matched comparison ranks admissible sites under a common schedule. The requested "
        "percentage is the allowed growth over the initial tree. The replay comparison uses the "
        "native PPO tree sizes at all decisions and lets the other selectors choose locations. "
        "The budget audit checks the tree size entering every solve, the size after each decision, "
        "and the terminal and cumulative counts. Only fully matched image/seed/budget groups enter "
        "matched means and paired contrasts. Each budget is summarized for its own eligible images. "
        "Consult the per-case audit before comparing different budget levels.",
        "",
        "In terminal_match, full PPO chooses its own trajectory. The same actor ranks leaves at "
        "decision one under the terminal coefficient count realized by full PPO and then freezes "
        "that tree. This retrospective control uses the realized terminal count and includes "
        "only images for which the first decision can reach it. The audit verifies a common "
        "starting and terminal count, six executed steps in the publication configuration, "
        "and zero later changes by the frozen selector. Their cumulative propagated DOFs may "
        "differ. The corresponding paired work difference is reported alongside the quality "
        "differences. This comparison isolates the effect of allocation timing only up to "
        "the measured differences in work and selected locations.",
    ])
    if len(audit):
        for (suite, comparison), group in audit.groupby(["suite", "comparison"]):
            text.append(f"- {suite}, {comparison}: {int(group.matched_all.sum())} / {len(group)} "
                        "image/seed/budget groups passed the audit.")
    if any(x["suite"] == "mona_lisa" for x in scope):
        text.extend(["", "The painting panels show (a) clean crop, (b) noisy crop, "
                     "(c) threshold reconstruction, (d) full PPO reconstruction, (e) threshold "
                     "tree depth and (f) PPO tree depth. Both depth maps use the same scale."])
    if any(x["suite"] == "evolving" for x in scope):
        text.extend(["", "The evolving-structure panels show regional Haar detail energy along "
                     "the independently computed uniform trajectory, executed refinement counts, "
                     "reference error, and clean-image RMSE. The turnover columns report changes in the membership "
                     "of the highest-energy blocks across the union of the two regions. Regional allocation "
                     "and paired step differences are provided as separate CSV files. The relative detail energy is "
                     "normalized to the initial value within each region and image before averaging."])
    text.extend(["", "## Diagram sources", "",
                 "selector_workflow.pdf shows (a) propagation on the current tree, action selection, "
                 "and execution subject to the hierarchy before the next solve, and (b) how the "
                 "uniform trajectory enters the offline reward used in training. Deployment uses "
                 "the frozen actor in the selection stage of (a). The numerical ordering is implemented "
                 "in learned_amdi/selector_study/selectors.py; the offline sampling and optimization are "
                 "implemented in learned_amdi/runner.py and learned_amdi/training.py."])
    if sequence_source:
        text.extend(["", f"evolving_tree_sequence.pdf uses `{sequence_source}`. Columns correspond "
                     "to decisions 1, 2, and 6. Panels (a–c) show uniform_steps at those indices. "
                     "Panels (d–f) show the root mean square deviation from the local mean in each "
                     "nonoverlapping 2×2 block of the same uniform fields. The value equals the root "
                     "sum of squared orthonormal Haar detail coefficients divided by two. Panels "
                     "(g–i) and (j–l) show the executed threshold_levels_steps and ppo_levels_steps "
                     "at zero-based indices 0, 1, and 5, respectively. These maps share a depth scale. "
                     "The spatial example illustrates one trajectory; the CSV summaries aggregate the cohort."])
    if has_timing:
        text.extend(["", "The runtime curve uses the median across per-image repeat medians. "
                     "Its shaded range spans the 25th and 75th percentiles across images. Peak resident "
                     "memory is the lifetime high-water mark for the fresh method/resolution worker. "
                     "Refer to timing/timing_environment.json and timing/timing_runs.csv for "
                     "environment details and individual measurements."])
    return "\n".join(text) + "\n"


def build_report(output_root, *, report_dir=None, bootstrap_samples=2000, seed=762031):
    """Read completed suite tables, write the report and return its provenance.

    The default destination is the run's report directory. Supply report_dir
    to regenerate the tables and figures without modifying the saved run.
    """
    if bootstrap_samples < 2:
        raise ValueError("bootstrap_samples must be at least two")
    root = Path(output_root)
    plan_path = root / "run_plan.json"
    plan = json.loads(plan_path.read_text()) if plan_path.exists() else {}
    n_steps = int(plan.get("applied_updates", 6))
    if n_steps < 1:
        raise ValueError(f"{plan_path}: invalid number of diffusion steps")
    terminals, paths, regions, scope = [], [], [], []
    for suite in SUITES:
        suite_dir = root / suite
        if not (suite_dir / "terminal.csv").exists():
            if (suite_dir / "status.json").is_file():
                raise FileNotFoundError(f"{suite}: status exists without terminal.csv")
            continue
        common = CASE + ["image_seed", "method", "comparison", "budget_fraction"]
        terminal = _read(suite_dir / "terminal.csv", common + METRICS + ["budget_matched", "n_active"])
        steps = _read(suite_dir / "steps.csv", common + STEP_METRICS + ["step", "budget_target"])
        if set(terminal.suite) != {suite} or set(steps.suite) != {suite}:
            raise ValueError(f"Inconsistent suite name in {suite_dir}")
        if not set(terminal.comparison) <= {"native", *MATCHED_METHODS}:
            raise ValueError(f"Unexpected comparison in {suite_dir}")
        _unique(terminal, CASE + ["comparison", "budget_fraction", "method"], "terminal")
        _unique(steps, CASE + ["comparison", "budget_fraction", "method", "step"], "step")
        native = terminal.loc[terminal.comparison.eq("native")]
        if native.empty:
            raise ValueError(f"{suite}: no native deployments")
        expected = {"retain", "deterministic", "topk", "threshold", "ppo", "ppo_first", "residual", "uniform"}
        if native.method.eq("residual_occ").any():
            expected.add("residual_occ")
        for name, group in native.groupby(CASE):
            if set(group.method) != expected:
                raise ValueError(f"{name}: incomplete native comparison; got {sorted(set(group.method))}")
        native_steps = steps.loc[steps.comparison.eq("native")].sort_values("step")
        needed = tuple(range(1, n_steps + 1))
        routes = native_steps.groupby(CASE + ["method"])["step"].agg(tuple)
        if len(routes) != len(native) or any(route != needed for route in routes):
            raise ValueError(f"{suite}: incomplete native trajectories; expected steps {needed}")
        count = int(native[CASE].drop_duplicates().shape[0])
        status_path = suite_dir / "status.json"
        status = json.loads(status_path.read_text()) if status_path.exists() else {}
        if status and count != status.get("completed_cases", count):
            raise ValueError(f"{suite}: case count disagrees with {status_path}")
        scope.append({
            "suite": suite, "n_images": int(native.image_key.nunique()),
            "completed_cases": count, "requested_cases": status.get("requested_cases", "unspecified"),
            "expected_full_cases": status.get("expected_full_cases"),
            "cohort_label": ("yes" if status.get("full_cohort") else
                             "subset" if status else "unspecified"),
        })
        terminals.append(terminal)
        paths.append(steps)
        if suite == "evolving":
            detail = _read(suite_dir / "reference_evolution.csv", CASE + ["image_seed", "step",
                           "region", "detail_energy", "relative_to_initial"])
            _unique(detail, CASE + ["region", "step"], "regional reference")
            regions.append(detail)
    timing_path = root / "timing" / "timing_summary.csv"
    if not terminals and not timing_path.is_file():
        raise FileNotFoundError(f"No assembled suite or timing outputs under {root}")
    out = Path(report_dir) if report_dir is not None else root / "report"
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".report-", dir=out) as tmp:
        work = Path(tmp)
        audit = pd.DataFrame()
        sequence_source = None
        with plt.rc_context({"font.size": 9, "axes.spines.right": False, "axes.spines.top": False,
                             "pdf.fonttype": 42, "savefig.facecolor": "white"}):
            _workflow_plot(work)
            if terminals:
                terminal = pd.concat(terminals, ignore_index=True)
                steps = pd.concat(paths, ignore_index=True)
                audit = _matched_audit(terminal, steps, n_steps)
                _save_table(audit, work / "budget_audit.csv")
                data = _usable(terminal, audit)
                usable_steps = _usable(steps, audit)
                _finite(data, METRICS, "eligible terminal outcome")
                _finite(usable_steps, STEP_METRICS, "eligible trajectory outcome")
                summary_metrics = METRICS + ["n_active"]
                for metric in ("trajectory_return", "mean_switching", "late_refinements", "late_coarsen_groups"):
                    if metric in data:
                        summary_metrics.append(metric)
                terminal_means = _means(data, STRATUM + ["method"], summary_metrics)
                step_means = _means(usable_steps, STRATUM + ["method", "step"], STEP_METRICS)
                pair_metrics = METRICS + (["trajectory_return"] if "trajectory_return" in data else [])
                pairs = _pairs(data, bootstrap_samples, seed, metrics=pair_metrics)
                _save_table(terminal_means, work / "terminal_means.csv")
                _save_table(step_means, work / "trajectory_means.csv")
                _save_table(pairs, work / "paired_differences.csv")
                _budget_plot(terminal_means, work)
                _photo_plot(pairs, work)
                if regions:
                    evolving = usable_steps.loc[usable_steps.suite.eq("evolving")
                                                & usable_steps.comparison.eq("native")]
                    focus = evolving.loc[evolving.method.isin(["ppo", "ppo_first", "residual", "residual_occ", "threshold"])]
                    temporal = _pairs(focus, bootstrap_samples, seed, metrics=["reference_error", "rmse", "ssim"],
                                      include_steps=True)
                    _save_table(temporal, work / "evolving_step_differences.csv")
                    local = [k for k in evolving if k.startswith(("reference_rmse_", "mean_level_"))]
                    if local:
                        local_means = _means(evolving.loc[~evolving.method.eq("uniform")],
                                             ["suite", "n", "method", "step"], local)
                        _save_table(local_means, work / "evolving_regional_allocation.csv")
                    reference = pd.concat(regions)
                    fields = ["detail_energy", "relative_to_initial"]
                    fields += [k for k in ("top_block_turnover_from_initial",
                                           "top_block_turnover_from_previous") if k in reference]
                    regional = _means(reference, ["suite", "n", "region", "step"], fields)
                    _save_table(regional, work / "uniform_regional_detail.csv")
                    _evolution_plot(step_means, regional, work)
                    sequence_source = _tree_sequence(root / "evolving" / "panels", work)
                if any(x["suite"] == "mona_lisa" for x in scope):
                    panel_dir = root / "mona_lisa" / "panels"
                    if not any(panel_dir.glob("*.npz")):
                        raise FileNotFoundError(f"Missing Mona Lisa panel arrays in {panel_dir}")
                    _painting(panel_dir, work)
            if timing_path.is_file():
                timing = _read(timing_path, ["method", "resolution", "median_s", "q25_s", "q75_s",
                                             "peak_rss_mib", "n_images", "n_runs"])
                _unique(timing, ["method", "resolution"], "timing")
                _finite(timing, ["median_s", "q25_s", "q75_s", "peak_rss_mib"], "timing result")
                _timing(timing, work)
        (work / "README.md").write_text(_report_text(scope, audit, timing_path.is_file(),
                                                     bootstrap_samples, seed, sequence_source), encoding="utf-8")
        files = sorted(p.name for p in work.iterdir()) + ["report.json"]
        metadata = {"suites": scope, "paired_bootstrap_samples": bootstrap_samples,
                    "paired_bootstrap_seed": seed, "timing_present": timing_path.is_file(), "files": files,
                    "evolving_tree_sequence_source": sequence_source}
        (work / "report.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        previous = out / "report.json"
        old_files = json.loads(previous.read_text()).get("files", []) if previous.exists() else []
        for name in files:
            os.replace(work / name, out / name)
        for name in set(old_files) - set(files):
            if Path(name).name == name:
                (out / name).unlink(missing_ok=True)
    return metadata
