"""Figures of the final paper (PDF for LaTeX, PNG for Word and the poster)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import matplotlib.pyplot as plt
import numpy as np

from .baselines import fit_growth_curve, fit_rate_constant, fit_root_growth
from .data import POLYMERS

COLORS = {"PET": "#0072B2", "PS": "#D55E00", "PVC": "#009E73"}   # Okabe-Ito, colour-blind safe
MARKERS = {"PET": "o", "PS": "s", "PVC": "^"}
GREY = "#555555"
MODEL = {"baseline": "#4A4A4A", "rf": "#E69F00", "rfp": "#6A3D9A", "gp": "#56B4E9"}   # model colours
TRAIN_TINT, FORECAST_TINT = "#DCEBF7", "#FDEBD3"
BETTER_TINT, WORSE_TINT = "#E3F2E6", "#FBE4E2"
WIDTH = 6.9                                                     # text width of the paper in inches

STYLE = {
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 7.5, "pdf.fonttype": 42, "lines.linewidth": 1.4, "legend.frameon": False,
    # light panel with white grid lines and no box
    "axes.facecolor": "#F3F5F9", "axes.edgecolor": "#F3F5F9", "axes.grid": True, "axes.axisbelow": True,
    "grid.color": "white", "grid.linewidth": 1.0, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.spines.bottom": False, "xtick.major.size": 0, "ytick.major.size": 0,
    "xtick.minor.size": 0, "ytick.minor.size": 0, "xtick.color": "#333333", "ytick.color": "#333333",
    "axes.labelcolor": "#1F1F1F", "axes.titleweight": "bold",
}


def _halo(width=2.5):
    """White outline that lifts a line or label off the lines behind it."""
    return [pe.Stroke(linewidth=width, foreground="white"), pe.Normal()]


def _label(ax, letter):
    ax.text(-0.13, 1.04, f"({letter})", transform=ax.transAxes, fontweight="bold", va="bottom")


def _save(fig, out_dir, name):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ["pdf", "png"]:
        fig.savefig(out_dir / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02, dpi=300)
    plt.close(fig)


def data_overview(df, out_dir):
    """Fig. 2: decay and growth of every experiment with the reference curves (fitted to all runs)."""
    k = fit_rate_constant(df["elapsed_min"], df["ln_N_ratio"])
    a = fit_root_growth(df["elapsed_min"], df["growth_nm"])
    curve = fit_growth_curve(df["elapsed_min"], df["growth_nm"])
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.15))
    for _, run in df.groupby("experiment_id"):
        p = run["polymer"].iloc[0]
        for ax, column in [(axes[0], "normalized_N"), (axes[1], "growth_nm")]:
            ax.plot(run["elapsed_min"], run[column], color=COLORS[p], lw=1.1, alpha=0.9, marker=MARKERS[p],
                    ms=2.2, mew=0)
    t = np.linspace(0, df["elapsed_min"].max(), 200)
    decay_line, = axes[0].plot(t, np.exp(-k * t), color="black", ls="--", lw=2.0, path_effects=_halo(3.6),
                               label=r"$e^{-kt}$ (baseline)")
    axes[0].axhline(1, color=GREY, lw=0.6, ls=":")
    axes[0].set(yscale="log", xlabel="Elapsed time, $t$ (min)", ylabel=r"$N(t)/N_0$")
    axes[1].plot(curve.index, curve.to_numpy(), color="black", lw=2.0, path_effects=_halo(3.6),
                 label="Average growth (baseline)")
    axes[1].plot(t, a * np.sqrt(t), color="black", ls="--", lw=2.0, path_effects=_halo(3.6), label=r"$a\sqrt{t}$")
    axes[1].set(xlabel="Elapsed time, $t$ (min)", ylabel=r"$\bar{D}_p(t)-D_0$ (nm)")
    handles = [plt.Line2D([], [], color=COLORS[p], lw=1.4, marker=MARKERS[p], ms=3, mew=0,
                          label=f"{p} ({df.loc[df.polymer == p, 'experiment_id'].nunique()} runs)") for p in POLYMERS]
    growth_handles, growth_labels = axes[1].get_legend_handles_labels()
    for ax, letter in zip(axes, "ab"):
        _label(ax, letter)
    fig.tight_layout(w_pad=2.5, rect=(0, 0, 1, 0.88))
    fig.legend(handles=handles + [decay_line] + growth_handles, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.0),
               handlelength=2.0, columnspacing=1.2)
    _save(fig, out_dir, "fig2_data")


def trajectories(df, baseline_conc, baseline_diam, rfp_conc, rfp_diam, gp_conc, gp_diam, out_dir):
    """Fig. A1: held-out predictions for the median-error run of each polymer, ranked by the N(t)/N0 MAE of
    RF + physics (the upper of the two middle runs when a polymer has an even number of runs)."""
    from .evaluation import score_by_experiment
    per_run = score_by_experiment(rfp_conc)[0].set_index("experiment_id")["MAE"]
    chosen = []
    for p in POLYMERS:
        sub = per_run[[e.startswith(p + "_") for e in per_run.index]].sort_values()
        chosen.append(sub.index[len(sub) // 2])
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.8), sharex="col")
    for j, exp_id in enumerate(chosen):
        p = exp_id.split("_")[0]
        run = df[df["experiment_id"] == exp_id]
        for i, (base, rfp, gp, measured, ylabel) in enumerate([
                (baseline_conc, rfp_conc, gp_conc, "normalized_N", r"$N(t)/N_0$"),
                (baseline_diam, rfp_diam, gp_diam, "number_weighted_mean_Dp_nm", r"$\bar{D}_p$ (nm)")]):
            ax = axes[i, j]
            g = gp[gp["experiment_id"] == exp_id].sort_values("elapsed_min")
            ax.fill_between(g["elapsed_min"], g["lower"], g["upper"], color=MODEL["gp"], alpha=0.28, lw=0,
                            label="GP + physics, 95% interval")
            ax.plot(g["elapsed_min"], g["predicted"], color=MODEL["gp"], lw=1.5, label="GP + physics")
            b = base[base["experiment_id"] == exp_id].sort_values("elapsed_min")
            ax.plot(b["elapsed_min"], b["predicted"], color=MODEL["baseline"], ls="--", lw=1.5, label="Baseline")
            r = rfp[rfp["experiment_id"] == exp_id].sort_values("elapsed_min")
            ax.plot(r["elapsed_min"], r["predicted"], color=MODEL["rfp"], lw=2.0, path_effects=_halo(3.4),
                    label="RF + physics")
            ax.plot(run["elapsed_min"], run[measured], MARKERS[p], color=COLORS[p], ms=4.2, mec="white", mew=0.6,
                    ls="none", label="Measured", zorder=5)
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == 1:
                ax.set_xlabel("Elapsed time, $t$ (min)")
            else:
                parts = exp_id.split("_")
                flow = [s for s in parts if "mLmin" in s][0].replace("mLmin", " mL/min")
                ax.set_title(f"{p}, {parts[1].replace('wt', ' wt%')}, {flow}", color=COLORS[p])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    order = [4, 2, 3, 1, 0]
    fig.tight_layout(h_pad=0.6, w_pad=1.2, rect=(0, 0, 1, 0.93))
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper center", ncol=5,
               bbox_to_anchor=(0.5, 1.0), handlelength=1.8, columnspacing=1.4)
    _save(fig, out_dir, "figA1_trajectories")


def stress_example(df, stress, out_dir, cutoff=20):
    """Fig. 3: stress test on the longest experiment."""
    example = df.groupby("experiment_id")["elapsed_min"].max().idxmax()      # the longest run
    run = df[df["experiment_id"] == example]
    t_end = run["elapsed_min"].max() + 0.75
    styles = {"Physics baseline": dict(color=MODEL["baseline"], ls="--", lw=1.6, label="Baseline"),
              "Random forest": dict(color=MODEL["rf"], lw=2.2, label="Random forest", path_effects=_halo(3.6)),
              "Random forest + physics": dict(color=MODEL["rfp"], lw=2.2, label="RF + physics",
                                              path_effects=_halo(3.6))}
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.1))
    for ax, quantity, measured, ylabel in [(axes[0], "N/N0", "normalized_N", r"$N(t)/N_0$"),
                                           (axes[1], "Dp (nm)", "number_weighted_mean_Dp_nm", r"$\bar{D}_p$ (nm)")]:
        ax.axvspan(0, cutoff, color=TRAIN_TINT, lw=0, zorder=0)
        ax.axvspan(cutoff, t_end, color=FORECAST_TINT, lw=0, zorder=0)
        ax.axvline(cutoff, color="#8A94A6", lw=0.8, ls=":")
        y, va = 0.97, "top"
        for x, text, color in [(cutoff / 2, "training", "#2C5D8A"), ((cutoff + t_end) / 2, "extrapolation", "#A35F00")]:
            ax.text(x, y, text, transform=ax.get_xaxis_transform(), ha="center", va=va, style="italic",
                    fontsize=plt.rcParams["legend.fontsize"], color=color)
        ax.plot(run["elapsed_min"], run[measured], "o", color=COLORS["PET"], ms=4.2, mec="white", mew=0.6,
                label="Measured", zorder=5)
        for model, style in styles.items():
            s = stress[(stress["model"] == model) & (stress["quantity"] == quantity)
                       & (stress["experiment_id"] == example)].sort_values("elapsed_min")
            ax.plot(s["elapsed_min"], s["predicted"], **style)
        ax.set(xlabel="Elapsed time, $t$ (min)", ylabel=ylabel, xlim=(0, t_end))
        ax.grid(axis="x", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    for ax, letter in zip(axes, "ab"):
        _label(ax, letter)
    fig.tight_layout(w_pad=2.5, rect=(0, 0, 1, 0.88))
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), handlelength=2.0,
               columnspacing=1.6)
    _save(fig, out_dir, "fig3_stress_test")


def paired_differences(per_run_tables, versus_baseline, out_dir):
    """Fig. A2: change in MAE against the baseline for every experiment, with wins and Wilcoxon p."""
    models = ["Ridge regression", "Random forest", "Random forest + physics", "Gaussian process + physics"]
    short = dict(zip(models, ["Ridge", "RF", "RF + physics", "GP + physics"]))
    rng = np.random.default_rng(1)                       # jitter only
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.3))
    for ax, (quantity, tables), xlabel, letter in zip(
            axes, per_run_tables.items(), [r"$\Delta$MAE in $N(t)/N_0$", r"$\Delta$MAE in $\bar{D}_p$ (nm)"], "ab"):
        base = tables["Physics baseline"].set_index("experiment_id")["MAE"]
        diffs = {m: tables[m].set_index("experiment_id")["MAE"].reindex(base.index) - base for m in models}
        limit = 1.08 * max(d.abs().max() for d in diffs.values())
        ax.axvspan(-limit, 0, color=BETTER_TINT, lw=0, zorder=0)
        ax.axvspan(0, limit, color=WORSE_TINT, lw=0, zorder=0)
        for x, text, color, ha in [(-0.97 * limit, "better", "#2E7D32", "left"), (0.97 * limit, "worse", "#C62828", "right")]:
            ax.text(x, -0.62, text, ha=ha, va="bottom", style="italic", color=color,
                    fontsize=plt.rcParams["legend.fontsize"])
        for row, model in enumerate(models):
            diff = diffs[model]
            for p in POLYMERS:
                mask = [e.startswith(p + "_") for e in diff.index]
                ax.scatter(diff[mask], row + rng.uniform(-0.18, 0.18, sum(mask)), marker=MARKERS[p], s=18,
                           facecolor=COLORS[p], edgecolor="white", linewidth=0.5, zorder=3)
            ax.plot([np.median(diff)] * 2, [row - 0.3, row + 0.3], color="black", lw=2.2, zorder=4)
            wins, p_value = versus_baseline.loc[(quantity, model), ["Wins", "p-value"]]
            ax.text(1.02, row, f"{wins.replace(' of ', '/')}, p = {p_value:.2f}", transform=ax.get_yaxis_transform(),
                    va="center", ha="left", fontsize=plt.rcParams["legend.fontsize"])
        ax.axvline(0, color=GREY, lw=0.9, zorder=1)
        ax.set_xlim(-limit, limit)
        ax.set_yticks(range(len(models)), [short[m] for m in models])
        ax.set_ylim(len(models) - 0.5, -0.75)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(xlabel)
        _label(ax, letter)
    handles = [plt.Line2D([], [], marker=MARKERS[p], color=COLORS[p], ls="none", ms=4, label=p) for p in POLYMERS]
    fig.tight_layout(w_pad=6, rect=(0, 0, 1, 0.9))
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), handletextpad=0.2)
    _save(fig, out_dir, "figA2_paired_differences")


SHAP_NAMES = {"polymer": "Polymer", "solution_flow_mL_min": "Flow rate", "elapsed_min": "Time, $t$",
              "log10_N0": r"$\log_{10}N_0$", "D0_nm": "$D_0$", "initial_std_Dp_nm": r"$\sigma_0$"}
VALUE_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("value", ["#C9C1F0", "#8A5CF5", "#3A0CA3"])


def _swarm(values, row_height, x_range, n_bins=120, step=0.06):
    """Vertical offsets that stack points with similar x values, as in a SHAP beeswarm plot. Points that
    would stack higher than the row allows are spread at random within it."""
    rng = np.random.default_rng(0)                       # layout only
    bins = np.round(n_bins * (values - x_range[0]) / (x_range[1] - x_range[0]))
    offsets = np.zeros(len(values))
    order = np.lexsort((values, bins))
    layer, last_bin = 0, None
    for i in order:
        layer = 0 if bins[i] != last_bin else layer + 1
        offsets[i] = np.ceil(layer / 2) * (1 if layer % 2 else -1) * step
        last_bin = bins[i]
    too_high = np.abs(offsets) > row_height
    offsets[too_high] = rng.uniform(-row_height, row_height, too_high.sum())
    return offsets


def shap_summary(df, shap_conc, shap_growth, out_dir, name="fig4_shap", size=(WIDTH, 2.3), dot=9):
    """Fig. 4: beeswarm plots of the out-of-fold SHAP values of the two RF + physics models. Each dot is one
    held-out scan; the polymer row is coloured by polymer, the other rows by the value of the input."""
    from .explain import group_polymer, shap_importance
    fig, axes = plt.subplots(1, 2, figsize=size)
    panels = [(axes[0], shap_conc, r"SHAP value for $\ln[N(t)/N_0]$", "Correction to $-kt$"),
              (axes[1], shap_growth, r"SHAP value for $\Delta\bar{D}_p$ (nm)", r"Correction to $a\sqrt{t}$")]
    for ax, values, xlabel, title, letter in [(*p, l) for p, l in zip(panels, "ab")]:
        grouped = group_polymer(values)
        order = shap_importance(values).index                    # most important input on top
        span = grouped.to_numpy()
        x_range = (span.min(), span.max())
        for row, feature in enumerate(order):
            if row % 2 == 0:                                      # alternate row stripes
                ax.axhspan(row - 0.5, row + 0.5, color="white", alpha=0.7, lw=0, zorder=0)
            x = grouped[feature].to_numpy()
            y = row + _swarm(x, 0.36, x_range)
            if feature == "polymer":
                for p in POLYMERS:
                    mask = (df.loc[grouped.index, "polymer"] == p).to_numpy()
                    ax.scatter(x[mask], y[mask], s=dot * 1.3, marker=MARKERS[p], color=COLORS[p], linewidth=0, zorder=3)
            else:
                v = df.loc[grouped.index, feature].to_numpy()
                lo, hi = np.percentile(v, [5, 95])
                ax.scatter(x, y, s=dot, c=np.clip((v - lo) / (hi - lo), 0, 1), cmap=VALUE_CMAP, vmin=0, vmax=1,
                           linewidth=0, zorder=3)
            share = shap_importance(values).loc[feature, "share"]
            ax.text(1.01, row, f"{share:.0%}", transform=ax.get_yaxis_transform(), va="center", ha="left",
                    color=GREY, fontsize=plt.rcParams["legend.fontsize"])
        ax.axvline(0, color=GREY, lw=0.8, zorder=1)
        ax.grid(axis="y", visible=False)
        ax.set_yticks(range(len(order)), [SHAP_NAMES[f] for f in order])
        ax.set_ylim(len(order) - 0.5, -0.6)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set(xlabel=xlabel)
        ax.set_title(r"$\mathbf{(" + letter + r")}$  " + title, loc="left", fontsize=plt.rcParams["axes.labelsize"],
                     fontweight="normal")
    # one header line: the polymer legend on the left, the colour scale of the other rows on the right
    fig.tight_layout(w_pad=3.5, rect=(0, 0, 1, 0.92))
    font, y = plt.rcParams["legend.fontsize"], 0.975
    to_fig = fig.transFigure.inverted()
    title = fig.text(0.02, y, "Polymer row", ha="left", va="center", fontsize=font)
    fig.canvas.draw()
    x = title.get_window_extent().transformed(to_fig).x1
    handles = [plt.Line2D([], [], marker=MARKERS[p], color=COLORS[p], ls="none", ms=4, label=p) for p in POLYMERS]
    fig.legend(handles=handles, loc="center left", ncol=3, bbox_to_anchor=(x + 0.005, y), handletextpad=0.2,
               columnspacing=1.0, borderpad=0, borderaxespad=0)
    bar = fig.add_axes([0.79, y - 0.014, 0.14, 0.028])
    bar.imshow(np.linspace(0, 1, 100)[None, :], aspect="auto", cmap=VALUE_CMAP)
    bar.set(xticks=[], yticks=[])
    for side in bar.spines.values():
        side.set_visible(False)
    bar.text(1.03, 0.5, "high", transform=bar.transAxes, ha="left", va="center", fontsize=font)
    low = bar.text(-0.03, 0.5, "low", transform=bar.transAxes, ha="right", va="center", fontsize=font)
    fig.canvas.draw()
    x = low.get_window_extent().transformed(to_fig).x0
    fig.text(x - 0.01, y, "Input value (other rows)", ha="right", va="center", fontsize=font)
    _save(fig, out_dir, name)

def workflow(df, size_distributions, out_dir, name="fig1_workflow", size=(WIDTH, 2.18)):
    """Fig. 1: workflow schematic. Panel 2 shows the measured mean initial size distribution of each polymer and
    panel 5 the first-order decay and square-root growth laws fitted to each polymer (all runs, for illustration)."""
    dark, tint, ink, muted = "#33393F", "#F3F5F9", "#1F1F1F", "#555555"      # charcoal headers
    bins, dist = size_distributions
    fits = {p: (fit_rate_constant(g["elapsed_min"], g["ln_N_ratio"]), fit_root_growth(g["elapsed_min"], g["growth_nm"]))
            for p, g in df.groupby("polymer")}
    small_axes = {"axes.grid": False, "axes.facecolor": "none", "axes.edgecolor": "#333333", "axes.spines.left": True,
                  "axes.spines.bottom": True, "xtick.major.size": 2, "ytick.major.size": 2}
    with plt.rc_context(small_axes):
        fig = plt.figure(figsize=size)
        n, left, right, gap, head = 5, 0.005, 0.995, 0.03, 0.13
        pw = (right - left - (n - 1) * gap) / n                       # panel width (figure fraction)
        titles = ["Aerosol generation", "SMPS sizing", "Model inputs", "Models and CV", "Predicted evolution"]
        panels = []
        for i, title in enumerate(titles):
            x0 = left + i * (pw + gap)
            ax = fig.add_axes([x0, 0.02, pw, 0.96])
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis("off")
            ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.04", fc=tint, ec="#D5DCE6", lw=0.6))
            ax.add_patch(FancyBboxPatch((0, 1 - head), 1, head, boxstyle="round,pad=0,rounding_size=0.04", fc=dark, ec=dark))
            ax.text(0.5, 1 - head / 2, f"{i + 1}  {title}", ha="center", va="center", color="white", fontsize=8.5,
                    fontweight="bold")
            panels.append((ax, x0))
            if i < n - 1:                                             # arrow to the next panel
                xa = x0 + pw + 0.003
                fig.add_artist(FancyArrowPatch((xa, 0.45), (xa + gap - 0.006, 0.45), transform=fig.transFigure,
                                               arrowstyle="-|>", mutation_scale=9, lw=1.4, color=dark))

        # 1: solution blow spinning into the chamber
        ax = panels[0][0]
        ax.text(0.5, 0.97 - head, "SBS of PET, PS or PVC", ha="center", va="top", fontsize=7.3, color=ink, style="italic")
        ax.add_patch(FancyBboxPatch((0.10, 0.63), 0.34, 0.08, boxstyle="round,pad=0,rounding_size=0.02", fc="white",
                                    ec=muted, lw=0.8))                # syringe
        ax.add_patch(Rectangle((0.12, 0.645), 0.21, 0.05, fc="#9EC9E8", ec="none"))
        ax.plot([0.04, 0.10], [0.67, 0.67], color=muted, lw=1.2)
        ax.text(0.27, 0.615, "solution", ha="center", va="top", fontsize=7.3, color=ink)
        ax.plot([0.44, 0.58, 0.58], [0.67, 0.67, 0.61], color=muted, lw=0.9)
        ax.add_patch(Polygon([[0.54, 0.61], [0.62, 0.61], [0.58, 0.555]], closed=True, fc=muted, ec="none"))   # nozzle
        ax.annotate("", xy=(0.63, 0.59), xytext=(0.92, 0.66), arrowprops=dict(arrowstyle="-|>", color="#2C7FB8", lw=1.0))
        ax.text(0.93, 0.68, "air", ha="right", va="bottom", fontsize=7.3, color="#2C7FB8")
        rng = np.random.default_rng(3)                                # spray of particles (decoration only)
        for k in range(140):
            yy = rng.uniform(0.16, 0.54)
            spread = (0.56 - yy) * 0.85
            ax.plot(np.clip(0.58 + rng.uniform(-spread, spread), 0.12, 0.88), yy, "o", ms=rng.uniform(0.8, 2.2),
                    color=COLORS[POLYMERS[k % 3]], alpha=0.85, mew=0)
        ax.add_patch(FancyBboxPatch((0.07, 0.05), 0.86, 0.46, boxstyle="round,pad=0,rounding_size=0.05", fc="none",
                                    ec="#6B7A90", lw=1.1, ls=(0, (3, 1.5))))
        ax.text(0.5, 0.08, "1 m$^3$ Teflon chamber", ha="center", va="bottom", fontsize=7.3, color=ink)

        # 2: measured initial size distributions
        ax, x0 = panels[1]
        sub = fig.add_axes([x0 + 0.25 * pw, 0.25, pw * 0.72, 0.43])
        for p in POLYMERS:
            sub.plot(bins, dist[p], color=COLORS[p], lw=1.4, label=p)
        sub.set(xscale="log", xlim=(25, 660), ylim=(0, 1.45), yticks=[])
        sub.set_xticks([30, 100, 300], ["30", "100", "300"])
        sub.tick_params(labelsize=6.8)
        sub.spines["left"].set_visible(False)
        sub.set_xlabel("$D_p$ (nm)", fontsize=7.3, labelpad=1)
        sub.set_ylabel("d$N$/dlog$D_p$", fontsize=7.3, labelpad=1)
        sub.legend(fontsize=6.8, loc="upper center", bbox_to_anchor=(0.4, 1.0), ncol=3, handlelength=0.9,
                   columnspacing=0.6, handletextpad=0.3, borderaxespad=0.0)
        ax.text(0.5, 0.92 - head, "scan every 2.25 min", ha="center", va="top", fontsize=7.3, color=ink, style="italic")
        ax.text(0.5, 0.05, "mean first decay scan", ha="center", va="bottom", fontsize=6.6, color=muted)

        # 3: model inputs
        ax = panels[2][0]
        y = 0.80
        for title, body, color in [("Operating conditions", "polymer, wt%,\npressure, flow rate", "#DCEBF7"),
                                   ("Initial aerosol state", r"$N_0$, $D_0$, $\sigma_0$", "#E3F2E6"),
                                   ("Elapsed time", r"$t$", "#FDEBD3")]:
            h = 0.27 if "\n" in body else 0.19
            ax.add_patch(FancyBboxPatch((0.07, y - h), 0.86, h, boxstyle="round,pad=0,rounding_size=0.03", fc=color, ec="none"))
            ax.text(0.5, y - 0.03, title, ha="center", va="top", fontsize=7.8, fontweight="bold", color=ink)
            ax.text(0.5, y - 0.105, body, ha="center", va="top", fontsize=7.8, color=ink, linespacing=1.1)
            y -= h + 0.045

        # 4: models and grouped cross-validation
        ax = panels[3][0]
        for label, cy in [("Ridge regression", 0.775), ("Random forest", 0.685), ("RF + physics", 0.595), ("GP + physics", 0.505)]:
            ax.add_patch(FancyBboxPatch((0.10, cy - 0.037), 0.80, 0.074, boxstyle="round,pad=0,rounding_size=0.03",
                                        fc=MODEL["rfp"] if label == "RF + physics" else "#5D646C", ec="none"))
            ax.text(0.5, cy, label, ha="center", va="center", fontsize=7.3, color="white", fontweight="bold")
        ax.text(0.5, 0.405, "5 folds of 4 runs", ha="center", va="center", fontsize=7.3, color=ink)
        for j in range(5):
            ax.add_patch(Rectangle((0.14 + j * 0.15, 0.29), 0.12, 0.07, fc="#E69F00" if j == 2 else "#B3B9C0", ec="none"))
        ax.text(0.5, 0.26, "held-out fold in amber", ha="center", va="top", fontsize=6.6, color=muted)
        ax.add_patch(FancyBboxPatch((0.10, 0.05), 0.80, 0.09, boxstyle="round,pad=0,rounding_size=0.03", fc="white",
                                    ec=MODEL["rfp"], lw=0.9))
        ax.text(0.5, 0.095, "SHAP explanations", ha="center", va="center", fontsize=7.3, color=MODEL["rfp"], fontweight="bold")

        # 5: decay and growth laws fitted to each polymer
        ax, x0 = panels[4]
        t = np.linspace(0, 45, 100)
        top_ax = fig.add_axes([x0 + 0.38 * pw, 0.56, pw * 0.56, 0.215])         # room for the y labels
        bottom_ax = fig.add_axes([x0 + 0.38 * pw, 0.245, pw * 0.56, 0.215])
        for p in POLYMERS:
            k, a = fits[p]
            top_ax.plot(t, np.exp(-k * t), color=COLORS[p], lw=1.4)
            bottom_ax.plot(t, a * np.sqrt(t), color=COLORS[p], lw=1.4)
        for sub, ylabel in [(top_ax, "$N(t)/N_0$"), (bottom_ax, r"$\Delta\bar{D}_p$ (nm)")]:
            sub.tick_params(labelsize=6.8)
            sub.set_ylabel(ylabel, fontsize=7.3, labelpad=1)
        top_ax.set_xticks([0, 20, 40], [])
        top_ax.set_yticks([0, 0.5, 1])
        bottom_ax.set_xticks([0, 20, 40])
        bottom_ax.set_yticks([0, 100, 200])
        bottom_ax.set_xlabel("$t$ (min)", fontsize=7.3, labelpad=1)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for ext in ["pdf", "png"]:
            fig.savefig(out_dir / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.01, dpi=300)
        plt.close(fig)


def make_all(results, out_dir):
    """Draw every figure from the dictionary returned by the analysis script."""
    with plt.rc_context(STYLE):
        r = results
        workflow(r["df"], r["size_distributions"], out_dir)
        data_overview(r["df"], out_dir)
        stress_example(r["df"], r["stress"], out_dir)
        paired_differences(r["per_run_tables"], r["versus_baseline"], out_dir)
        trajectories(r["df"], r["baseline_conc"], r["baseline_diam"], r["rfp_conc"], r["rfp_diam"],
                     r["gp_conc"], r["gp_diam"], out_dir)
        shap_summary(r["df"], r["shap_conc"], r["shap_growth"], out_dir)
