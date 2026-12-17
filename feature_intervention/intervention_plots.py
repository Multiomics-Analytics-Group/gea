"""Feature intervention: plots of the results of feature_intervention.py."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Rectangle

# ── Feature intervention plots ─────────────────────────────────────────────────
#
# These read the table produced by feature_intervention.py: the output of
# intervention.feature_intervention plus a "condition" column (see
# INTERVENTION_CONDITIONS) and a "class" column (class name of the samples).

INTERVENTION_CONDITIONS = {
    "single": "true-class feature",
    "single_random": "random feature",
    "set": "true-class set",
    "set_random": "random set",
    "set_wrong": "wrong-class set",
    "suppress_set": "opposite-class set removed",
    "both_set": "own amplified + opposite removed",
    "both_set_random": "random amplified + random removed",
    "suppress_single": "opposite-class feature removed",
    "suppress_single_random": "random feature removed",
    "suppress_set_random": "random set removed",
}

_INTERVENTION_COLOURS = {
    "selected": "#2a78d6",   # reference palette slot 1 (blue)
    "wrong": "#eb6834",      # reference palette slot 2 (orange)
    "random": "#a9a8a2",     # neutral grey: context, not a series
    "both": "#00a888",       # reference palette slot 3 (aqua), for the combined edit
    "ink": "#0b0b0b",
    "ink_2": "#52514e",
    "grid": "#e4e3df",
}


def _style_intervention_axes(ax, grid_axis="y"):
    """Shared styling. grid_axis=None leaves the axes without gridlines."""
    c = _INTERVENTION_COLOURS
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(c["ink_2"])
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=c["ink_2"], labelsize=9)
    if grid_axis is None:
        ax.grid(False)
    else:
        ax.grid(axis=grid_axis, color=c["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def _percent_axis(axis):
    axis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))


def _draw_violin(ax, values, position, colour, width=0.85):
    """Horizontal violin of the random draws, as a background shape on one row.

    Flip rates are bounded fractions, so the kernel density is clipped to
    [0, 1]: no part of the shape suggests impossible values. Draws that are
    all identical have no density to estimate and are drawn as a short bar.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return

    if np.ptp(values) == 0:
        ax.hlines(position, values[0] - 0.004, values[0] + 0.004,
                  color=colour, alpha=0.55, linewidth=6, zorder=0)
        return

    try:
        parts = ax.violinplot([values], positions=[position], widths=width,
                              showextrema=False, showmedians=False,
                              orientation="horizontal")
    except TypeError:            # matplotlib < 3.10
        parts = ax.violinplot([values], positions=[position], widths=width,
                              showextrema=False, showmedians=False, vert=False)

    clip = Rectangle((0, position - width), 1, 2 * width,
                     transform=ax.transData)
    for body in parts["bodies"]:
        body.set_facecolor(colour)
        body.set_edgecolor("none")
        body.set_alpha(0.45)
        body.set_zorder(0)
        body.set_clip_path(clip)


def _feature_block(results, condition, random_condition, strengths=None,
                   sort_strength=1.0, feature_rank=None, min_samples=1,
                   feature_labels=None):
    """Rows and per-strength values for one per-feature block.

    Returns (rows, labels, strengths, results) or None when the block is empty.
    `results` comes back filtered by min_samples.
    """
    feature_labels = feature_labels or {}
    sel_all = results[results["condition"] == condition]
    if sel_all.empty:
        return None

    # With per-sample selection a feature is only tested on the samples that
    # selected it, so rare ones rest on very few samples.
    if min_samples > 1:
        tested = sel_all.groupby("feature_set")["row"].nunique()
        keep = tested[tested >= min_samples].index
        dropped = len(tested) - len(keep)
        if dropped:
            print(f"Per-feature plot ({condition}): {dropped} features tested on "
                  f"fewer than {min_samples} samples were left out.")
        sel_all = sel_all[sel_all["feature_set"].isin(keep)]
        if sel_all.empty:
            return None
        results = results[(results["condition"] != condition)
                          | results["feature_set"].isin(keep)]

    if strengths is None:
        strengths = sorted(sel_all["strength"].unique())
    if not np.isclose(strengths, sort_strength).any():
        sort_strength = strengths[len(strengths) // 2]

    # Row order: one block per class (classes are ordered separately because
    # their flip rates are shares of different sample sets). Within a block,
    # the selection order when feature_rank is given, otherwise the flip rate
    # at sort_strength. Best at the top either way.
    rows = (
        sel_all[np.isclose(sel_all["strength"], sort_strength)]
        .groupby(["feature_set", "class"])["flipped_to_correct"].mean()
        .rename("rate").reset_index()
    )
    if feature_rank:
        rows["rank_value"] = [
            float(feature_rank.get(int(f), np.nan)) if str(f).isdigit() else np.nan
            for f in rows["feature_set"]
        ]
        # Descending, so the smallest value (best rank) ends up at the top;
        # features with no rank go to the bottom of their block.
        rows = rows.sort_values(["class", "rank_value"], ascending=[False, False],
                                na_position="first")
    else:
        rows = rows.sort_values(["class", "rate"], ascending=[False, True])
    rows = rows.reset_index(drop=True)[["feature_set", "class"]]

    def short(text, width=36):
        text = str(text)
        return text if len(text) <= width else text[: width - 1] + "\u2026"

    labels = []
    for feature, cls in zip(rows["feature_set"], rows["class"]):
        name = feature_labels.get(int(feature)) if str(feature).isdigit() else None
        labels.append(f"F{feature}" + (f" \u00b7 {short(name)}" if name else "")
                      + f" ({cls} samples)")

    return rows, labels, strengths, results


def _draw_feature_panel(ax, results, rows, strength, condition, random_condition,
                        colour, y_top, title=None):
    """One panel: a mark per row at its flip rate, over the matched control."""
    c = _INTERVENTION_COLOURS
    y = np.arange(len(rows))
    d = results[np.isclose(results["strength"], strength)]
    single = d[d["condition"] == condition]
    rates = single.groupby(["feature_set", "class"])["flipped_to_correct"].agg(["mean", "size"])
    # Which samples each feature was tested on: with per-sample selection only
    # the samples that selected it, so the random control is matched to exactly
    # those samples rather than to the whole class.
    tested_on = single.groupby(["feature_set", "class"])["row"].apply(set)
    rnd_all = d[d["condition"] == random_condition]
    n_draws = 0

    for yi, (feature, cls) in zip(y, zip(rows["feature_set"], rows["class"])):
        if (feature, cls) in tested_on.index:
            matched = rnd_all[rnd_all["row"].isin(tested_on.loc[(feature, cls)])]
            draws = matched.groupby("feature_set")["flipped_to_correct"].mean()
            if len(draws):
                n_draws = max(n_draws, len(draws))
                _draw_violin(ax, draws.to_numpy(), yi, c["random"])

        if (feature, cls) in rates.index:
            v, n = rates.loc[(feature, cls)]
            ax.hlines(yi, 0, v, color=colour, linewidth=2)
            ax.plot(v, yi, "o", color=colour, markersize=8)
            # Slightly above the row, to clear the random-draw violin.
            ax.annotate(f"{int(round(v * n))}/{int(n)}", (v, yi), textcoords="offset points",
                        xytext=(7, 7), va="center", fontsize=8.5, color=c["ink"])

    classes = rows["class"].to_numpy()
    for yi in np.flatnonzero(classes[1:] != classes[:-1]):
        ax.axhline(yi + 0.5, color=c["grid"], linewidth=1)

    if title:
        ax.set_title(title, fontsize=11, color=c["ink"], loc="left")
    ax.set_xlim(-0.02, 1.22)
    ax.set_xticks([0, 0.5, 1])
    ax.set_ylim(-0.7, y_top)
    _percent_axis(ax.xaxis)
    _style_intervention_axes(ax, grid_axis=None)
    return n_draws


def plot_intervention_per_feature(results, strengths=None, sort_strength=1.0,
                                  feature_labels=None, feature_rank=None,
                                  min_samples=1, suppression=False,
                                  output_path=None):
    """Each feature on its own, against the control matched to its own samples.

    One panel per strength. With suppression=False the own-class features are
    amplified (blue); with suppression=True the opposite-class features a
    sample carries are removed (orange), the strength being the fraction of the
    activation taken away. The two are different feature sets, so they are
    drawn as two figures rather than two blocks of one.

    The grey shape behind each row is the distribution, over draws, of what a
    random feature the sample also has does to those same samples.

    strengths : list of float or None
        Strengths to show (default: all present in the results).
    sort_strength : float
        Rows are sorted by the flip rate at this strength when feature_rank is
        not given (default 1; the middle strength if 1 was not run).
    feature_labels : dict or None
        {feature id: label}, e.g. the feature's annotation name.
    feature_rank : dict or None
        {feature id: value}, smaller meaning ranked higher, e.g. the Fisher
        p-value features were selected by. When given, rows within a class
        block follow this order instead of the flip rate.
    min_samples : int
        With per-sample selection, leave out features tested on fewer than this
        many samples, whose flip rate would rest on a handful of cases.
    suppression : bool
        Draw the opposite-class removal instead of the own-class amplification.
    """
    c = _INTERVENTION_COLOURS
    cond = INTERVENTION_CONDITIONS

    if suppression:
        condition, random_condition = cond["suppress_single"], cond["suppress_single_random"]
        colour, verb = c["wrong"], "Removed"
        mark_label = "Opposite-class feature removed"
        unit = lambda v: f"{v:.0%} of the activation removed" if v < 1 else "Removed entirely"
    else:
        condition, random_condition = cond["single"], cond["single_random"]
        colour, verb = c["selected"], "Amplified"
        mark_label = "Own-class feature amplified"
        unit = lambda v: f"Amplified, {v:g}\u00d7 strength"

    block = _feature_block(
        results, condition, random_condition, strengths=strengths,
        sort_strength=sort_strength, feature_rank=feature_rank,
        min_samples=min_samples, feature_labels=feature_labels)
    if block is None:
        print(f"No single-feature results to plot ({verb.lower()}).")
        return None
    rows, labels, strengths, block_results = block

    y_top = len(rows) + 0.3
    height = 0.45 * len(rows) + 2.0
    label_w = 3.6                      # inches reserved for the row labels
    width = 4.0 * len(strengths) + label_w
    fig, axes = plt.subplots(1, len(strengths), figsize=(width, height),
                             sharey=True, squeeze=False)
    axes = axes[0]

    n_draws = 0
    for ax, strength in zip(axes, strengths):
        n_draws = max(n_draws, _draw_feature_panel(
            ax, block_results, rows, strength, condition, random_condition,
            colour, y_top, title=unit(strength)))
    axes[0].set_yticks(np.arange(len(rows)), labels, fontsize=9, color=c["ink"])

    handles = [
        Patch(facecolor=c["random"], alpha=0.45, linewidth=0,
              label=f"Random feature ({n_draws} draws)"),
        plt.Line2D([], [], color=colour, marker="o", linestyle="", markersize=8,
                   label=mark_label),
    ]
    fig.supxlabel("Misclassified samples the feature was tested on, flipped to correct",
                  fontsize=9, color=c["ink_2"], y=0.46 / height)
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=label_w / width, right=0.99,
                        bottom=0.78 / height, top=1 - 0.45 / height)

    if output_path is not None:
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return fig


def plot_intervention_per_sample(results, strength=1.0, panels=None, row_order=None,
                                 output_path=None):
    """Each misclassified sample's probability of its correct class: before,
    after a random feature set (mean over draws), and after the intervention.

    panels : list of dict or None
        One panel per intervention, each with "condition", "random_condition",
        "title" and optionally "strength". None shows the amplification panel
        alone. Every panel keeps the same rows in the same order, so a sample
        can be read across them.
    row_order : sequence of int or None
        The row order to use, as returned by plot_class_feature_activity, so
        the two figures can be read side by side. Rows missing from the
        results are skipped. None sorts by starting probability.
    """
    c = _INTERVENTION_COLOURS
    cond = INTERVENTION_CONDITIONS

    if panels is None:
        panels = [{"condition": cond["set"], "random_condition": cond["set_random"],
                   "title": None, "strength": strength}]

    results = results.copy()
    correct_prob = lambda p, t: np.where(t == 1, p, 1 - p)
    results["p_before"] = correct_prob(results["prob_original"], results["target"])
    results["p_after"] = correct_prob(results["prob_new"], results["target"])

    def panel_frame(panel):
        d = results[np.isclose(results["strength"], panel.get("strength", strength))]
        sel = d[d["condition"] == panel["condition"]].drop_duplicates("row").set_index("row")
        rnd_rows = d[d["condition"] == panel["random_condition"]]
        draws = (int(rnd_rows.groupby("row")["feature_set"].nunique().max())
                 if not rnd_rows.empty else 0)
        return sel, rnd_rows.groupby("row")["p_after"], draws

    frames = [panel_frame(panel) for panel in panels]
    if frames[0][0].empty:
        print("No feature-set results to plot.")
        return None

    # One row order for every panel, from the first one.
    first = frames[0][0]
    if row_order is not None:
        keep = [int(r) for r in row_order if int(r) in first.index]
        order = first.loc[keep, ["class", "p_before"]]
    else:
        order = first[["class", "p_before"]].sort_values(["class", "p_before"])
    rows = order.index.to_numpy()
    y = np.arange(len(rows))
    classes = order["class"].to_numpy()

    fig, axes = plt.subplots(1, len(panels), figsize=(7.4 * len(panels), 0.28 * len(rows) + 2.0),
                             sharey=True, squeeze=False)
    n_draws = 0

    for ax, panel, (sel, rnd, draws) in zip(axes[0], panels, frames):
        n_draws = max(n_draws, draws)
        colour = c[panel.get("colour", "selected")]
        m = sel.reindex(rows)
        m["p_random"] = rnd.mean().reindex(rows)

        ax.axvline(0.5, color=c["ink_2"], linewidth=1, linestyle=(0, (4, 3)))

        ax.hlines(y, m["p_before"], m["p_after"], color=colour, linewidth=1.5, alpha=0.6)
        ax.plot(m["p_before"], y, "o", markersize=8, markerfacecolor="white",
                markeredgecolor=c["ink_2"], markeredgewidth=1.5, label="Before")
        if m["p_random"].notna().any():
            ax.plot(m["p_random"], y, "o", markersize=8, color=c["random"],
                    label=f"Random feature set (mean of {draws} draws)")
        ax.plot(m["p_after"], y, "o", markersize=8, color=colour,
                label=panel.get("title", "After"))
        for line in ax.lines:
            line.set_clip_on(False)  # keep markers at 0% / 100% whole

        if panel.get("title"):
            ax.set_title(panel["title"], fontsize=11, color=c["ink"], loc="left")
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.7, len(rows) + 0.3)
        _percent_axis(ax.xaxis)
        ax.set_xlabel("Classifier's probability of the correct class",
                      fontsize=9, color=c["ink_2"])
        _style_intervention_axes(ax, grid_axis=None)
        ax.spines["left"].set_visible(False)
        ax.set_yticks([])

    ax = axes[0, 0]
    for cls in pd.unique(classes):
        block = np.flatnonzero(classes == cls)
        ax.text(-0.02, block.mean(), f"truly {cls}\n(n={len(block)})", ha="right",
                va="center", fontsize=9, color=c["ink"], transform=ax.get_yaxis_transform())
        for panel_ax in axes[0]:
            if block.min() > 0:
                panel_ax.axhline(block.min() - 0.5, color=c["grid"], linewidth=1)

    handles = {}
    for panel_ax in axes[0]:
        for h, l in zip(*panel_ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fh = 0.28 * len(rows) + 2.0
    fig.legend(list(handles.values()), list(handles), loc="lower center", ncol=3,
               frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.42 / fh, 1, 1))

    if output_path is not None:
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return fig


def plot_class_feature_activity(activity, class_names=None, output_path=None):
    # Returns the row order it used, so other per-sample figures can match it.
    """What class-associated evidence each sample carries, and how strongly.

    Two panels sharing one row per sample, grouped by true class.

    Left: how many features of the sample's own class are active in it, and how
    many of the opposite class are active at the same time. The first is the
    vocabulary available to a per-sample intervention, since a silent feature
    cannot be amplified, only invented; the second is evidence pulling the
    classifier the other way.

    Right: the activation of each of those features, as a fraction of the
    feature's training maximum. One dot per active feature, so the left panel's
    bar lengths are the dot counts: it separates "how much evidence" from "how
    strong is each piece".

    Parameters
    ----------
    activity : pd.DataFrame
        The table from intervention.class_feature_activity.
    """
    c = _INTERVENTION_COLOURS
    class_names = class_names or {}

    live = activity[activity["active"]]
    counts = (
        live.groupby(["row", "target", "own"]).size()
        .unstack("own", fill_value=0).rename(columns={True: "own", False: "other"})
        .reset_index()
    )
    for column in ("own", "other"):
        if column not in counts:
            counts[column] = 0
    counts["class"] = [class_names.get(int(t), str(t)) for t in counts["target"]]
    pool = activity[activity["own"]].groupby("target")["feature_id"].nunique()
    counts = counts.sort_values(["class", "own", "other"], ascending=[True, False, False])
    counts = counts.reset_index(drop=True)

    # A blank gap between the class blocks, so the grouping does not rest on
    # the bar colours alone.
    gap, classes = 1.4, counts["class"].to_numpy()
    y = np.arange(len(counts), dtype=float)
    y += gap * np.cumsum(np.r_[0, classes[1:] != classes[:-1]])
    top = y.max() + 0.7
    y_of = dict(zip(counts["row"], y))

    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(11.0, 0.26 * top + 2.0), sharey=True,
        gridspec_kw={"width_ratios": [1.45, 1]})

    ax.barh(y, counts["own"], height=0.7, color=c["selected"], label="Own class")
    ax.barh(y, counts["other"], height=0.7, left=counts["own"], color=c["wrong"],
            label="Opposite class")

    for yi, own, other in zip(y, counts["own"], counts["other"]):
        if own:
            ax.annotate(f"{int(own)}", (own / 2, yi), ha="center", va="center",
                        fontsize=8.5, color="white")
        if other:
            ax.annotate(f"{int(other)}", (own + other / 2, yi), ha="center",
                        va="center", fontsize=8.5, color="white")

    # Right: one dot per active feature, at its activation.
    for is_own, colour in ((True, c["selected"]), (False, c["wrong"])):
        part = live[live["own"] == is_own]
        ax2.plot(part["level"], [y_of[r] for r in part["row"]], "o", markersize=5,
                 color=colour, alpha=0.65, markeredgewidth=0, zorder=3)

    for cls in pd.unique(classes):
        block = np.flatnonzero(classes == cls)
        target = int(counts.loc[block[0], "target"])
        label = class_names.get(target, cls)
        ax.text(-0.02, y[block].mean(),
                f"truly {label}\n{len(block)} samples\n{int(pool.get(target, 0))} class features",
                ha="right", va="center", fontsize=9, color=c["ink"],
                transform=ax.get_yaxis_transform())

    ax.set_yticks([])
    ax.set_ylim(-0.7, top + 0.3)
    ax.set_xlim(0, int((counts["own"] + counts["other"]).max()) + 1)
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.set_xlabel("Class-associated features active in the sample", fontsize=9,
                  color=c["ink_2"])
    _style_intervention_axes(ax, grid_axis="x")
    ax.spines["left"].set_visible(False)

    ax2.set_xlim(0, max(live["level"].max() * 1.05, 0.05))
    ax2.set_xlabel("Activation of each of those features (× training maximum)",
                   fontsize=9, color=c["ink_2"])
    _style_intervention_axes(ax2, grid_axis="x")
    ax2.spines["left"].set_visible(False)

    fh = 0.26 * top + 2.0
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2,
               frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.42 / fh, 1, 1))

    if output_path is not None:
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return counts["row"].tolist()
