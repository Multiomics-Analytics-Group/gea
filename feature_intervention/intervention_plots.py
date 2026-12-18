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
    "both": "#c2255c",       # crimson, for the combined edit
    "ink": "#0b0b0b",
    "ink_2": "#52514e",
    "grid": "#e4e3df",
}

# {class name: colour}. Empty by default, which keeps the role colouring above:
# own-class features blue, opposite-class features orange, everywhere. When it
# is filled in, a mark instead takes the colour of the class whose features it
# edits, and the legends name those classes.
_CLASS_COLOURS = {}


def set_class_colours(colours):
    """Colour marks by the class of the features they edit, not by their role.

    colours : dict or None
        {class name: colour}, using the names from --class_names. None or an
        empty mapping restores the default own/opposite colouring.
    """
    _CLASS_COLOURS.clear()
    if colours:
        _CLASS_COLOURS.update({str(k): str(v) for k, v in colours.items()})


def set_intervention_colours(**colours):
    """Override any of the palette slots (selected, wrong, random, both, ...)."""
    unknown = set(colours) - set(_INTERVENTION_COLOURS)
    if unknown:
        raise ValueError(f"Unknown colour slot(s): {sorted(unknown)}. "
                         f"Known: {sorted(_INTERVENTION_COLOURS)}")
    _INTERVENTION_COLOURS.update({k: str(v) for k, v in colours.items() if v})


def _other_class(class_name):
    """The other of the two class names, for a mark that edits the opposite class."""
    others = [n for n in _CLASS_COLOURS if n != class_name]
    return others[0] if len(others) == 1 else class_name


def _mark_colour(class_name, opposite, default):
    """Colour of a mark editing `class_name`'s features (or the opposite class's)."""
    if not _CLASS_COLOURS:
        return default
    name = _other_class(class_name) if opposite else class_name
    return _CLASS_COLOURS.get(name, default)


def _legend_entries(classes, role, default, fallback_label):
    """Legend entries for one per-sample panel: the classes it moved, or its role.

    Returns [(label, colour)]. Without class colours this is the panel's own
    title and colour, which is what the figure showed before.
    """
    if not _CLASS_COLOURS or role not in ("own", "opposite"):
        return [(fallback_label, default)]
    names = dict.fromkeys(
        _other_class(cls) if role == "opposite" else cls for cls in classes)
    return [(f"{name} features", _CLASS_COLOURS.get(name, default)) for name in names]


def _readable_ink(background):
    """Black or white, whichever reads on `background` (WCAG relative luminance)."""
    rgb = [int(background.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    lin = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in rgb]
    luminance = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    # Contrast against white vs against black; pick the better one.
    return "#ffffff" if (luminance + 0.05) < 0.1791 else _INTERVENTION_COLOURS["ink"]


def _save(fig, output_path, dpi=300):
    """Save the figure, and alongside it an Inkscape-editable SVG.

    Text is kept as text in the SVG (svg.fonttype "none") so labels stay
    selectable and editable rather than being converted to outlines.
    """
    if output_path is None:
        return
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    stem, _, ext = str(output_path).rpartition(".")
    if ext.lower() != "svg":
        with plt.rc_context({"svg.fonttype": "none"}):
            fig.savefig(f"{stem}.svg", bbox_inches="tight")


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


_VIOLIN_ALPHA = 0.28             # pale enough for the mean marker to read over it
_MEAN_MARKER = dict(marker="s", markersize=5, linestyle="")  # compact: stays clear of the row labels


def _draw_violin(ax, values, position, colour, width=0.85):
    """Horizontal violin of the random draws, as a background shape on one row.

    Flip rates are bounded fractions, so the kernel density is clipped to
    [0, 1]: no part of the shape suggests impossible values. Draws that are
    all identical have no density to estimate and are drawn as a short bar.
    A dark square marks the mean of the draws.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return

    if np.ptp(values) == 0:
        ax.hlines(position, values[0] - 0.004, values[0] + 0.004,
                  color=colour, alpha=_VIOLIN_ALPHA + 0.1, linewidth=6, zorder=0)
    else:
        try:
            parts = ax.violinplot([values], positions=[position], widths=width,
                                  showextrema=False, showmedians=False,
                                  orientation="horizontal")
        except TypeError:        # matplotlib < 3.10
            parts = ax.violinplot([values], positions=[position], widths=width,
                                  showextrema=False, showmedians=False, vert=False)

        clip = Rectangle((0, position - width), 1, 2 * width,
                         transform=ax.transData)
        for body in parts["bodies"]:
            body.set_facecolor(colour)
            body.set_edgecolor("none")
            body.set_alpha(_VIOLIN_ALPHA)
            body.set_zorder(0)
            body.set_clip_path(clip)

    # Above the row's own bar, so the mean stays visible where the two meet.
    ax.plot(values.mean(), position, color=_INTERVENTION_COLOURS["ink_2"],
            zorder=2.5, **_MEAN_MARKER)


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
                        colours, y_top, title=None):
    """One panel: a mark per row at its flip rate, over the matched control.

    colours : sequence aligned with `rows`, one colour per row.
    """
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

    for yi, (feature, cls), colour in zip(y, zip(rows["feature_set"], rows["class"]), colours):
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

    # A row's mark takes the colour of the class whose feature it edits: the
    # sample's own class when amplifying, the other one when removing.
    row_colours = [_mark_colour(cls, suppression, colour) for cls in rows["class"]]

    n_draws = 0
    for ax, strength in zip(axes, strengths):
        n_draws = max(n_draws, _draw_feature_panel(
            ax, block_results, rows, strength, condition, random_condition,
            row_colours, y_top, title=unit(strength)))
    axes[0].set_yticks(np.arange(len(rows)), labels, fontsize=9, color=c["ink"])

    handles = [
        Patch(facecolor=c["random"], alpha=_VIOLIN_ALPHA, linewidth=0,
              label=f"Random feature ({n_draws} draws)"),
        plt.Line2D([], [], color=c["ink_2"], label="Random mean", **_MEAN_MARKER),
    ]
    if _CLASS_COLOURS:
        # Name the classes instead of the role; the panel titles say which way
        # the edit goes.
        for name in dict.fromkeys(
                _other_class(cls) if suppression else cls for cls in rows["class"]):
            handles.append(plt.Line2D(
                [], [], color=_CLASS_COLOURS.get(name, colour), marker="o",
                linestyle="", markersize=8, label=f"{name} feature {verb.lower()}"))
    else:
        handles.append(plt.Line2D([], [], color=colour, marker="o", linestyle="",
                                  markersize=8, label=mark_label))
    fig.supxlabel("Misclassified samples the feature was tested on, flipped to correct",
                  fontsize=9, color=c["ink_2"], y=0.46 / height)
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=label_w / width, right=0.99,
                        bottom=0.78 / height, top=1 - 0.45 / height)

    _save(fig, output_path)
    plt.close(fig)
    return fig


def _samples_at_both_ends(order, max_per_class):
    """Per class, keep only the samples at the two ends of the starting probability.

    Half of the budget goes to the samples the classifier is most wrong about
    and half to the ones it is closest to getting right, so a large dataset
    still fits on one page and shows both the hard and the near-miss end. A
    class with no more samples than the budget is kept whole, in the order it
    came in; a truncated class is reordered by starting probability, so its
    rows read as one gradient.

    Returns the kept rows and {class: how many samples it had}.
    """
    kept, totals = [], {}
    for cls in pd.unique(order["class"]):
        block = order[order["class"] == cls]
        totals[cls] = len(block)
        if max_per_class and len(block) > max_per_class:
            block = block.sort_values("p_before")
            worst = max_per_class - max_per_class // 2
            block = pd.concat([block.iloc[:worst], block.iloc[len(block) - (max_per_class - worst):]])
        kept.append(block)
    return pd.concat(kept), totals


def plot_intervention_per_sample(results, strength=1.0, panels=None, row_order=None,
                                 max_samples_per_class=10, output_path=None):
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
    max_samples_per_class : int or None
        Most rows to show per true class (default 10). Beyond that, half the
        rows go to the samples with the lowest probability of the correct
        class and half to the ones nearest the decision boundary, and that
        class is ordered by probability. None or 0 shows every sample.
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
    order, class_totals = _samples_at_both_ends(order, max_samples_per_class)
    rows = order.index.to_numpy()
    y = np.arange(len(rows))
    classes = order["class"].to_numpy()

    fig, axes = plt.subplots(1, len(panels), figsize=(7.4 * len(panels), 0.28 * len(rows) + 2.0),
                             sharey=True, squeeze=False)
    n_draws = 0

    for ax, panel, (sel, rnd, draws) in zip(axes[0], panels, frames):
        n_draws = max(n_draws, draws)
        colour = c[panel.get("colour", "selected")]
        # "own": the panel edits each sample's own-class features; "opposite":
        # the other class's. With class colours set, a row then takes the colour
        # of the class whose features this panel moved.
        role = panel.get("class_role")
        if _CLASS_COLOURS and role in ("own", "opposite"):
            row_colours = [_mark_colour(cls, role == "opposite", colour) for cls in classes]
        else:
            row_colours = [colour] * len(rows)

        m = sel.reindex(rows)
        m["p_random"] = rnd.mean().reindex(rows)

        ax.axvline(0.5, color=c["ink_2"], linewidth=1, linestyle=(0, (4, 3)))

        ax.hlines(y, m["p_before"], m["p_after"], color=row_colours, linewidth=1.5, alpha=0.6)
        ax.plot(m["p_before"], y, "o", markersize=8, markerfacecolor="white",
                markeredgecolor=c["ink_2"], markeredgewidth=1.5, label="Before")
        if m["p_random"].notna().any():
            # A square, as in the per-feature figures: it reads as a mean and
            # not as another "after" dot.
            ax.plot(m["p_random"], y, color=c["ink_2"], zorder=2,
                    label=f"Random feature set (mean of {draws} draws)",
                    **_MEAN_MARKER)
        ax.scatter(m["p_after"], y, s=64, c=row_colours, linewidths=0, zorder=3,
                   clip_on=False)
        for name, hex_colour in _legend_entries(classes, role, colour,
                                                panel.get("title", "After")):
            ax.plot([], [], "o", markersize=8, color=hex_colour, label=name)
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
        total = class_totals[cls]
        count = (f"n={total}" if len(block) == total
                 else f"{len(block)} of {total}, both ends")
        ax.text(-0.02, block.mean(), f"truly {cls}\n({count})", ha="right",
                va="center", fontsize=9, color=c["ink"], transform=ax.get_yaxis_transform())

    handles = {}
    for panel_ax in axes[0]:
        for h, l in zip(*panel_ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fh = 0.28 * len(rows) + 2.0
    fig.legend(list(handles.values()), list(handles), loc="lower center",
               ncol=min(4, len(handles)), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.42 / fh, 1, 1))

    _save(fig, output_path)
    plt.close(fig)
    return fig


def _p_stars(p):
    if p is None or not np.isfinite(p):
        return "n/a"
    for cut, stars in ((0.001, "***"), (0.01, "**"), (0.05, "*")):
        if p < cut:
            return f"{stars} p={p:.1g}"
    return f"ns p={p:.2g}"


POOLED = "all classes"


def plot_intervention_distribution(results, boxes, tests=None, combined_label=None,
                                   flip_threshold=0.5, output_path=None):
    """Every misclassified sample's outcome per intervention, as a boxplot.

    The per-sample figure shows each sample's own line, which answers "did this
    one move" but not "how much does this intervention move samples in
    general". This one collapses every class into one distribution per
    intervention, so the interventions can be read against each other at a
    glance. The dashed line is the decision boundary: the dots above it are the
    samples that ended up classified correctly.

    A box holds both classes, so it cannot carry a class colour. The boxes are
    therefore left empty and each sample's dot takes the colour of its true
    class, which also shows whether one class is driving the result.

    Where `tests` is given, a bracket joins the combined intervention to each
    of its parts and carries the paired McNemar p-value, so the claim that
    doing both flips more than either alone is answered in the figure rather
    than left to the eye.

    results : DataFrame
        The intervention table.
    boxes : list of dict
        One per box, with "label", "condition" and "strength".
    tests : DataFrame or None
        The table from intervention.compare_interventions.
    combined_label : str or None
        The label in `boxes` the brackets start from. Needed with `tests`.
    flip_threshold : float
        Probability of the correct class above which a sample counts as
        flipped, for the counts under each box.
    """
    c = _INTERVENTION_COLOURS
    results = results.copy()
    results["p_after"] = np.where(results["target"] == 1, results["prob_new"],
                                  1 - results["prob_new"])

    per_box = {}
    for box in boxes:
        d = results[(results["condition"] == box["condition"])
                    & np.isclose(results["strength"], box["strength"])]
        if d.empty:
            continue
        # A control drawn many times gives one value per sample, its mean, so
        # every box holds one point per sample and the boxes stay comparable.
        per_box[box["label"]] = d.groupby(["class", "row"])[["p_after"]].mean().reset_index()
    drawn = [box for box in boxes if box["label"] in per_box]
    if not drawn:
        print("No conditions to plot the distribution of.")
        return None

    n_brackets = 0 if tests is None else len(drawn) - 1
    head = 0.1 + 0.075 * n_brackets         # room above the boxes for brackets
    fig, ax = plt.subplots(figsize=(1.9 * len(drawn) + 1.6, 5.4 + 0.5 * n_brackets))

    values, labels, dot_classes = [], [], []
    for box in drawn:
        part = per_box[box["label"]]
        values.append(part["p_after"].to_numpy())
        dot_classes.append(part["class"].to_numpy())
        # Counted off the same line the figure draws, so the label is the
        # number of dots above it.
        flipped = int((part["p_after"] >= flip_threshold).sum())
        labels.append(f"{box['label']}\n{flipped}/{len(part)} flipped")

    positions = np.arange(len(values))
    artists = ax.boxplot(values, positions=positions, widths=0.6, showfliers=False,
                         patch_artist=True, medianprops=dict(color=c["ink"], linewidth=1.4),
                         whiskerprops=dict(color=c["ink_2"], linewidth=1),
                         capprops=dict(color=c["ink_2"], linewidth=1))
    for patch in artists["boxes"]:
        patch.set_facecolor("white")
        patch.set_edgecolor(c["ink_2"])
        patch.set_linewidth(1.0)
    # The boxes rest on few samples, so every sample is drawn over them.
    rng = np.random.default_rng(0)
    for position, v, cls_of in zip(positions, values, dot_classes):
        if not len(v):
            continue
        # Without class colours there is nothing for a dot to say that the box
        # labels do not, so they all take one colour.
        dot = ([_CLASS_COLOURS.get(name, c["selected"]) for name in cls_of]
               if _CLASS_COLOURS else c["selected"])
        ax.scatter(position + rng.uniform(-0.19, 0.19, len(v)), v, s=46, c=dot,
                   alpha=0.8, edgecolors="white", linewidths=0.5, zorder=3)

    ax.axhline(0.5, color=c["ink_2"], linewidth=1, linestyle=(0, (4, 3)))
    ax.set_xticks(positions, labels, fontsize=9, color=c["ink"])
    ax.set_ylim(-0.03, 1 + head)
    ax.set_yticks(np.arange(0, 1.01, 0.25))
    _percent_axis(ax.yaxis)
    n_samples = max((len(v) for v in values), default=0)
    ax.set_title(f"misclassified samples (n={n_samples})", fontsize=11,
                 color=c["ink"], loc="left")
    _style_intervention_axes(ax, grid_axis=None)
    ax.set_ylabel("Classifier's probability of the correct class",
                  fontsize=9, color=c["ink_2"])

    if tests is not None and combined_label in per_box:
        base = [box["label"] for box in drawn].index(combined_label)
        level = 0
        # Shortest span lowest, so the brackets nest instead of crossing.
        for i, box in sorted(enumerate(drawn), key=lambda it: abs(it[0] - base)):
            if box["label"] == combined_label:
                continue
            match = tests[(tests["class"] == POOLED)
                          & (tests["comparison"] == f"{combined_label} vs {box['label']}")]
            if match.empty:
                continue
            y = 1.02 + 0.075 * level
            level += 1
            lo, hi = sorted((base, i))
            ax.plot([lo, lo, hi, hi], [y, y + 0.02, y + 0.02, y],
                    color=c["ink_2"], linewidth=1, clip_on=False)
            ax.text((lo + hi) / 2, y + 0.025, _p_stars(match["mcnemar_p_adj"].iloc[0]),
                    ha="center", va="bottom", fontsize=8.5, color=c["ink"])

    if _CLASS_COLOURS:
        # Colour means true class here, not intervention, so say so.
        handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=8,
                              color=colour, label=f"truly {name}")
                   for name, colour in _CLASS_COLOURS.items()]
        fig.legend(handles=handles, loc="lower center", frameon=False, fontsize=9,
                   ncol=len(handles), bbox_to_anchor=(0.5, 0.0))
        fig.tight_layout(rect=(0, 0.05, 1, 1))
    else:
        fig.tight_layout()
    _save(fig, output_path)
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

    # A segment is coloured by the class its features belong to: the sample's
    # own class on the left, the other one on the right. Without class colours
    # that is one colour per role, as before.
    own_colours = [_mark_colour(cls, False, c["selected"]) for cls in classes]
    other_colours = [_mark_colour(cls, True, c["wrong"]) for cls in classes]

    ax.barh(y, counts["own"], height=0.7, color=own_colours)
    ax.barh(y, counts["other"], height=0.7, left=counts["own"], color=other_colours)

    for yi, own, other, own_c, other_c in zip(
            y, counts["own"], counts["other"], own_colours, other_colours):
        if own:
            ax.annotate(f"{int(own)}", (own / 2, yi), ha="center", va="center",
                        fontsize=8.5, color=_readable_ink(own_c))
        if other:
            ax.annotate(f"{int(other)}", (own + other / 2, yi), ha="center",
                        va="center", fontsize=8.5, color=_readable_ink(other_c))

    # Right: one dot per active feature, at its activation.
    row_class = dict(zip(counts["row"], classes))
    for is_own, default in ((True, c["selected"]), (False, c["wrong"])):
        part = live[live["own"] == is_own]
        if part.empty:
            continue
        dot_colours = [_mark_colour(row_class[r], not is_own, default)
                       for r in part["row"]]
        ax2.scatter(part["level"], [y_of[r] for r in part["row"]], s=25,
                    c=dot_colours, linewidths=0, zorder=3)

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

    if _CLASS_COLOURS:
        # The segments mean the same thing in both blocks now, so name the
        # classes rather than the roles.
        handles = [Patch(facecolor=_CLASS_COLOURS[name], linewidth=0,
                         label=f"{name} features")
                   for name in _CLASS_COLOURS]
    else:
        handles = [Patch(facecolor=c["selected"], linewidth=0, label="Own class"),
                   Patch(facecolor=c["wrong"], linewidth=0, label="Opposite class")]

    fh = 0.26 * top + 2.0
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.42 / fh, 1, 1))

    _save(fig, output_path)
    plt.close(fig)
    return counts["row"].tolist()
