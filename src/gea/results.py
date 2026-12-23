import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.colors import to_rgb, LinearSegmentedColormap
import pandas as pd
import torch
from scipy.stats import fisher_exact
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import pdist
import re
from upsetplot import UpSet, from_contents
from statsmodels.stats.multitest import multipletests
import textwrap


def summarize_feature_activity(frequency, threshold=0.0001):
    frequency = frequency.detach().cpu().numpy()

    dead = frequency == 0
    rare = (frequency > 0) & (frequency < threshold)
    active = frequency > 0

    return {
        "n_features": len(frequency),
        "n_dead": int(dead.sum()),
        "pct_dead": float(dead.mean() * 100),
        "dead_features": np.flatnonzero(dead).tolist(),
        "n_rare": int(rare.sum()),
        "pct_rare": float(rare.mean() * 100),
        "rare_features": np.flatnonzero(rare).tolist(),
        "n_active": int(active.sum()),
        "pct_active": float(active.mean() * 100),
        "active_features": np.flatnonzero(active).tolist(),
    }

def plot_feature_activity_upset(
    annotation_nodes,
    feature_key="dead_features",
    split_names=("Train", "Validation", "Test"),
    title=None,
    output_path=None,
    figsize=(9, 5),
):
    """Plot an UpSet plot comparing feature activity across data splits."""

    palette = {
        "train": "#BADBC6",
        "val": "#CEAFE1",
        "test": "#F2C284"
    }
    valid_keys = {"dead_features", "rare_features", "active_features"}
    if feature_key not in valid_keys:
        raise ValueError(f"feature_key must be one of {valid_keys}")

    frequency_keys = (
        "frequency_stats_train",
        "frequency_stats_val",
        "frequency_stats_test",
    )

    summaries = {
        split: summarize_feature_activity(annotation_nodes[key])
        for split, key in zip(split_names, frequency_keys)
    }

    feature_sets = {
        split: set(summary[feature_key])
        for split, summary in summaries.items()
    }

    upset_data = from_contents(feature_sets)

    fig = plt.figure(figsize=figsize)
    upset = UpSet(
        upset_data,
        subset_size="count",
        show_counts=True,
        sort_by="cardinality",
    )
    
    axes = upset.plot(fig=fig)

    # Colour the left set-size bars
    split_palette = {
        "Train": palette["train"],
        "Validation": palette["val"],
        "Test": palette["test"],
    }

    totals_ax = axes["totals"]
    totals_ax.grid(False, axis="x")
    axes["intersections"].grid(False)

    for bar, label in zip(totals_ax.patches, totals_ax.get_yticklabels()):
        split_name = label.get_text()
        bar.set_facecolor(split_palette[split_name])
        bar.set_edgecolor("none")
        bar.set_linewidth(0)

    # Fix one-element array positions for Matplotlib compatibility
    for ax in fig.axes:
        for text in ax.findobj(match=plt.Text):
            x, y = text.get_position()

            if np.ndim(x) == 1 and len(x) == 1:
                x = x.item()

            if np.ndim(y) == 1 and len(y) == 1:
                y = y.item()

            text.set_position((x, y))

    if title is not None:
        fig.suptitle(title)

    if output_path is not None:
        fig.savefig(output_path, bbox_inches="tight", dpi=300)

    plt.show()

    return fig, summaries

def get_annotation_depth(annotation, hierarchy):
    """Return the depth of an annotation in the hierarchy."""

    def search(tree, depth=1):
        for name, children in tree.items():
            if name == annotation:
                return depth

            result = search(children, depth + 1)

            if result is not None:
                return result

        return None

    return search(hierarchy)

def is_descendant(annotation, potential_parent, separator="-->"):
    """Check whether annotation is a descendant of potential_parent."""

    annotation_parts = [
        part.strip() for part in annotation.split(separator)
    ]
    parent_parts = [
        part.strip() for part in potential_parent.split(separator)
    ]

    return (
        len(annotation_parts) > len(parent_parts)
        and annotation_parts[:len(parent_parts)] == parent_parts
    )

def build_feature_annotations(
    concept_feature_pairs,
    numeric_feature_pairs,
    min_categorical_mean=None,
    max_categorical_gap=None,
    min_categorical_test=None,
    min_numeric_mean=None,
    max_numeric_gap=None,
    min_numeric_test=None,
    hierarchy=None,
    score_decimals=4,
):
    """
    Reverse annotation-to-feature dictionaries into feature-to-annotation
    dictionaries, rank candidates, and flag better-performing features.

    Parameters
    ----------
    concept_feature_pairs : dict
        Annotation -> list of feature information dictionaries.
        Each feature dictionary contains:
            - 'feature': SAE feature index.
            - 'validation': dictionary containing validation metrics,
            including 'f1' and optionally 'threshold' and
            'threshold_proportion'.
            - 'test': dictionary containing test metrics, including 'f1'.

    numeric_feature_pairs : dict
        Numeric variable -> list of feature information dictionaries.
        Each feature dictionary contains:
            - 'feature': SAE feature index.
            - 'validation': dictionary containing the validation
            'correlation'.
            - 'test': dictionary containing the test 'correlation'.

    min_categorical_mean, max_categorical_gap, min_categorical_test :
        float or None
        Optional selection criteria for categorical annotations.
        Mean F1 is calculated across validation and test sets, while
        generalisation gap is the absolute difference between them.

    min_numeric_mean, max_numeric_gap, min_numeric_test : float or None
        Optional selection criteria for numeric annotations.
        Mean absolute correlation and generalisation gap are calculated
        using the absolute validation and test correlations.

    hierarchy : optional
        Annotation hierarchy used to prioritise more specific annotations
        when their scores are tied.

    score_decimals : int
        Number of decimal places used to identify tied scores when
        applying the annotation hierarchy.

    Returns
    -------
    dict
        SAE feature -> dictionary containing ranked categorical and
        numeric annotations. Each annotation entry includes its
        validation and test scores, mean score, generalisation gap,
        acceptance status, rank and additional notes.
    """

    candidates = {}

    def add_candidate(feature, entry):
        candidates.setdefault(feature, []).append(entry)

    def passes_filters(mean, gap, test_score, min_mean, max_gap, min_test):
        if not np.isfinite(mean) or not np.isfinite(gap):
            return False
        if min_mean is not None and mean < min_mean:
            return False
        if max_gap is not None and gap > max_gap:
            return False
        if min_test is not None:
            if not np.isfinite(test_score) or test_score < min_test:
                return False
        return True

    # Categorical annotations    
    for annotation, feature_list in concept_feature_pairs.items():
        for info in feature_list:
            feature = info["feature"]

            val = info.get("validation", {}).get("f1", np.nan)
            test = info.get("test", {}).get("f1", np.nan)

            val = float(val)
            test = float(test)

            if np.isfinite(val) and np.isfinite(test):
                mean = (val + test) / 2
                gap = abs(val - test)
            else:
                mean = np.nan
                gap = np.nan

            accepted = passes_filters(
                mean,
                gap,
                test,
                min_categorical_mean,
                max_categorical_gap,
                min_categorical_test,
            )

            add_candidate(feature, {
                "annotation": annotation,
                "type": "categorical",
                "validation_score": val,
                "test_score": test,
                "mean_score": mean,
                "generalisation_gap": gap,
                "threshold": info.get("validation", {}).get("threshold"),
                "threshold_proportion": info.get(
                    "validation", {}
                ).get("threshold_proportion"),
                "accepted": accepted,
                "notes": [],
            })

    
    # Numeric annotations
    for annotation, feature_list in numeric_feature_pairs.items():
        for info in feature_list:
            feature = info["feature"]

            val = float(
                info.get("validation", {}).get("correlation", np.nan)
            )
            test = float(
                info.get("test", {}).get("correlation", np.nan)
            )

            # Rank correlations by magnitude, retaining their signs.
            if np.isfinite(val) and np.isfinite(test):
                mean = (abs(val) + abs(test)) / 2
                gap = abs(abs(val) - abs(test))
            else:
                mean = np.nan
                gap = np.nan

            accepted = passes_filters(
                mean,
                gap,
                abs(test) if np.isfinite(test) else np.nan,
                min_numeric_mean,
                max_numeric_gap,
                min_numeric_test,
            )

            notes = []
            if (
                np.isfinite(val)
                and np.isfinite(test)
                and val * test < 0
            ):
                notes.append(
                    "Validation and test correlations have "
                    "opposite directions."
                )

            add_candidate(feature, {
                "annotation": annotation,
                "type": "numeric",
                "validation_score": val,
                "test_score": test,
                "mean_score": mean,
                "generalisation_gap": gap,
                "accepted": accepted,
                "notes": notes,
            })

    # Compare each annotation across all SAE features
    best_feature_per_annotation = {}

    for feature, entries in candidates.items():
        for entry in entries:
            if not entry["accepted"]:
                continue
            if not np.isfinite(entry["mean_score"]):
                continue

            key = (entry["type"], entry["annotation"])
            current_best = best_feature_per_annotation.get(key)

            if (
                current_best is None
                or entry["mean_score"] > current_best["mean_score"]
            ):
                best_feature_per_annotation[key] = {
                    "feature": feature,
                    "mean_score": entry["mean_score"],
                }

    for feature, entries in candidates.items():
        for entry in entries:
            key = (entry["type"], entry["annotation"])
            best = best_feature_per_annotation.get(key)

            if best is not None and best["feature"] != feature:
                if best["mean_score"] > entry["mean_score"]:
                    entry["notes"].append(
                        f"Feature {best['feature']} represents this "
                        f"annotation better (mean score "
                        f"{best['mean_score']:.3f} vs "
                        f"{entry['mean_score']:.3f})."
                    )
                    entry["best_other_feature"] = best["feature"]
                else:
                    entry["best_other_feature"] = None
            else:
                entry["best_other_feature"] = None

    # Rank separately by annotation type within each feature
    feature_annotations = {}

    for feature, entries in candidates.items():
        feature_annotations[feature] = {}

        for annotation_type in ("categorical", "numeric"):
            selected = [
                entry for entry in entries
                if entry["type"] == annotation_type
            ]

            selected.sort(
                key=lambda entry: (
                    entry["accepted"],
                    entry["mean_score"]
                    if np.isfinite(entry["mean_score"])
                    else -np.inf,
                ),
                reverse=True,
            )
            
            if hierarchy is not None:
                i = 0
                while i < len(selected):
                    if not np.isfinite(selected[i]["mean_score"]):
                        i += 1
                        continue

                    score = round(
                        selected[i]["mean_score"],
                        score_decimals,
                    )

                    # Find annotations with the same rounded score
                    tied = []
                    j = i

                    while (
                        j < len(selected)
                        and np.isfinite(selected[j]["mean_score"])
                        and round(
                            selected[j]["mean_score"],
                            score_decimals,
                        ) == score
                    ):
                        tied.append(selected[j])
                        j += 1

                    # Prioritise descendants over their ancestors
                    for entry in tied:
                        annotation = entry["annotation"]

                        entry["_specificity_priority"] = sum(
                            is_descendant(
                                other["annotation"],
                                annotation,
                            )
                            for other in tied
                            if other is not entry
                        )


                    tied.sort(
                        key=lambda entry: entry["_specificity_priority"],
                        reverse=True,
                    )

                    selected[i:j] = tied

                    i = j

            for rank, entry in enumerate(selected, start=1):
                entry["rank"] = rank
                entry.pop("_specificity_priority", None)

            feature_annotations[feature][annotation_type] = selected

    return feature_annotations

def plot_top_feature_annotations(
    feature_annotations,
    annotation_type,
    title,
    top_k=20,
    path=None,
):

    candidates = []

    for feature, annotations in feature_annotations.items():
        entries = [
            item for item in annotations[annotation_type]
            if item["accepted"]
            and np.isfinite(item["validation_score"])
            and np.isfinite(item["test_score"])
        ]

        entries.sort(
            key=lambda item: item["mean_score"],
            reverse=True,
        )

        if entries:
            candidates.append({
                "feature": feature,
                "entries": entries,
            })

    # Process features from highest to lowest best-candidate mean score.
    candidates.sort(
        key=lambda item: item["entries"][0]["mean_score"],
        reverse=True,
    )

    # Assign each annotation to only one feature.
    used_annotations = set()
    results = []

    for item in candidates:
        best = next(
            (
                entry for entry in item["entries"]
                if entry["annotation"] not in used_annotations
            ),
            None,
        )

        if best is None:
            continue

        used_annotations.add(best["annotation"])

        results.append({
            "feature": item["feature"],
            "annotation": best["annotation"],
            "validation": best["validation_score"],
            "test": best["test_score"],
            "mean": best["mean_score"],
        })

        if len(results) >= top_k:
            break

    if not results:
        print(f"No accepted {annotation_type} annotations found.")
        return

    # Highest-ranked feature at the top.
    results.sort(
        key=lambda item: item["validation"],
        reverse=True,
    )
    results.reverse()

    labels = [
        f"F{r['feature']}: {r['annotation']}"
        for r in results
    ]

    y = np.arange(len(results))

    validation = [r["validation"] for r in results]
    test = [r["test"] for r in results]

    fig, ax = plt.subplots(
        figsize=(11, max(6, len(results) * 0.45))
    )

    lightorange = "#F2C284"
    purple = "#CEAFE1"
    background = (0.92, 0.92, 0.92)

    bar_height = 0.25
    offset = 0.17
    radius = 0.05

    max_value = max(
        max(
            abs(v) if annotation_type == "numeric" else v
            for v in validation + test
        ),
        1.0,
    )

    def add_rounded_bar(y_pos, value, color):
        # Background track.
        rgb = to_rgb(color)
        ax.add_patch(
            FancyBboxPatch(
                (0, y_pos - bar_height / 2),
                max_value,
                bar_height,
                boxstyle=f"round,pad=0,rounding_size={radius}",
                facecolor=background,
                edgecolor="none",
                zorder=1,
            )
        )

        negative = annotation_type == "numeric" and value < 0

        # Actual score.
        ax.add_patch(
            FancyBboxPatch(
                (0, y_pos - bar_height / 2),
                abs(value) if annotation_type == "numeric" else value,
                bar_height,
                boxstyle=f"round,pad=0,rounding_size={radius}",
                facecolor=(*rgb, 1.0),
                #edgecolor=(*rgb, 1.0),
                edgecolor="#817D7D" if negative else color,
                hatch="///" if negative else None,
                zorder=2,
            )
        )
        
        ax.text(
            1.015,
            y_pos,
            f"{value:.2f}",
            va="center",
            ha="left",
            fontsize=9,
            zorder=3,
        )

    for i, (val, tst) in enumerate(zip(validation, test)):

        add_rounded_bar(
            i + offset,
            val,
            lightorange,
        )

        add_rounded_bar(
            i - offset,
            tst,
            purple,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels)

    ax.set_xlabel(
        "F1 score"
        if annotation_type == "categorical"
        else "Absolute Spearman correlation"
    )

    ax.set_title(
        title
    )

    ax.set_xlim(0, max_value * 1.05)
    ax.set_ylim(-0.5, len(results) - 0.5)

    legend_handles=[
        Patch(facecolor=lightorange, alpha=1, label="Validation"),
        Patch(facecolor=purple, alpha=1, label="Test"),
    ]

    has_negative = (
        annotation_type == "numeric"
        and any(v < 0 for v in validation + test)
    )

    if has_negative:
        legend_handles.append(
            Patch(
                facecolor="white",
                edgecolor="#817D7D",
                hatch="///",
                label="Negative correlation",
            )
        )

    ax.legend(
        handles=legend_handles,
        loc="lower right",
        bbox_to_anchor=(0.95, 0.01)
    )

    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)

    # Remove unnecessary borders.
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)

    fig.tight_layout()

    if path is not None:
        fig.savefig(path, bbox_inches="tight", dpi=300)

    plt.show()
    plt.close(fig)


def _calculate_numeric_feature_metrics(
    class_activations,
    feature_annotations,
    class_names=None,
    positive_label=1,
    accepted_only=True,
):
    """
    Calculate groupwise correlation metrics for numerically
    annotated SAE features.
    """

    if class_names is None:
        class_names = {0: "class_0", 1: "class_1"}

    if len(class_names) != 2 or positive_label not in class_names:
        raise ValueError("Exactly two classes must be provided.")

    negative_label = next(
        label for label in class_names if label != positive_label
    )

    positive_name = class_names[positive_label]
    negative_name = class_names[negative_label]

    group_names = [
        f"correct_{positive_name}",
        f"misclassified_{positive_name}",
        f"correct_{negative_name}",
        f"misclassified_{negative_name}",
    ]

    correlations_by_group = class_activations.get(
        "numeric_correlations_by_group"
    )

    if correlations_by_group is None:
        raise ValueError(
            "numeric_correlations_by_group is missing from "
            "class_activations."
        )

    # ---------------------------------------------------------
    # 1. Select the best eligible numeric annotation per feature.
    # ---------------------------------------------------------

    best_annotations = {}

    for feature_id, annotation_groups in feature_annotations.items():

        candidates = annotation_groups.get("numeric", [])

        candidates = sorted(
            candidates,
            key=lambda ann: ann.get("rank", float("inf")),
        )

        candidates = [
            ann for ann in candidates
            if not accepted_only or ann.get("accepted", False)
        ]

        if not candidates:
            continue

        best = candidates[0]

        best_annotations[int(feature_id)] = {
            "annotation": best["annotation"],
            "validation_score": best.get("validation_score"),
            "test_score": best.get("test_score"),
            "mean_score": best.get("mean_score"),
            "generalisation_gap": best.get("generalisation_gap"),
            "best_other_feature": best.get("best_other_feature"),
        }

    if not best_annotations:
        raise ValueError("No eligible numeric annotations found.")

    # ---------------------------------------------------------
    # 2. Calculate metrics from the groupwise correlations.
    # ---------------------------------------------------------

    feature_rows = []

    for feature_id, annotation_info in best_annotations.items():

        annotation = str(annotation_info["annotation"])

        feature_correlations = correlations_by_group.get(
            feature_id,
            {},
        )

        annotation_correlations = feature_correlations.get(
            annotation,
            {},
        )

        correlations = {}
        group_sizes = {}

        for group_name in group_names:

            result = annotation_correlations.get(group_name, {})

            # Accept either a dictionary containing correlation/n
            # or a plain correlation value.
            if isinstance(result, dict):
                correlation = result.get("correlation", np.nan)
                n = result.get("n", np.nan)
            else:
                correlation = result
                n = np.nan

            correlations[group_name] = (
                float(correlation)
                if correlation is not None
                and np.isfinite(correlation)
                else np.nan
            )

            group_sizes[group_name] = n

        # -----------------------------------------------------
        # A. Difference between correctly classified classes.
        # -----------------------------------------------------

        positive_corr = correlations[f"correct_{positive_name}"]
        negative_corr = correlations[f"correct_{negative_name}"]

        class_correlation_difference = (
            positive_corr - negative_corr
            if np.isfinite(positive_corr)
            and np.isfinite(negative_corr)
            else np.nan
        )

        # Average absolute correlation across the four groups.
        valid_correlations = [
            abs(value)
            for value in correlations.values()
            if np.isfinite(value)
        ]

        mean_absolute_correlation = (
            float(np.mean(valid_correlations))
            if valid_correlations else np.nan
        )

        # -----------------------------------------------------
        # B. Differences associated with misclassification.
        # -----------------------------------------------------

        positive_error_difference = (
            correlations[f"misclassified_{positive_name}"]
            - positive_corr
            if (
                np.isfinite(
                    correlations[f"misclassified_{positive_name}"]
                )
                and np.isfinite(positive_corr)
            )
            else np.nan
        )

        negative_error_difference = (
            correlations[f"misclassified_{negative_name}"]
            - negative_corr
            if (
                np.isfinite(
                    correlations[f"misclassified_{negative_name}"]
                )
                and np.isfinite(negative_corr)
            )
            else np.nan
        )

        # -----------------------------------------------------
        # C. Store metrics.
        # -----------------------------------------------------

        row = {
            "feature_id": feature_id,
            "annotation": annotation,

            "validation_score": annotation_info["validation_score"],
            "test_score": annotation_info["test_score"],
            "mean_score": annotation_info["mean_score"],
            "generalisation_gap": annotation_info["generalisation_gap"],

            "class_correlation_difference": (
                class_correlation_difference
            ),
            "absolute_class_correlation_difference": (
                abs(class_correlation_difference)
                if np.isfinite(class_correlation_difference)
                else np.nan
            ),
            "mean_absolute_correlation": mean_absolute_correlation,

            "positive_error_correlation_difference": (
                positive_error_difference
            ),
            "negative_error_correlation_difference": (
                negative_error_difference
            ),
        }

        for group_name in group_names:
            row[f"{group_name}_correlation"] = (
                correlations[group_name]
            )
            row[f"{group_name}_n"] = group_sizes[group_name]

        feature_rows.append(row)

    if not feature_rows:
        raise ValueError("No valid numeric features were found.")

    features = pd.DataFrame(feature_rows)

    return {
        "metadata": {
            "annotation_type": "numeric",
            "class_names": class_names,
            "positive_label": positive_label,
            "negative_label": negative_label,
            "group_names": group_names,
        },
        "features": features,
    }


def calculate_feature_metrics(
    class_activations,
    feature_annotations,
    class_names=None,
    positive_label=1,
    probability_threshold=0.5,
    accepted_only=True,
    threshold_key="threshold",
    activation_thresholds=(0, 0.15, 0.5, 0.6, 0.8),
    annotation_type = "categorical",
):
    """
    Calculate activation, class discrimination and misclassification
    metrics for every eligible annotated SAE feature.

    No features are removed based on activation prevalence.

    Returns
    -------
    dict
        {
            "metadata": dict,
            "features": pd.DataFrame,
            "activation_profiles": dict,
        }
    """

    if annotation_type == "categorical":

        if class_names is None:
            class_names = {0: "class_0", 1: "class_1"}

        if len(class_names) != 2 or positive_label not in class_names:
            raise ValueError("Exactly two classes must be provided.")

        negative_label = next(
            label for label in class_names if label != positive_label
        )

        positive_name = class_names[positive_label]
        negative_name = class_names[negative_label]

        group_names = [
            f"correct_{positive_name}",
            f"misclassified_{positive_name}",
            f"correct_{negative_name}",
            f"misclassified_{negative_name}",
        ]

        # ---------------------------------------------------------
        # 1. Select the best eligible annotation for each feature.
        # ---------------------------------------------------------

        best_annotations = {}

        for feature_id, annotation_groups in feature_annotations.items():

            candidates = annotation_groups.get("categorical", [])

            candidates = sorted(
                candidates,
                key=lambda ann: ann.get("rank", float("inf")),
            )

            candidates = [
                ann for ann in candidates
                if (
                    not accepted_only or ann.get("accepted", False)
                )
                and ann.get(threshold_key) is not None
            ]

            if not candidates:
                continue

            best = candidates[0]

            best_annotations[int(feature_id)] = {
                "annotation": best["annotation"],
                "threshold": float(best[threshold_key]),
                "validation_score": best.get("validation_score"),
                "test_score": best.get("test_score"),
                "mean_score": best.get("mean_score"),
                "generalisation_gap": best.get("generalisation_gap"),
                "best_other_feature": best.get("best_other_feature"),
            }

        if not best_annotations:
            raise ValueError("No eligible categorical annotations found.")

        # ---------------------------------------------------------
        # 2. Load activations and normalise using training maxima.
        # ---------------------------------------------------------

        train_maxima = torch.as_tensor(
            class_activations["train_feature_maxima"]
        ).float().cpu().numpy().reshape(-1)

        activation_rows = []
        targets = []
        predictions = []

        for record in class_activations["results"].values():

            activation = torch.as_tensor(
                record["activations"]
            ).float().cpu().numpy().reshape(-1)

            if len(activation) != len(train_maxima):
                raise ValueError(
                    "Activation vector and training maxima have "
                    "different lengths."
                )

            activation_rows.append(activation)
            targets.append(int(record["target"]))
            predictions.append(float(record["prediction"]))

        if not activation_rows:
            raise ValueError("No sample activations found.")

        activations = np.asarray(activation_rows)
        targets = np.asarray(targets)
        predictions = np.asarray(predictions)

        if not np.isfinite(predictions).all():
            raise ValueError("Predictions contain non-finite values.")

        if not np.isin(targets, list(class_names)).all():
            raise ValueError("Unknown target labels found.")

        valid_maxima = (
            np.isfinite(train_maxima) & (train_maxima > 0)
        )

        normalized = np.full_like(activations, np.nan, dtype=float)

        normalized[:, valid_maxima] = (
            activations[:, valid_maxima]
            / train_maxima[valid_maxima]
        )

        # ---------------------------------------------------------
        # 3. Identify correctly classified and misclassified samples.
        # ---------------------------------------------------------

        predicted_labels = np.where(
            predictions >= probability_threshold,
            positive_label,
            negative_label,
        )

        correct = targets == predicted_labels
        misclassified = ~correct

        group_masks = {
            f"correct_{positive_name}": (
                correct & (targets == positive_label)
            ),
            f"misclassified_{positive_name}": (
                misclassified & (targets == positive_label)
            ),
            f"correct_{negative_name}": (
                correct & (targets == negative_label)
            ),
            f"misclassified_{negative_name}": (
                misclassified & (targets == negative_label)
            ),
        }

        group_activations = {
            name: normalized[mask]
            for name, mask in group_masks.items()
        }

        group_sizes = {
            name: int(mask.sum())
            for name, mask in group_masks.items()
        }

        if (
            group_sizes[f"correct_{positive_name}"] == 0
            or group_sizes[f"correct_{negative_name}"] == 0
        ):
            raise ValueError(
                "Both classes must contain correctly classified samples."
            )

        # ---------------------------------------------------------
        # 4. Prepare annotation prevalence.
        # ---------------------------------------------------------

        annotation_prevalence = class_activations.get(
            "annotation_prevalence"
        )

        if annotation_prevalence is not None:
            if not isinstance(annotation_prevalence, pd.DataFrame):
                annotation_prevalence = pd.DataFrame(
                    annotation_prevalence
                )

        # ---------------------------------------------------------
        # 5. Calculate metrics for every eligible feature.
        # ---------------------------------------------------------

        feature_rows = []
        activation_profiles = {}

        suffixes = [
            f"_{name}" for name in class_names.values()
        ]

        for feature_id, annotation_info in best_annotations.items():

            if (
                feature_id < 0
                or feature_id >= len(train_maxima)
                or not valid_maxima[feature_id]
            ):
                continue

            threshold = annotation_info["threshold"]

            # Extract finite activation values for each group.
            group_values = {
                name: values[:, feature_id][
                    np.isfinite(values[:, feature_id])
                ]
                for name, values in group_activations.items()
            }

            sizes = {
                name: len(values)
                for name, values in group_values.items()
            }

            # Count active samples at annotation-specific threshold.
            active_counts = {
                name: int((values > threshold).sum())
                for name, values in group_values.items()
            }

            # Activation frequencies.
            frequencies = {
                name: (
                    active_counts[name] / sizes[name]
                    if sizes[name] > 0 else np.nan
                )
                for name in group_names
            }

            # Total counts.
            n_active = sum(active_counts.values())

            n_active_correct = (
                active_counts[f"correct_{positive_name}"]
                + active_counts[f"correct_{negative_name}"]
            )

            n_active_misclassified = (
                active_counts[f"misclassified_{positive_name}"]
                + active_counts[f"misclassified_{negative_name}"]
            )

            n_active_positive = (
                active_counts[f"correct_{positive_name}"]
                + active_counts[f"misclassified_{positive_name}"]
            )

            n_active_negative = (
                active_counts[f"correct_{negative_name}"]
                + active_counts[f"misclassified_{negative_name}"]
            )

            # -----------------------------------------------------
            # A. Class discrimination metrics.
            # -----------------------------------------------------

            fp = frequencies[f"correct_{positive_name}"]
            fn = frequencies[f"correct_{negative_name}"]

            frequency_difference = fp - fn
            absolute_frequency_difference = abs(frequency_difference)

            specificity_score = (
                absolute_frequency_difference / (fp + fn)
                if (fp + fn) > 0 else np.nan
            )

            balanced_accuracy = (
                fp + (1 - fn)
            ) / 2

            # Fisher's exact test: correct positive vs correct negative.
            class_table = [
                [
                    active_counts[f"correct_{positive_name}"],
                    sizes[f"correct_{positive_name}"]
                    - active_counts[f"correct_{positive_name}"],
                ],
                [
                    active_counts[f"correct_{negative_name}"],
                    sizes[f"correct_{negative_name}"]
                    - active_counts[f"correct_{negative_name}"],
                ],
            ]

            class_odds_ratio, class_p_value = fisher_exact(
                class_table,
                alternative="two-sided",
            )

            # -----------------------------------------------------
            # B. Misclassification-related metrics.
            # -----------------------------------------------------

            positive_error_difference = (
                frequencies[f"misclassified_{positive_name}"] - fp
                if sizes[f"misclassified_{positive_name}"] > 0
                else np.nan
            )

            negative_error_difference = (
                frequencies[f"misclassified_{negative_name}"] - fn
                if sizes[f"misclassified_{negative_name}"] > 0
                else np.nan
            )

            # Fisher tests within each true class:
            # Misclassified vs correctly classified samples.

            error_results = {}

            for class_name in [positive_name, negative_name]:

                correct_group = f"correct_{class_name}"
                error_group = f"misclassified_{class_name}"

                if (
                    sizes[correct_group] == 0
                    or sizes[error_group] == 0
                ):
                    error_results[class_name] = {
                        "odds_ratio": np.nan,
                        "p_value": np.nan,
                    }
                    continue

                error_table = [
                    [
                        active_counts[error_group],
                        sizes[error_group] - active_counts[error_group],
                    ],
                    [
                        active_counts[correct_group],
                        sizes[correct_group] - active_counts[correct_group],
                    ],
                ]

                odds_ratio, p_value = fisher_exact(
                    error_table,
                    alternative="two-sided",
                )

                error_results[class_name] = {
                    "odds_ratio": odds_ratio,
                    "p_value": p_value,
                }

            # -----------------------------------------------------
            # C. Precision.
            # -----------------------------------------------------

            precisions = {
                name: (
                    active_counts[name] / n_active
                    if n_active > 0 else np.nan
                )
                for name in group_names
            }

            precision_difference = (
                precisions[f"correct_{positive_name}"]
                - precisions[f"correct_{negative_name}"]
            )

            # -----------------------------------------------------
            # D. Annotation prevalence.
            # -----------------------------------------------------

            annotation = str(annotation_info["annotation"])

            annotation_name = annotation

            for suffix in suffixes:
                if annotation_name.endswith(suffix):
                    annotation_name = annotation_name[:-len(suffix)]
                    break

            prevalence = {}

            if (
                annotation_prevalence is not None
                and annotation_name in annotation_prevalence.index
            ):
                prevalence_row = annotation_prevalence.loc[
                    annotation_name
                ]

                if isinstance(prevalence_row, pd.DataFrame):
                    prevalence_row = prevalence_row.iloc[0]

                prevalence = {
                    name: prevalence_row.get(name, np.nan)
                    for name in group_names
                }
            else:
                prevalence = {
                    name: np.nan for name in group_names
                }

            # -----------------------------------------------------
            # E. Activation profiles at all plotting thresholds.
            # -----------------------------------------------------

            profiles = {}

            for name in group_names:

                values = group_values[name]

                profiles[name] = [
                    float(np.mean(values > t))
                    if len(values) > 0 else np.nan
                    for t in activation_thresholds
                ]

            activation_profiles[int(feature_id)] = profiles

            # -----------------------------------------------------
            # F. Store all metrics.
            # -----------------------------------------------------

            row = {
                "feature_id": int(feature_id),
                "annotation": annotation,
                "annotation_name": annotation_name,
                "annotation_threshold": threshold,

                "validation_score": annotation_info["validation_score"],
                "test_score": annotation_info["test_score"],
                "mean_score": annotation_info["mean_score"],
                "generalisation_gap": annotation_info["generalisation_gap"],

                "n_active": n_active,
                "n_inactive": sum(sizes.values()) - n_active,
                "n_active_correct": n_active_correct,
                "n_active_misclassified": n_active_misclassified,
                "n_active_positive": n_active_positive,
                "n_active_negative": n_active_negative,

                "frequency_difference": frequency_difference,
                "absolute_frequency_difference": absolute_frequency_difference,
                "specificity_score": specificity_score,
                "balanced_accuracy": balanced_accuracy,

                "odds_ratio": class_odds_ratio,
                "fisher_p_value": class_p_value,

                "precision_difference": precision_difference,

                "positive_error_frequency_difference": positive_error_difference,
                "negative_error_frequency_difference": negative_error_difference,

                "positive_error_odds_ratio": error_results[
                    positive_name
                ]["odds_ratio"],
                "positive_error_p_value": error_results[
                    positive_name
                ]["p_value"],

                "negative_error_odds_ratio": error_results[
                    negative_name
                ]["odds_ratio"],
                "negative_error_p_value": error_results[
                    negative_name
                ]["p_value"],
            }

            for name in group_names:

                row[f"{name}_frequency"] = frequencies[name]
                row[f"{name}_precision"] = precisions[name]
                row[f"{name}_n_active"] = active_counts[name]
                row[f"{name}_n"] = sizes[name]
                row[f"{name}_annotation_prevalence"] = prevalence[name]

            feature_rows.append(row)

        if not feature_rows:
            raise ValueError("No valid annotated features were found.")

        features = pd.DataFrame(feature_rows)

        # ---------------------------------------------------------
        # 6. Multiple-testing correction.
        # ---------------------------------------------------------

        def add_fdr(p_column, q_column):

            valid = features[p_column].notna() & np.isfinite(
                features[p_column].astype(float)
            )

            features[q_column] = np.nan

            if valid.any():

                features.loc[valid, q_column] = multipletests(
                    features.loc[valid, p_column].astype(float),
                    method="fdr_bh",
                )[1]

        # Separate correction families.
        add_fdr("fisher_p_value", "fdr_p_value")
        add_fdr("positive_error_p_value", "positive_error_fdr")
        add_fdr("negative_error_p_value", "negative_error_fdr")

        metrics =  {
            "metadata": {
                "class_names": class_names,
                "positive_label": positive_label,
                "negative_label": negative_label,
                "probability_threshold": probability_threshold,
                "threshold_key": threshold_key,
                "activation_thresholds": list(activation_thresholds),
                "group_names": group_names,
            },
            "features": features,
            "activation_profiles": activation_profiles,
        }
    elif annotation_type == "numeric":
        metrics = _calculate_numeric_feature_metrics(
            class_activations=class_activations,
            feature_annotations=feature_annotations,
            class_names=class_names,
            positive_label=positive_label,
            accepted_only=accepted_only,
        )

    else:
        raise ValueError(
            "annotation_type must be 'categorical' or 'numeric'."
        )

    metrics["metadata"]["annotation_type"] = annotation_type

    return metrics



def select_features(
    metrics,
    ranking_metric=None,
    top_k=10,
    ascending=None,
    min_active=None,
    min_active_correct=None,
    max_fdr=None,
    class_direction="both",
    min_group_n=None,
):
    """
    Select and rank features from a calculated metrics object.
    """

    features = metrics["features"].copy()
    annotation_type = metrics["metadata"]["annotation_type"]

    if annotation_type == "categorical":

        if ranking_metric is None:
            ranking_metric = "absolute_frequency_difference"

        if ranking_metric not in features.columns:
            raise ValueError(
                f"Unknown ranking metric: {ranking_metric}"
            )

        if min_active is not None:
            features = features[
                features["n_active"] >= min_active
            ]

        if min_active_correct is not None:
            features = features[
                features["n_active_correct"] >= min_active_correct
            ]

        if max_fdr is not None:
            features = features[
                features["fdr_p_value"].notna()
                & (features["fdr_p_value"] <= max_fdr)
            ]

        if class_direction == "positive":
            features = features[
                features["frequency_difference"] > 0
            ]

        elif class_direction == "negative":
            features = features[
                features["frequency_difference"] < 0
            ]

        elif class_direction != "both":
            raise ValueError(
                "class_direction must be 'both', 'positive' or 'negative'."
            )

        if ascending is None:
            ascending = ranking_metric in {
                "fdr_p_value",
                "fisher_p_value",
            }

        sort_columns = [ranking_metric]
        sort_order = [ascending]

        if (
            ranking_metric != "fdr_p_value"
            and "fdr_p_value" in features.columns
        ):
            sort_columns.append("fdr_p_value")
            sort_order.append(True)

    elif annotation_type == "numeric":

        if ranking_metric is None:
            ranking_metric = "absolute_class_correlation_difference"

        if ranking_metric not in features.columns:
            raise ValueError(
                f"Unknown ranking metric: {ranking_metric}"
            )

        if min_group_n is not None:
            group_n_columns = [
                column for column in features.columns
                if column.endswith("_n")
                and column != "n_active"
            ]

            for column in group_n_columns:
                features = features[
                    features[column].isna()
                    | (features[column] >= min_group_n)
                ]

        if ascending is None:
            ascending = False

        sort_columns = [ranking_metric]
        sort_order = [ascending]

        if class_direction == "positive":
            features = features[
                features["class_correlation_difference"] > 0
            ]

        elif class_direction == "negative":
            features = features[
                features["class_correlation_difference"] < 0
            ]

        elif class_direction != "both":
            raise ValueError(
                "class_direction must be 'both', 'positive' or 'negative'."
            )

    else:
        raise ValueError(
            f"Unknown annotation type: {annotation_type}"
        )

    features = features.dropna(subset=[ranking_metric])

    features = features.sort_values(
        sort_columns,
        ascending=sort_order,
        na_position="last",
    )

    return features.head(top_k).reset_index(drop=True)

def _plot_numeric_features(
    metrics,
    selected_features,
    figsize_per_feature=(16, 0.4),
    output_path=None,
):
    """
    Plot groupwise Spearman correlations for selected numeric features
    in a single dot plot.

    Correctly classified correlations are connected by a solid line.
    Misclassified correlations are connected by a dashed line.
    """

    group_offset = 0.4

    if selected_features.empty:
        raise ValueError("No features selected for plotting.")

    metadata = metrics["metadata"]

    positive_name = metadata["class_names"][
        metadata["positive_label"]
    ]

    negative_name = metadata["class_names"][
        metadata["negative_label"]
    ]

    positive_colour = "#CEAFE1"
    negative_colour = "#BADBC6"

    group_names = metadata["group_names"]

    correct_positive = f"correct_{positive_name}"
    correct_negative = f"correct_{negative_name}"
    error_positive = f"misclassified_{positive_name}"
    error_negative = f"misclassified_{negative_name}"

    n_features = len(selected_features)

    fig, ax = plt.subplots(
        figsize=(
            figsize_per_feature[0],
            figsize_per_feature[1] * n_features,
        )
    )

    y_positions = np.arange(n_features)

    # Plot each feature.
    annotations = []
    for plot_idx, (_, row) in enumerate(
        selected_features.iterrows()
    ):

        y = y_positions[plot_idx]

        # Correctly classified samples.
        correct_values = {
            positive_name: row[f"{correct_positive}_correlation"],
            negative_name: row[f"{correct_negative}_correlation"],
        }

        if all(pd.notna(v) for v in correct_values.values()):
            correct_y = y - group_offset / 2
            ax.plot(
                [
                    correct_values[positive_name],
                    correct_values[negative_name],
                ],
                [correct_y, correct_y],
                color="grey",
                linewidth=1.2,
                zorder=1,
            )

        # Misclassified samples.
        error_values = {
            positive_name: row[f"{error_positive}_correlation"],
            negative_name: row[f"{error_negative}_correlation"],
        }

        if all(pd.notna(v) for v in error_values.values()):

            error_y = y + group_offset / 2
            ax.plot(
                [
                    error_values[positive_name],
                    error_values[negative_name],
                ],
                [error_y, error_y],
                color="grey",
                linewidth=1.2,
                linestyle="--",
                zorder=1,
            )

        # Plot individual correlations.
        for group_name, colour, marker, offset in [
            (correct_positive, positive_colour, "o", -group_offset / 2),
            (correct_negative, negative_colour, "o", -group_offset / 2),
            (error_positive, positive_colour, "s", group_offset / 2),
            (error_negative, negative_colour, "s", group_offset / 2),
        ]:

            correlation = row[f"{group_name}_correlation"]
            n = row.get(f"{group_name}_n", np.nan)

            if pd.isna(correlation):
                continue

            ax.scatter(
                correlation,
                y + offset,
                color=colour,
                marker=marker,
                s=65,
                edgecolor="grey",
                linewidth=0.8,
                zorder=3,
            )

            if pd.notna(n):
                annotations.append({
                    "x": correlation,
                    "y": y + offset,
                    "text": f"n={int(n)}",
                    "feature_idx": plot_idx,
                    "group_name": group_name,
                })

    for i, y in enumerate(y_positions):
        if i % 2 == 0:
            ax.axhspan(
                y - 0.5,
                y + 0.5,
                color="#EBE0E0",
                alpha=0.7,
                zorder=0,
            )

    # Feature labels.
    labels = [
        textwrap.fill(
            f'{int(row["feature_id"])}: {row["annotation"]}',
            width=25,
        )
        for _, row in selected_features.iterrows()
    ]


    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()

    ax.axvline(
        0,
        color="black",
        linewidth=0.8,
        linestyle="--",
        zorder=0,
    )

    ax.set_xlim(-1.25, 1.25)
    ax.set_xlabel("Spearman correlation")
    ax.set_ylabel("SAE feature")
    ax.set_title("Numeric annotation correlations across classification groups")

    ax.grid(
        axis="x",
        linestyle=":",
        alpha=0.4,
    )

    ax.set_axisbelow(True)

    from matplotlib.lines import Line2D

    legend_handles = [
        Line2D(
            [0], [0],
            marker="o",
            color="grey",
            markerfacecolor="white",
            markeredgecolor="grey",
            linestyle="-",
            label="Correctly classified",
        ),
        Line2D(
            [0], [0],
            marker="s",
            color="grey",
            markerfacecolor="white",
            markeredgecolor="grey",
            linestyle="--",
            label="Misclassified",
        ),
        Line2D(
            [0], [0],
            marker="o",
            color="none",
            markerfacecolor=positive_colour,
            markeredgecolor="grey",
            label=positive_name,
        ),
        Line2D(
            [0], [0],
            marker="o",
            color="none",
            markerfacecolor=negative_colour,
            markeredgecolor="grey",
            label=negative_name,
        ),
    ]

    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=2,
        frameon=False,
    )

    fig.subplots_adjust(
        left=0.25,
        right=0.98,
        top=0.92,
        bottom=0.18,
    )

    # Add sample size labels, alternating between left and right.
    annotations.sort(key=lambda item: item["y"])

    # Add sample size labels according to relative correlation values.
    for feature_idx in range(n_features):

        feature_annotations = [
            item for item in annotations
            if item["feature_idx"] == feature_idx
        ]

        # Process correctly classified and misclassified separately.
        for group_type in ["correct", "misclassified"]:

            group_annotations = [
                item for item in feature_annotations
                if item["group_name"].startswith(group_type)
            ]

            # Sort from lowest to highest correlation.
            group_annotations.sort(key=lambda item: item["x"])

            for i, item in enumerate(group_annotations):

                if i == 0:
                    # Lower correlation: label on the left.
                    xytext = (-8, 0)
                    ha = "right"
                else:
                    # Higher correlation: label on the right.
                    xytext = (8, 0)
                    ha = "left"

                ax.annotate(
                    item["text"],
                    (item["x"], item["y"]),
                    xytext=xytext,
                    textcoords="offset points",
                    ha=ha,
                    va="center",
                    fontsize=7,
                )


    if output_path is not None:
        fig.savefig(
            output_path,
            bbox_inches="tight",
            dpi=300,
        )

    plt.show()
    plt.close(fig)



def plot_selected_features(
    metrics,
    selected_features,
    figsize_per_feature=(5, 3.5),
    figsize_numeric=(16, 0.4),
    ylim=(0, 1),
    output_path=None,
):
    """
    Plot activation profiles and annotation prevalence
    for selected SAE features.

    Parameters
    ----------
    metrics : dict
        Output from calculate_feature_metrics().

    selected_features : pd.DataFrame
        Output from select_features().

    Returns
    -------
    None
    """

    annotation_type = metrics["metadata"]["annotation_type"]

    if annotation_type == "categorical":

        if selected_features.empty:
            raise ValueError("No features selected for plotting.")

        metadata = metrics["metadata"]

        positive_name = metadata["class_names"][
            metadata["positive_label"]
        ]

        negative_name = metadata["class_names"][
            metadata["negative_label"]
        ]

        thresholds = metadata["activation_thresholds"]

        profiles = metrics["activation_profiles"]

        n_features = len(selected_features)
        n_cols = min(2, n_features)
        n_rows = int(np.ceil(n_features / n_cols))

        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(
                figsize_per_feature[0] * n_cols,
                figsize_per_feature[1] * n_rows,
            ),
            squeeze=False,
        )

        axes = axes.flatten()

        x = np.arange(len(thresholds))
        width = 0.2

        positive_colour = "#CEAFE1"
        negative_colour = "#BADBC6"

        group_plot_info = [
            (f"correct_{positive_name}", -1.5 * width,
            positive_colour, None),
            (f"misclassified_{positive_name}", -0.5 * width,
            positive_colour, "//"),
            (f"correct_{negative_name}", 0.5 * width,
            negative_colour, None),
            (f"misclassified_{negative_name}", 1.5 * width,
            negative_colour, "//"),
        ]

        for plot_idx, (_, row) in enumerate(
            selected_features.iterrows()
        ):

            ax = axes[plot_idx]

            feature_id = int(row["feature_id"])

            feature_profiles = profiles[feature_id]

            # Plot activation frequencies.
            for group_name, offset, colour, hatch in group_plot_info:

                ax.bar(
                    x + offset,
                    feature_profiles[group_name],
                    width,
                    label=group_name.replace("_", " ").capitalize(),
                    color=colour,
                    hatch=hatch,
                    edgecolor="grey",
                    linewidth=0.8,
                )

            # Plot annotation prevalence points.
            threshold = row["annotation_threshold"]

            threshold_idx = int(
                np.argmin(
                    np.abs(np.asarray(thresholds, dtype=float) - threshold)
                )
            )

            for group_name, offset, colour, _ in group_plot_info:

                prevalence = row[
                    f"{group_name}_annotation_prevalence"
                ]

                if pd.notna(prevalence):

                    ax.scatter(
                        threshold_idx + offset,
                        prevalence,
                        color=colour,
                        marker=".",
                        edgecolor="grey",
                        linewidth=0.7,
                        s=75,
                        zorder=10,
                    )

            ax.axvspan(
                threshold_idx - 0.5,
                threshold_idx + 0.5,
                color="lightgrey",
                alpha=0.18,
                zorder=0,
            )

            ax.text(
                threshold_idx,
                0.98,
                "Annotation\nthreshold",
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=8,
            )

            # Plot title and metrics.
            annotation = textwrap.fill(
                str(row["annotation"]),
                width=40,
            )

            ax.set_title(
                f"Feature {feature_id}: {annotation}",
                #fontsize=10,
                pad=8,
            )

            ax.set_xticks(x)
            ax.set_xticklabels([str(t) for t in thresholds])

            ax.set_xlabel("Normalised activation threshold")
            ax.set_ylabel("Fraction of samples activated")
            ax.set_ylim(ylim)

            ax.legend()

        for ax in axes[n_features:]:
            ax.set_visible(False)

        plt.tight_layout()

        if output_path is not None:
            fig.savefig(
                output_path,
                bbox_inches="tight",
                dpi=300,
            )

        plt.show()
        plt.close(fig)

    elif annotation_type == "numeric":

        _plot_numeric_features(
            metrics=metrics,
            selected_features=selected_features,
            figsize_per_feature=figsize_numeric,
            output_path=output_path,
        )

    else:
        raise ValueError(
            f"Unknown annotation type: {annotation_type}"
        )


# ── Decoder UMAP focused on a branch of an annotation hierarchy ───────────────
#
# Stand-alone functions: they only read GEA outputs and do not change any other
# function in this module.
#
# Hierarchy format (JSON): a nested dictionary {term: {child: {grandchild: {}}}},
# using the dataset's base annotation names. A term may appear under more than
# one parent.

_HIERARCHY_BRANCH_COLOURS = ["#2a78d6", "#eb6834", "#1baf7a"]  # reference palette slots 1-3
_HIERARCHY_OTHER_COLOUR = "#8f8e88"
_HIERARCHY_BACKGROUND = "#dcdbd6"
_HIERARCHY_INK, _HIERARCHY_INK_2 = "#0b0b0b", "#52514e"


def load_annotation_hierarchy(path):
    """Load an annotation hierarchy from a JSON file.

    The file holds a nested dictionary {term: {child: {...}}}; leaves map to {}.
    """
    import json

    with open(path) as f:
        hierarchy = json.load(f)

    def check(tree, where):
        if not isinstance(tree, dict):
            raise ValueError(
                f"Invalid hierarchy at {where!r}: expected a dictionary of "
                "{term: {children}}, got " + type(tree).__name__
            )
        for name, children in tree.items():
            check(children, name)

    check(hierarchy, "top level")
    return hierarchy


def hierarchy_descendants(hierarchy, term):
    """All terms at or below `term`, each mapped to its branch.

    The branch is the direct child of `term` the descendant falls under (or
    `term` itself for the term). If `term` appears in several places of the
    hierarchy, all its occurrences are combined.

    Returns
    -------
    dict
        {descendant term: branch}. Empty if `term` is not in the hierarchy.
    """
    occurrences = []

    def find(tree):
        for name, children in tree.items():
            if name == term:
                occurrences.append(children)
            find(children)

    find(hierarchy)

    if not occurrences:
        return {}

    branches = {term: term}

    def collect(tree, branch):
        for name, children in tree.items():
            branches.setdefault(name, branch)
            collect(children, branch)

    for children in occurrences:
        for child, grandchildren in children.items():
            branches.setdefault(child, child)
            collect(grandchildren, child)

    return branches


def base_annotation_name(annotation, class_names=None):
    """Map a GEA annotation name back to the base (dataset) term.

    Removes, in this order, a class-specific suffix ("_<class name>") and a
    binarisation suffix added by gea_pipeline.py: "_presence", count
    categories ("_3", "_2-4", "_>=5") or quartiles ("_Q1".."_Q4").
    E.g. "Benzene rings_presence_insoluble" -> "Benzene rings".
    """
    name = str(annotation)

    if class_names:
        suffixes = "|".join(re.escape(f"_{c}") for c in class_names.values())
        name = re.sub(rf"(?:{suffixes})$", "", name)

    return re.sub(r"_(?:presence|Q[1-4]|>=\d+|\d+-\d+|\d+)$", "", name)


def annotation_class(annotation, class_names=None):
    """Class a class-specific GEA annotation refers to, or None.

    gea_pipeline.py adds class-specific copies of each annotation by appending
    "_<class name>" (e.g. "H2_presence_soluble": H2 present in a soluble
    sample). Returns that class name, or None if the annotation is not
    class-specific.
    """
    if annotation is None or not class_names:
        return None
    for name in class_names.values():
        if str(annotation).endswith(f"_{name}"):
            return name
    return None


def plot_hierarchy_decoder_umap(
    gea_result,
    feature_annotations,
    class_activations,
    hierarchy,
    focus_term,
    class_names=None,
    accepted_only=True,
    max_branches=3,
    n_neighbors=15,
    min_dist=0.1,
    seed=42,
    output_path=None,
):
    """UMAP of SAE decoder weights, highlighting features below a hierarchy term.

    Every live SAE feature (active in training) is one point: its decoder row
    W_dec[f], laid out by UMAP with cosine distance. Features whose best
    categorical annotation lies at or below `focus_term` are coloured; all other
    features are grey background.

    Panel A colours the highlighted features by branch: the direct child of
    `focus_term` their annotation falls under (the largest `max_branches`
    branches get their own colour, the rest "Other"). The following panels, one
    per class, colour the same features by their mean activation in that
    class's samples (log scale, shared colour scale).

    In every panel, the marker shape shows whether the feature's annotation is
    class-specific (e.g. "H2_presence_soluble": H2 in soluble samples): a
    circle if not, otherwise one shape per class.

    Parameters
    ----------
    gea_result : dict
        Output of gea_pipeline.py (needs "W_dec" and "frequency_stats_train").
    feature_annotations : dict
        Output of build_feature_annotations.
    class_activations : dict
        Output of sae_annotation_association.py (sample activations and
        targets of its evaluated split, e.g. test).
    hierarchy : dict
        Nested {term: {child: {...}}} dictionary (see load_annotation_hierarchy).
    focus_term : str
        Hierarchy term whose descendants are highlighted.
    class_names : dict or None
        {label: name}. Defaults to {0: "class_0", 1: "class_1"}.
    accepted_only : bool
        Use each feature's best accepted categorical annotation (as in the
        other interpretation plots). If False, its best-ranked one.

    Returns
    -------
    pd.DataFrame or None
        One row per live feature: UMAP coordinates, annotation, base term,
        annotation class (None if not class-specific), whether it is
        highlighted, its branch, and its mean activation per class. None if no
        feature lies below `focus_term`.
    """
    import umap
    from matplotlib.colors import LogNorm

    if class_names is None:
        class_names = {0: "class_0", 1: "class_1"}

    branches = hierarchy_descendants(hierarchy, focus_term)
    if not branches:
        import difflib

        all_terms = []

        def collect(tree):
            for name, children in tree.items():
                all_terms.append(name)
                collect(children)

        collect(hierarchy)
        close = difflib.get_close_matches(focus_term, all_terms, n=5)
        raise ValueError(
            f"Focus term {focus_term!r} is not in the hierarchy."
            + (f" Close matches: {close}" if close else "")
        )

    # Live features and their decoder rows.
    W_dec = torch.as_tensor(gea_result["W_dec"]).float().cpu().numpy()
    frequency = torch.as_tensor(gea_result["frequency_stats_train"]).float().cpu().numpy()
    live = np.flatnonzero(frequency > 0)

    # Each feature's best categorical annotation, mapped to its base term.
    best = {}
    for feature, groups in feature_annotations.items():
        candidates = sorted(
            groups.get("categorical", []),
            key=lambda ann: ann.get("rank", float("inf")),
        )
        if accepted_only:
            candidates = [ann for ann in candidates if ann.get("accepted", False)]
        if candidates:
            best[int(feature)] = candidates[0]["annotation"]

    # Mean activation per class over the samples of class_activations.
    records = list(class_activations["results"].values())
    activations = np.stack([
        torch.as_tensor(r["activations"]).float().cpu().numpy().reshape(-1) for r in records
    ])
    targets = np.array([int(r["target"]) for r in records])
    split = class_activations.get("split", "evaluated")

    rows = []
    for f in live:
        annotation = best.get(int(f))
        base = base_annotation_name(annotation, class_names) if annotation else None
        row = {
            "feature": int(f),
            "annotation": annotation,
            "base_term": base,
            "annotation_class": annotation_class(annotation, class_names),
            "highlighted": base in branches,
            "branch": branches.get(base),
        }
        for label, name in class_names.items():
            mask = targets == label
            row[f"mean_activation_{name}"] = (
                float(activations[mask, f].mean()) if mask.any() else np.nan
            )
        rows.append(row)
    table = pd.DataFrame(rows)

    n_highlighted = int(table["highlighted"].sum())
    if n_highlighted == 0:
        print(f"No feature has an annotation at or below {focus_term!r}; "
              "the hierarchy UMAP is not plotted.")
        return None

    # UMAP of all live decoder rows.
    xy = umap.UMAP(
        n_components=2, metric="cosine", n_neighbors=n_neighbors,
        min_dist=min_dist, random_state=seed,
    ).fit_transform(W_dec[live])
    table["umap_1"], table["umap_2"] = xy[:, 0], xy[:, 1]

    focus = table[table["highlighted"]]
    background = table[~table["highlighted"]]

    n_panels = 1 + len(class_names)
    fig, axes = plt.subplots(1, n_panels, figsize=(6.4 * n_panels, 6.6), layout="constrained")

    def draw_background(ax):
        ax.scatter(background["umap_1"], background["umap_2"], s=8,
                   c=_HIERARCHY_BACKGROUND, linewidths=0, zorder=1)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])

    # Marker shape: whether the feature's annotation is class-specific, and for
    # which class (circle: not class-specific). Same shapes in every panel.
    class_markers = dict(zip(class_names.values(), ["^", "s", "D", "v", "P"]))

    def marker_groups(df):
        """(marker, rows) per annotation class present in df."""
        groups = [("o", df["annotation_class"].isna())]
        groups += [(class_markers[name], df["annotation_class"] == name) for name in class_markers]
        return [(marker, mask) for marker, mask in groups if mask.any()]

    # Panel A: branches below the focus term (colour) and annotation class (shape).
    ax = axes[0]
    draw_background(ax)
    counts = focus["branch"].value_counts()
    coloured = list(counts.index[:max_branches])
    colour_of = dict(zip(coloured, _HIERARCHY_BRANCH_COLOURS))
    branch_colour = focus["branch"].map(colour_of).fillna(_HIERARCHY_OTHER_COLOUR)

    for marker, mask in marker_groups(focus):
        ax.scatter(focus.loc[mask, "umap_1"], focus.loc[mask, "umap_2"], s=40, marker=marker,
                   c=branch_colour[mask], edgecolors="white", linewidths=0.6, zorder=3)

    branch_handles = []
    for branch in coloured:
        n = int((focus["branch"] == branch).sum())
        text = f"{branch} itself" if branch == focus_term else branch
        branch_handles.append(plt.Line2D([], [], marker="o", linestyle="", markersize=7,
                                         color=colour_of[branch], label=f"{text} (n={n})"))
    other = ~focus["branch"].isin(coloured)
    if other.any():
        branch_handles.append(plt.Line2D(
            [], [], marker="o", linestyle="", markersize=7, color=_HIERARCHY_OTHER_COLOUR,
            label=f"Other branches ({counts.size - len(coloured)}) (n={int(other.sum())})"))

    shape_handles = [plt.Line2D(
        [], [], marker="o", linestyle="", markersize=7, markerfacecolor="white",
        markeredgecolor=_HIERARCHY_INK_2,
        label=f"Not class-specific (n={int(focus['annotation_class'].isna().sum())})")]
    for name, marker in class_markers.items():
        n = int((focus["annotation_class"] == name).sum())
        shape_handles.append(plt.Line2D(
            [], [], marker=marker, linestyle="", markersize=7, markerfacecolor="white",
            markeredgecolor=_HIERARCHY_INK_2, label=f"Only in {name} samples (n={n})"))

    branch_legend = ax.legend(handles=branch_handles, loc="upper left", bbox_to_anchor=(0.0, -0.02),
                              frameon=False, fontsize=9, title=f"Colour: branch below {focus_term!r}",
                              title_fontsize=9, alignment="left")
    ax.add_artist(branch_legend)
    ax.legend(handles=shape_handles, loc="upper right", bbox_to_anchor=(1.0, -0.02),
              frameon=False, fontsize=9, title="Shape: annotation class", title_fontsize=9,
              alignment="left")
    ax.set_title(f"A  Features below {focus_term!r} (n={n_highlighted})",
                 fontsize=12, color=_HIERARCHY_INK, loc="left")

    # Class panels: mean activation of the highlighted features, shared scale.
    columns = [f"mean_activation_{name}" for name in class_names.values()]
    values = focus[columns].to_numpy().ravel()
    positive = values[np.isfinite(values) & (values > 0)]
    if len(positive):
        vmin, vmax = np.percentile(positive, [5, 95])
        if vmax <= vmin:
            vmin, vmax = positive.min(), positive.max() * 1.0001
    else:
        vmin, vmax = 1e-6, 1.0
    norm = LogNorm(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap("viridis_r")

    for i, ((label, name), ax) in enumerate(zip(class_names.items(), axes[1:])):
        draw_background(ax)
        values_class = np.clip(
            np.nan_to_num(focus[f"mean_activation_{name}"].to_numpy(), nan=vmin), vmin, vmax
        )
        for marker, mask in marker_groups(focus):
            m = mask.to_numpy()
            sc = ax.scatter(focus["umap_1"].to_numpy()[m], focus["umap_2"].to_numpy()[m],
                            c=values_class[m], cmap=cmap, norm=norm, s=40, marker=marker,
                            edgecolors=_HIERARCHY_INK_2, linewidths=0.3, zorder=2)
        n_samples = int((targets == label).sum())
        ax.set_title(f"{chr(ord('B') + i)}  Mean activation in {name} (n={n_samples})",
                     fontsize=12, color=_HIERARCHY_INK, loc="left")

    cbar = fig.colorbar(sc, ax=list(axes[1:]), orientation="horizontal", fraction=0.05,
                        pad=0.04, extend="both", aspect=50)
    cbar.set_label(f"Mean activation over the class's {split} samples "
                   "(log scale; 5th-95th percentile of the highlighted features)",
                   fontsize=9, color=_HIERARCHY_INK_2)
    cbar.ax.tick_params(labelsize=8, colors=_HIERARCHY_INK_2)
    cbar.outline.set_visible(False)

    fig.suptitle(f"UMAP of SAE decoder weights ({len(live)} live features, cosine distance); "
                 f"grey: features not below {focus_term!r}",
                 fontsize=13, color=_HIERARCHY_INK, x=0.01, ha="left")

    if output_path is not None:
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    return table


# ---------------------------------------------------------------------------
# Feature overview
#
# Summaries of features that already carry an accepted annotation: how their
# activation relates to the predicted class, to the annotated variables and to
# the binary annotations. Computed over whichever samples are supplied, so the
# sample set belongs in the figure labels.
# ---------------------------------------------------------------------------

def cliffs_delta(active_values, inactive_values):
    """Rank-based effect size between two samples.

    Returns +1 when every active value is the larger one, -1 when every one is
    the smaller and 0 when the two samples are interleaved. Ties take average
    ranks. NaN when either sample is empty.
    """
    active = np.asarray(active_values, dtype=float)
    inactive = np.asarray(inactive_values, dtype=float)

    active = active[np.isfinite(active)]
    inactive = inactive[np.isfinite(inactive)]

    n_active, n_inactive = len(active), len(inactive)

    if n_active == 0 or n_inactive == 0:
        return np.nan

    ranks = pd.Series(
        np.concatenate([active, inactive])
    ).rank().to_numpy()

    u = ranks[:n_active].sum() - n_active * (n_active + 1) / 2

    return float(2 * u / (n_active * n_inactive) - 1)


def rank_bins(values, n_bins, seed=0):
    """Equal-sized bins from lowest to highest value, ties broken at random.

    Annotations that are mostly one repeated value would otherwise be split by
    each sample's position in the dataset, which can itself carry class
    information.
    """
    values = np.asarray(values, dtype=float)

    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(values)), values))

    position = np.empty(len(values), dtype=int)
    position[order] = np.arange(len(values))

    return pd.qcut(position, n_bins, labels=False)


def annotation_parents(hierarchy):
    """Map every term in an annotation hierarchy to its parent term.

    Top-level terms map to None. A term appearing in several places keeps the
    first parent found.
    """
    parents = {}

    def walk(tree, parent):
        for name, children in tree.items():
            parents.setdefault(name, parent)
            walk(children, name)

    walk(hierarchy or {}, None)

    return parents


def annotation_siblings(parents, term):
    """Terms sharing a parent with `term`, excluding `term` itself."""
    parent = parents.get(term)

    if parent is None:
        return []

    return [
        name for name, value in parents.items()
        if value == parent and name != term
    ]


def accepted_annotation_variables(
    feature_annotations,
    variables,
    class_names=None,
    annotation_type="numeric",
):
    """Dataset variables each feature carries an accepted annotation for.

    GEA names annotations after binarisation, so several annotations of one
    feature ("LogP_Q4", "LogP_soluble") can refer to a single dataset variable.
    They are collapsed here to the variable, keeping its best-scoring entry.

    Parameters
    ----------
    feature_annotations : dict
        Output of build_feature_annotations.

    variables : iterable
        Names of the dataset variables to keep, normally the continuous and
        count annotations for `annotation_type="numeric"`.

    class_names : dict, optional
        Mapping of class labels to names, used to strip class-specific
        suffixes.

    annotation_type : str
        Which of the stored annotation lists to read.

    Returns
    -------
    pd.DataFrame
        One row per feature and variable, with the annotation it came from,
        its mean score and the direction the annotation implies (+1 higher
        where the feature is active, -1 lower, NaN when undetermined).
    """
    known = set(variables)
    rows = []

    for feature, entries in feature_annotations.items():

        for entry in entries.get(annotation_type, []):

            if not entry.get("accepted", False):
                continue

            annotation = entry["annotation"]
            variable = base_annotation_name(annotation, class_names)

            if variable not in known:
                continue

            # Quartile annotations state their own direction; a correlation
            # states it through its sign.
            if str(annotation).endswith(("_Q4", "_>=5")):
                direction = 1.0
            elif str(annotation).endswith("_Q1"):
                direction = -1.0
            elif annotation_type == "numeric":
                score = entry.get("validation_score", np.nan)
                direction = (
                    np.sign(score) if np.isfinite(score) else np.nan
                )
            else:
                direction = np.nan

            rows.append({
                "feature": int(feature),
                "variable": variable,
                "annotation": annotation,
                "annotation_type": annotation_type,
                "direction": float(direction),
                "score": float(entry.get("mean_score", np.nan)),
            })

    columns = [
        "feature", "variable", "annotation", "annotation_type",
        "direction", "score", "n_annotations",
    ]

    if not rows:
        return pd.DataFrame(columns=columns)

    frame = pd.DataFrame(rows).sort_values(
        "score", ascending=False, kind="stable"
    )

    counts = frame.groupby(
        ["feature", "variable"]
    ).size().rename("n_annotations")

    frame = frame.drop_duplicates(
        ["feature", "variable"]
    ).join(counts, on=["feature", "variable"])

    return frame[columns].reset_index(drop=True)


def feature_activity_table(
    active,
    prediction,
    target,
    splits=None,
    positive_label=1,
):
    """How often each feature is active, and how that splits by class.

    Parameters
    ----------
    active : pd.DataFrame
        Boolean, samples by feature.

    prediction : array-like
        Predicted class label per sample.

    target : array-like
        True class label per sample.

    splits : pd.Series, optional
        Split name per sample. When given, the target lean is also reported
        within each split, which separates samples the predictor was fitted on
        from held-out ones.

    positive_label : int
        Class label treated as positive.

    Returns
    -------
    pd.DataFrame
        One row per feature: the number of samples it is active in, its share,
        and the difference in that share between the positive and negative
        class, measured once on the predicted class and once on the target.
    """
    prediction = np.asarray(prediction).reshape(-1)
    target = np.asarray(target).reshape(-1)

    if not (len(prediction) == len(target) == len(active)):
        raise ValueError(
            "active, prediction and target must cover the same samples: got "
            f"{len(active)}, {len(prediction)} and {len(target)}."
        )

    def lean(mask, labels):
        positive = labels == positive_label
        if not positive.any() or positive.all():
            return np.nan
        return float(mask[positive].mean() - mask[~positive].mean())

    rows = []

    for feature in active.columns:

        mask = active[feature].to_numpy(dtype=bool)

        row = {
            "feature": int(feature),
            "n_samples": int(len(mask)),
            "n_active": int(mask.sum()),
            "share_active": float(mask.mean()),
            "prediction_lean": lean(mask, prediction),
            "target_lean": lean(mask, target),
        }

        if splits is not None:
            for name in pd.unique(pd.Series(splits).dropna()):
                in_split = np.asarray(splits) == name
                row[f"target_lean_{name}"] = lean(
                    mask[in_split], target[in_split]
                )
                row[f"n_{name}"] = int(in_split.sum())

        rows.append(row)

    table = pd.DataFrame(rows)
    table["associated_class"] = np.where(
        table["prediction_lean"] > 0, positive_label, 1 - positive_label
    )

    return table


def annotation_effect_matrix(
    active,
    values,
    annotation_variables,
    parents=None,
):
    """Effect of each feature's activation on the variables it is annotated with.

    Every cell is the Cliff's delta between the samples a feature is active in
    and the remaining ones, for one variable. Columns cover the variables any
    feature is annotated with, plus their siblings in the annotation hierarchy
    so that a feature's own variable can be read against comparable ones.

    Parameters
    ----------
    active : pd.DataFrame
        Boolean, samples by feature.

    values : pd.DataFrame
        Numeric variable values, samples by variable, aligned with `active`.

    annotation_variables : pd.DataFrame
        Output of accepted_annotation_variables.

    parents : dict, optional
        Output of annotation_parents. Without it no sibling columns are added
        and no specificity is reported.

    Returns
    -------
    delta : pd.DataFrame
        Cliff's delta, features by variable.

    annotated : pd.DataFrame
        Boolean of the same shape, True where GEA accepted an annotation.

    summary : pd.DataFrame
        Per feature: its strongest variable, that delta, and how far it stands
        above the siblings of that variable.
    """
    features = sorted(annotation_variables["feature"].unique())
    annotated_pairs = set(
        zip(annotation_variables["feature"], annotation_variables["variable"])
    )

    # Columns: the annotated variables, plus their siblings for comparison.
    wanted = list(dict.fromkeys(annotation_variables["variable"]))

    if parents:
        for variable in list(wanted):
            for sibling in annotation_siblings(parents, variable):
                if sibling not in wanted:
                    wanted.append(sibling)

    columns = [name for name in wanted if name in values.columns]

    delta = pd.DataFrame(
        np.nan, index=features, columns=columns, dtype=float
    )

    for feature in features:

        mask = active[feature].to_numpy(dtype=bool)

        if mask.all() or not mask.any():
            continue

        for variable in columns:
            column = values[variable].to_numpy(dtype=float)
            delta.loc[feature, variable] = cliffs_delta(
                column[mask], column[~mask]
            )

    annotated = pd.DataFrame(
        False, index=features, columns=columns, dtype=bool
    )

    for feature, variable in annotated_pairs:
        if variable in annotated.columns:
            annotated.loc[feature, variable] = True

    rows = []

    for feature in features:

        row = delta.loc[feature]
        strongest = row.abs().idxmax() if row.notna().any() else None

        entry = {
            "feature": int(feature),
            "leading_variable": strongest,
            "leading_delta": (
                float(row[strongest]) if strongest is not None else np.nan
            ),
            "specificity_gap": np.nan,
            "n_siblings": 0,
        }

        if strongest is not None and parents:
            siblings = [
                name for name in annotation_siblings(parents, strongest)
                if name in row.index and np.isfinite(row[name])
            ]
            entry["n_siblings"] = len(siblings)

            # Without siblings there is nothing to be specific against.
            if siblings:
                entry["specificity_gap"] = float(
                    abs(row[strongest]) - row[siblings].abs().median()
                )

        rows.append(entry)

    return delta, annotated, pd.DataFrame(rows)


def annotation_bin_curves(
    active,
    values,
    leading_variables,
    prediction,
    n_bins=10,
    positive_label=1,
    seed=0,
):
    """Activation and positive-class rate across bins of a variable.

    Samples are split into equal-sized bins of the variable a feature leads on,
    which shows whether the feature tracks the variable and whether the class
    tracks it too.

    Returns
    -------
    pd.DataFrame
        One row per feature and bin, with the bin size, its median value, the
        share of samples the feature is active in and the share predicted as
        the positive class.
    """
    prediction = np.asarray(prediction).reshape(-1)
    rows = []

    for feature, variable in leading_variables.items():

        if variable is None or variable not in values.columns:
            continue

        frame = pd.DataFrame({
            "value": values[variable].to_numpy(dtype=float),
            "active": active[feature].to_numpy(dtype=bool),
            "positive": prediction == positive_label,
        }).dropna()

        if len(frame) < n_bins:
            continue

        bins = rank_bins(frame["value"].to_numpy(), n_bins, seed=seed)

        grouped = frame.groupby(bins).agg(
            n=("value", "size"),
            median_value=("value", "median"),
            active_rate=("active", "mean"),
            positive_rate=("positive", "mean"),
        ).reset_index(names="bin")

        grouped.insert(0, "feature", int(feature))
        grouped.insert(1, "variable", variable)

        rows.append(grouped)

    if not rows:
        return pd.DataFrame(
            columns=["feature", "variable", "bin", "n", "median_value",
                     "active_rate", "positive_rate"]
        )

    return pd.concat(rows, ignore_index=True)


def term_enrichment(
    active,
    terms,
    min_term_samples=10,
    max_odds=1e3,
):
    """Binary annotations over-represented among the samples a feature is active in.

    A two-sided Fisher exact test per feature and term, on the table of active
    against inactive samples by term present against absent, with
    Benjamini-Hochberg correction across the terms of each feature.

    Parameters
    ----------
    active : pd.DataFrame
        Boolean, samples by feature.

    terms : pd.DataFrame
        Binary annotations, samples by term, aligned with `active`.

    min_term_samples : int
        Terms carried by fewer samples than this are skipped.

    max_odds : float
        Odds ratios are clipped to this before taking the log, so that empty
        cells do not produce infinite values.

    Returns
    -------
    pd.DataFrame
        One row per feature and term that was tested.
    """
    if terms.shape[1] == 0:
        return pd.DataFrame(
            columns=["feature", "term", "n_active_with_term", "n_with_term",
                     "share_active_with_term", "share_inactive_with_term",
                     "odds_ratio", "log2_odds", "p_value", "q_value"]
        )

    present = terms.to_numpy() > 0
    totals = present.sum(axis=0)
    testable = np.flatnonzero(totals >= min_term_samples)
    term_names = list(terms.columns)

    rows = []

    for feature in active.columns:

        mask = active[feature].to_numpy(dtype=bool)
        n_active, n_inactive = int(mask.sum()), int((~mask).sum())

        if n_active == 0 or n_inactive == 0:
            continue

        results = []

        for index in testable:
            column = present[:, index]

            a = int((column & mask).sum())
            b = n_active - a
            c = int((column & ~mask).sum())
            d = n_inactive - c

            odds, p_value = fisher_exact([[a, b], [c, d]])

            results.append({
                "feature": int(feature),
                "term": term_names[index],
                "n_active_with_term": a,
                "n_with_term": int(a + c),
                "share_active_with_term": a / n_active,
                "share_inactive_with_term": c / n_inactive,
                "odds_ratio": float(odds),
                "log2_odds": float(
                    np.log2(np.clip(odds, 1 / max_odds, max_odds))
                ),
                "p_value": float(p_value),
            })

        if not results:
            continue

        frame = pd.DataFrame(results)
        frame["q_value"] = multipletests(
            frame["p_value"], method="fdr_bh"
        )[1]

        rows.append(frame.sort_values("p_value", kind="stable"))

    if not rows:
        return pd.DataFrame(
            columns=["feature", "term", "n_active_with_term", "n_with_term",
                     "share_active_with_term", "share_inactive_with_term",
                     "odds_ratio", "log2_odds", "p_value", "q_value"]
        )

    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------------
# Feature overview figures
# ---------------------------------------------------------------------------

_OVERVIEW_POSITIVE = "#d93025"
_OVERVIEW_NEGATIVE = "#2a78d6"
_OVERVIEW_NEUTRAL = "#a9a8a2"
_OVERVIEW_LOW = "#e08214"
_OVERVIEW_HIGH = "#7a3fa0"
_OVERVIEW_GRID = "#e4e3df"

_OVERVIEW_DIVERGING = LinearSegmentedColormap.from_list(
    "gea_overview",
    [_OVERVIEW_LOW, "#fdd9a8", "#f7f7f7", "#d5c8e3", _OVERVIEW_HIGH],
)
_OVERVIEW_DIVERGING.set_bad("#ffffff")

# One marker per split, so an overlay says which samples it came from.
_OVERVIEW_MARKERS = {"train": "o", "val": "^", "validation": "^", "test": "D"}


def _overview_style(ax):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_OVERVIEW_GRID)
    ax.tick_params(colors=_HIERARCHY_INK_2, labelsize=9, length=3)
    ax.grid(False)


def _overview_colorbar(ax, fig, inches=1.05, thickness=0.16):
    """A colorbar slot under `ax`, a fixed distance down however tall it is.

    Taking the space from the axes itself would misalign its rows with the
    neighbouring panels.
    """
    return ax.inset_axes([0.0, -inches / fig.get_figheight(), 1.0,
                          thickness / fig.get_figheight()])


def _overview_label_drop(labels, fontsize=8, rotated=True):
    """Inches to clear below an axis carrying `labels` as tick labels.

    Rotated labels are as tall as they are long, so a fixed gap that suits
    short names leaves a colorbar sitting on top of longer ones.
    """
    longest = max((len(str(label)) for label in labels), default=0)
    extent = longest * fontsize * 0.0088 if rotated else fontsize * 0.018
    return 0.95 + extent


def _overview_label(feature, associated_class, class_names=None):
    """Feature identifier followed by the class its activation leans towards."""
    name = associated_class

    if class_names:
        name = class_names.get(
            int(associated_class),
            class_names.get(associated_class, associated_class),
        )

    return f"F{int(feature)} ({name})"


def _overview_sample_note(n_samples):
    return f"of {int(n_samples):,}"


def select_overview_features(
    activity,
    top_k=20,
    min_active=20,
    min_share=0.01,
    rank_by="prediction_lean",
):
    """Features worth putting in an overview figure.

    Features active in very few samples are dropped first, since a handful of
    samples can produce a large effect size on any variable. The rest are
    ranked by `rank_by` in absolute value and the strongest `top_k` kept.

    Parameters
    ----------
    activity : pd.DataFrame
        Output of feature_activity_table, optionally merged with the
        per-feature summary of annotation_effect_matrix.

    top_k : int or None
        Number of features to keep. None keeps all of them.

    min_active : int
        Minimum number of samples a feature must be active in.

    min_share : float
        Minimum share of samples a feature must be active in.

    rank_by : str
        Column ranked in absolute value.

    Returns
    -------
    pd.DataFrame
        The selected rows, strongest first.
    """
    if rank_by not in activity.columns:
        raise ValueError(
            f"rank_by={rank_by!r} is not a column of the activity table; "
            f"available: {sorted(activity.columns)}"
        )

    kept = activity[
        (activity["n_active"] >= min_active)
        & (activity["share_active"] >= min_share)
    ]

    order = kept[rank_by].abs().sort_values(
        ascending=False, kind="stable"
    ).index

    kept = kept.reindex(order)

    if top_k is not None:
        kept = kept.head(top_k)

    return kept.reset_index(drop=True)


def plot_feature_overview(
    features,
    output_path=None,
    class_names=None,
    title=None,
):
    """Which class each feature leans towards, and how many samples it covers.

    The bars measure the lean on the predicted class. Markers add the same
    lean measured on the target, once per split, so that samples the predictor
    was fitted on can be told apart from held-out ones.
    """
    d = features.sort_values(
        "prediction_lean", ascending=False, kind="stable"
    ).reset_index(drop=True)

    if d.empty:
        return False

    y = np.arange(len(d))
    n_samples = int(d["n_samples"].iloc[0])

    split_columns = [
        column for column in d.columns
        if column.startswith("target_lean_")
        and d[column].notna().any()
    ]

    fig = plt.figure(figsize=(10.4, 0.46 * len(d) + 3.0))
    grid = fig.add_gridspec(1, 2, width_ratios=[2.9, 1.0], wspace=0.28)
    axes = [fig.add_subplot(grid[0, i]) for i in range(2)]

    colours = [
        _OVERVIEW_POSITIVE if value > 0 else _OVERVIEW_NEGATIVE
        for value in d["prediction_lean"]
    ]
    axes[0].barh(y, d["prediction_lean"], color=colours, height=0.62, zorder=3)
    axes[0].axvline(0, color=_HIERARCHY_INK_2, linewidth=1)

    handles = [plt.Rectangle((0, 0), 1, 1, color=_HIERARCHY_INK_2,
                             label="predicted class, all samples")]

    for column in split_columns:
        split = column[len("target_lean_"):]
        marker = _OVERVIEW_MARKERS.get(split, "s")

        axes[0].scatter(
            d[column], y, s=42, marker=marker, facecolors="white",
            linewidths=1.5, zorder=4,
            edgecolors=[
                _OVERVIEW_POSITIVE if value > 0 else _OVERVIEW_NEGATIVE
                for value in d[column]
            ],
        )
        handles.append(plt.Line2D(
            [], [], marker=marker, markersize=7, linestyle="none",
            markerfacecolor="white", markeredgecolor=_HIERARCHY_INK_2,
            markeredgewidth=1.5, label=f"true class, {split} only",
        ))

    limit = 1.15 * max(
        abs(d[column]).max()
        for column in ["prediction_lean"] + split_columns
    )
    axes[0].set_xlim(-limit, limit)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(
        [_overview_label(f, c, class_names)
         for f, c in zip(d["feature"], d["associated_class"])],
        fontsize=9, color=_HIERARCHY_INK,
    )
    axes[0].set_xlabel(
        f"class lean\n(% active in one class − the other, of {n_samples:,})",
        color=_HIERARCHY_INK,
    )
    # Above the panel: bars run both ways and the markers can land anywhere,
    # so any in-axes corner risks covering a data point.
    axes[0].legend(
        handles=handles, frameon=False, fontsize=8.5,
        labelcolor=_HIERARCHY_INK, loc="lower left",
        bbox_to_anchor=(0.0, 1.0), ncol=2, columnspacing=1.6,
        handletextpad=0.6, borderpad=0.0,
    )

    axes[1].barh(y, d["n_active"], color=_OVERVIEW_NEUTRAL, height=0.62,
                 zorder=3)
    axes[1].set_xlim(0, 1.3 * d["n_active"].max())
    axes[1].set_xlabel(
        f"samples where active\n({_overview_sample_note(n_samples)})",
        color=_HIERARCHY_INK,
    )
    for position, value in zip(y, d["n_active"]):
        axes[1].text(value * 1.06, position, f"{value:,}", va="center",
                     fontsize=8, color=_HIERARCHY_INK_2)

    for ax in axes:
        ax.set_ylim(-0.6, len(d) - 0.4)
        ax.invert_yaxis()
        _overview_style(ax)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([])

    if title:
        fig.suptitle(title, fontsize=12, color=_HIERARCHY_INK, x=0.01,
                     ha="left")

    if output_path is not None:
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    return True


def plot_annotation_specificity(
    features,
    delta,
    annotated,
    output_path=None,
    class_names=None,
    parents=None,
    max_columns=40,
    show_values=True,
    title=None,
):
    """Whether a feature separates one annotated variable or a whole group.

    Each cell is the effect of the feature's activation on one variable. Boxed
    cells are the variables GEA accepted an annotation for, so agreement
    between what GEA named and what the values show can be read directly. The
    bar reports how far the strongest variable stands above its siblings in
    the annotation hierarchy, and stays empty where it has none.
    """
    d = features[features["feature"].isin(delta.index)]

    if d.empty or delta.shape[1] == 0:
        return False

    d = d.sort_values(
        "specificity_gap", ascending=False, kind="stable", na_position="last"
    ).reset_index(drop=True)

    rows = list(d["feature"])

    # Keep the columns these features actually say something about.
    strength = delta.loc[rows].abs().max(axis=0)
    columns = list(
        strength.sort_values(ascending=False, kind="stable")
        .head(max_columns).index
    )

    # Group the columns under their parent term, strongest group first, so
    # that a variable sits next to the ones it is compared against.
    def group_of(name):
        return (parents or {}).get(name) or ""

    group_strength = {}
    for name in columns:
        group = group_of(name)
        group_strength[group] = max(
            group_strength.get(group, 0.0), float(strength[name])
        )

    columns = sorted(
        columns,
        key=lambda name: (
            -group_strength[group_of(name)], group_of(name),
            -float(strength[name]),
        ),
    )

    matrix = np.ma.masked_invalid(
        delta.loc[rows, columns].to_numpy(dtype=float)
    )
    y = np.arange(len(rows))
    n_samples = int(d["n_samples"].iloc[0])

    # Without a hierarchy no variable has siblings, so the specificity panel
    # would be an empty axis.
    gaps = d["specificity_gap"].to_numpy(dtype=float)
    show_specificity = bool(np.isfinite(gaps).any())

    width = max(7.0, 0.42 * len(columns) + (5.2 if show_specificity else 2.6))
    fig = plt.figure(figsize=(width, 0.46 * len(rows) + 4.0))

    if show_specificity:
        grid = fig.add_gridspec(1, 2, width_ratios=[3.4, 1.0], wspace=0.07)
        axes = [fig.add_subplot(grid[0, i]) for i in range(2)]
    else:
        axes = [fig.add_subplot(fig.add_gridspec(1, 1)[0, 0])]

    mesh = axes[0].pcolormesh(
        np.arange(len(columns) + 1) - 0.5,
        np.arange(len(rows) + 1) - 0.5,
        matrix, cmap=_OVERVIEW_DIVERGING, vmin=-1, vmax=1,
        edgecolors="white", linewidth=0.8,
    )

    if show_values and len(columns) <= 24:
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                if not matrix.mask[row, column]:
                    axes[0].text(column, row, f"{matrix[row, column]:+.2f}",
                                 ha="center", va="center", fontsize=6,
                                 color=_HIERARCHY_INK)

    for row, feature in enumerate(rows):
        for column, variable in enumerate(columns):
            if bool(annotated.loc[feature, variable]):
                axes[0].add_patch(plt.Rectangle(
                    (column - 0.5, row - 0.5), 1, 1, fill=False,
                    edgecolor=_HIERARCHY_INK, linewidth=1.6, zorder=4,
                ))

    tick_labels = [
        name if len(name) <= 34 else name[:31] + "..." for name in columns
    ]
    axes[0].set_xticks(np.arange(len(columns)))
    axes[0].set_xticklabels(
        tick_labels, fontsize=8, color=_HIERARCHY_INK, rotation=90,
    )
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(
        [_overview_label(f, c, class_names)
         for f, c in zip(d["feature"], d["associated_class"])],
        fontsize=9, color=_HIERARCHY_INK,
    )
    axes[0].set_xlabel(
        "annotated variable (box = annotation GEA accepted)",
        color=_HIERARCHY_INK, labelpad=10,
    )

    drop = _overview_label_drop(tick_labels) + 0.5
    bar = fig.colorbar(mesh, cax=_overview_colorbar(axes[0], fig, inches=drop),
                       orientation="horizontal")
    bar.set_label(
        "Cliff's delta\n(−1 all lower, +1 all higher where active, "
        f"of {n_samples:,})",
        fontsize=8.5, color=_HIERARCHY_INK,
    )
    bar.ax.tick_params(labelsize=8, colors=_HIERARCHY_INK_2)
    bar.outline.set_visible(False)

    if show_specificity:
        axes[1].barh(y, np.nan_to_num(gaps), color=_OVERVIEW_NEUTRAL,
                     height=0.62, zorder=3)
        finite = gaps[np.isfinite(gaps)]
        axes[1].set_xlim(0, max(0.1, 1.28 * finite.max()))
        axes[1].set_xlabel(
            "specificity\n(|delta| gap to the variable's siblings)",
            color=_HIERARCHY_INK,
        )

        for position, value in zip(y, gaps):
            if np.isfinite(value):
                axes[1].text(value + 0.02 * axes[1].get_xlim()[1], position,
                             f"{value:+.2f}", va="center", fontsize=8,
                             color=_HIERARCHY_INK_2)
            else:
                axes[1].text(0.02 * axes[1].get_xlim()[1], position,
                             "no siblings", va="center", fontsize=7.5,
                             color=_HIERARCHY_INK_2, style="italic")

    for ax in axes:
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.invert_yaxis()
        _overview_style(ax)

    if show_specificity:
        axes[1].set_yticks(y)
        axes[1].set_yticklabels([])

    if title:
        fig.suptitle(title, fontsize=12, color=_HIERARCHY_INK, x=0.01,
                     ha="left")

    if output_path is not None:
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    return True


def plot_annotation_bins(
    features,
    curves,
    output_path=None,
    class_names=None,
    positive_label=1,
    n_columns=5,
    title=None,
):
    """Activation and class rate across bins of each feature's leading variable.

    A feature that encodes its variable rises or falls steadily across the
    bins. Comparing that against the class rate shows whether the variable
    carries the class as well.
    """
    d = features[features["feature"].isin(curves["feature"])]

    if d.empty:
        return False

    d = d.sort_values(
        "prediction_lean", ascending=False, kind="stable"
    ).reset_index(drop=True)

    positive_name = (
        class_names.get(int(positive_label), positive_label)
        if class_names else positive_label
    )
    n_samples = int(d["n_samples"].iloc[0])

    n_rows = int(np.ceil((len(d) + 1) / n_columns))
    fig, axes = plt.subplots(
        n_rows, n_columns,
        figsize=(2.6 * n_columns, 2.5 * n_rows + 1.0),
        sharex=True, sharey=True,
    )
    axes = np.atleast_1d(axes).ravel()

    for ax, (_, row) in zip(axes, d.iterrows()):
        curve = curves[curves["feature"] == row["feature"]].sort_values("bin")
        x = np.arange(len(curve))

        base_rate = curve["positive_rate"].mean()
        ax.plot([x[0], x[-1]], [100 * base_rate] * 2, color=_HIERARCHY_INK_2,
                linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        ax.plot(x, 100 * curve["active_rate"], marker="o", markersize=3.5,
                color=_OVERVIEW_HIGH, linewidth=1.8, zorder=3)
        ax.plot(x, 100 * curve["positive_rate"], marker="s", markersize=3.5,
                color=_OVERVIEW_POSITIVE, linewidth=1.8, zorder=3)

        variable = str(curve["variable"].iloc[0])
        ax.text(
            0.03, 0.97,
            f"{_overview_label(row['feature'], row['associated_class'], class_names)}\n"
            f"{variable if len(variable) <= 30 else variable[:27] + '...'}",
            transform=ax.transAxes, va="top", fontsize=8.5,
            color=_HIERARCHY_INK,
        )
        ax.set_xticks(x[::3])
        ax.set_xticklabels(x[::3] + 1, fontsize=8)
        ax.set_ylim(0, 100)
        _overview_style(ax)

    # The last row is rarely full, so label the lowest panel of each column.
    for column in range(n_columns):
        used = list(range(column, len(d), n_columns))
        if used:
            axes[used[-1]].tick_params(labelbottom=True)

    spare = axes[len(d)]
    spare.axis("off")
    spare.legend(handles=[
        plt.Line2D([], [], color=_OVERVIEW_HIGH, marker="o", markersize=4,
                   linewidth=1.8, label="feature active"),
        plt.Line2D([], [], color=_OVERVIEW_POSITIVE, marker="s", markersize=4,
                   linewidth=1.8, label=f"predicted {positive_name}"),
        plt.Line2D([], [], color=_HIERARCHY_INK_2, linewidth=1,
                   linestyle=(0, (4, 3)), label="base rate"),
    ], frameon=False, fontsize=8.5, labelcolor=_HIERARCHY_INK,
        loc="upper left")

    for ax in axes[len(d) + 1:]:
        ax.axis("off")

    fig.supxlabel(
        f"variable bin (1 = lowest, {curves['bin'].max() + 1} = highest, "
        f"of {n_samples:,})",
        color=_HIERARCHY_INK, fontsize=10,
    )
    fig.supylabel("% of samples in the bin", color=_HIERARCHY_INK, fontsize=10)

    if title:
        fig.suptitle(title, fontsize=12, color=_HIERARCHY_INK, x=0.01,
                     ha="left")

    fig.tight_layout()

    if output_path is not None:
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    return True


def cluster_order(matrix, metric="correlation"):
    """Row order placing rows with similar values next to each other.

    Missing values count as no effect. Falls back to the given order when the
    rows cannot be compared, which happens when one of them is constant.
    """
    filled = np.nan_to_num(np.asarray(matrix, dtype=float))

    if len(filled) < 3:
        return np.arange(len(filled))

    distances = pdist(filled, metric)

    if not np.isfinite(distances).all():
        distances = pdist(filled, "euclidean")

    if not np.isfinite(distances).all():
        return np.arange(len(filled))

    return leaves_list(linkage(distances, "average"))


def plot_term_heatmap(
    features,
    enrichment,
    output_path=None,
    class_names=None,
    positive_label=1,
    max_q=0.05,
    per_feature=4,
    max_terms=26,
    cluster_terms=True,
    title=None,
):
    """Binary annotations over-represented among each feature's active samples.

    Terms are picked a few at a time from every feature in turn, so that each
    feature contributes rows rather than the strongest one filling the figure.
    They are then ordered by similarity, which groups terms the features
    respond to in the same way. Features keep their class-lean order, so the
    columns line up with the strip above and with the other overview figures.
    """
    d = features.sort_values(
        "prediction_lean", ascending=False, kind="stable"
    ).reset_index(drop=True)

    hits = enrichment[
        (enrichment["q_value"] <= max_q)
        & (enrichment["feature"].isin(d["feature"]))
    ]

    if hits.empty or d.empty:
        return False

    ranked = {
        int(feature): list(
            hits[hits["feature"] == feature]
            .sort_values("q_value", kind="stable")
            .head(per_feature)["term"]
        )
        for feature in d["feature"]
    }

    chosen, seen = [], set()
    for rank in range(per_feature):
        for feature in d["feature"]:
            terms = ranked[int(feature)]
            if rank < len(terms) and terms[rank] not in seen:
                seen.add(terms[rank])
                chosen.append(terms[rank])
    chosen = chosen[:max_terms]

    if not chosen:
        return False

    table = (
        hits.pivot_table(index="term", columns="feature", values="log2_odds")
        .reindex(index=chosen, columns=d["feature"])
    )

    if cluster_terms:
        table = table.iloc[cluster_order(table.to_numpy(dtype=float))]
        chosen = list(table.index)

    matrix = np.ma.masked_invalid(table.to_numpy(dtype=float))

    # Clipped: a few very large odds ratios would wash out every ordinary cell.
    limit = float(
        np.nanpercentile(np.abs(table.to_numpy(dtype=float)), 95)
    ) or 1.0

    n_samples = int(d["n_samples"].iloc[0])
    x = np.arange(len(d))

    fig, (strip, ax) = plt.subplots(
        2, 1,
        figsize=(0.62 * len(d) + 5.4, 0.36 * len(chosen) + 4.2),
        sharex=True,
        gridspec_kw={"height_ratios": [1, 0.34 * len(chosen)], "hspace": 0.06},
    )

    strip.bar(
        x, d["prediction_lean"], width=0.62, zorder=3,
        color=[_OVERVIEW_POSITIVE if value > 0 else _OVERVIEW_NEGATIVE
               for value in d["prediction_lean"]],
    )
    strip.axhline(0, color=_HIERARCHY_INK_2, linewidth=1)
    positive_name = (
        class_names.get(int(positive_label), positive_label)
        if class_names else positive_label
    )
    strip.set_ylabel(f"class lean\n(+ {positive_name})", fontsize=8.5,
                     color=_HIERARCHY_INK)
    strip.tick_params(labelsize=8)
    _overview_style(strip)

    mesh = ax.pcolormesh(
        np.arange(len(d) + 1) - 0.5,
        np.arange(len(chosen) + 1) - 0.5,
        matrix, cmap=_OVERVIEW_DIVERGING, vmin=-limit, vmax=limit,
        edgecolors=_OVERVIEW_GRID, linewidth=1.0,
    )
    feature_labels = [
        _overview_label(f, c, class_names)
        for f, c in zip(d["feature"], d["associated_class"])
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(
        feature_labels, fontsize=9, color=_HIERARCHY_INK, rotation=45,
        ha="right",
    )
    ax.set_yticks(np.arange(len(chosen)))
    ax.set_yticklabels(
        [term if len(term) <= 46 else term[:43] + "..." for term in chosen],
        fontsize=8.5, color=_HIERARCHY_INK,
    )
    ax.invert_yaxis()
    _overview_style(ax)

    # Labels rotated 45 degrees drop by roughly their length over root two.
    drop = 0.95 + max(len(label) for label in feature_labels) * 0.052
    bar = fig.colorbar(mesh, cax=_overview_colorbar(ax, fig, inches=drop),
                       extend="both", orientation="horizontal")
    bar.set_label(
        "log2 odds ratio (active vs inactive; blank = not significant, "
        f"{_overview_sample_note(n_samples)})",
        fontsize=8.5, color=_HIERARCHY_INK,
    )
    bar.ax.tick_params(labelsize=8, colors=_HIERARCHY_INK_2)
    bar.outline.set_visible(False)

    if title:
        fig.suptitle(title, fontsize=12, color=_HIERARCHY_INK, x=0.01,
                     ha="left")

    if output_path is not None:
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    return True
