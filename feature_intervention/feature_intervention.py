"""Feature intervention: does activating SAE features change the classifier's prediction?

For graph-level embeddings. Takes misclassified samples, edits their embeddings
along the SAE decoder direction of features associated with their TRUE class
(intervention.feature_intervention), and checks whether the classifier's
prediction flips to the correct class. Features of the WRONG class can be
removed in the same way, and both edits can be made at once. Every condition is
matched by a control of random features the sample is also active in, the same
number of them, over several draws.

Inputs from the GEA workflow (run it first, up to interpretation_plots.py):
  --embeddings_path                  the graph embeddings .npz used by all stages
  --splits_path, --checkpoint_path   from train_sae.py
  --sae_annotation_association_path  from sae_annotation_association.py
                                     (sample activations + training maxima)
  --feature_annotations_path         feature_annotations.pt, saved by
                                     interpretation_plots.py in its --output_dir

Features are either chosen automatically or given by hand with --features.
Automatic selection: every annotated feature is scored with Fisher's exact
test (active in correctly classified positive vs negative samples, as in
GEA's discriminative feature plot), p-values are Benjamini-Hochberg adjusted,
and those with adjusted p < --alpha are kept; each feature's class is the
class it is more often active in (odds ratio).

--selection decides what is then edited in each sample:
  active  (default) per sample, the class's features in selection order that
          are actually active in it, so a feature is never switched on in a
          sample that does not show it. The per-feature figures use the top
          --top_k of those; the per-sample figure uses all of them, since it
          asks what happens when a sample's evidence is put right. The
          opposite class's active
          features are selected the same way, and are what removal takes out.
  class   the same --top_k features of the class, edited in every sample of
          that class. Nothing is removed, and the wrong class's features are
          amplified instead, as a control.

The classifier is the prediction head that takes these embeddings as input,
saved as TorchScript, e.g.:

    head = model.classifier.eval()
    torch.jit.trace(head, example_embeddings).save("classifier.pt")

It must output logits: (N, 2) for two classes, or (N,) / (N, 1) for the
positive class. Before any edit, the script checks that it reproduces the
predictions stored in the embeddings file.

Outputs (in --output_dir):
  intervention_results.csv   one row per (sample, feature set, strength, condition)
  intervention_summary.csv   flip rates per condition and strength
  selected_features.csv      all scored features, with p_adjusted and "selected"
  per_sample_features.csv    each sample x class feature: activation,
                             threshold, active, selected  [active only]
  0_active_features.png      how much class evidence each sample carries,
                             own class and opposite, and how strongly
                             [active only]
  1_per_feature_amplify.png  each own-class feature amplified on its own,
                             one panel per strength, vs its matched control
  2_per_feature_remove.png   each opposite-class feature removed on its own,
                             at 25 / 50 / 100% of its activation  [active only]
  3_per_sample.png           per sample: amplified, removed, and both. Only
                             the first panel with --selection class, which
                             does not remove anything.

Outputs marked [active only] need --selection active.
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

# Make the modules next to this script importable from any working directory.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gea.gea import ShallowSAE  # noqa: E402
from intervention import (  # noqa: E402
    class_feature_activity,
    compare_interventions,
    discriminative_feature_table,
    feature_intervention,
    random_active_features,
    random_feature_sets,
    select_active_features,
    select_intervention_features,
)
from intervention_plots import (  # noqa: E402
    INTERVENTION_CONDITIONS,
    plot_class_feature_activity,
    plot_intervention_distribution,
    plot_intervention_per_feature,
    plot_intervention_per_sample,
    set_class_colours,
    set_intervention_colours,
)


def parse_features(values):
    """'1427:1 702:0' -> {1: [1427], 0: [702]}"""
    selected = {}
    for item in values:
        feature, label = item.split(":")
        selected.setdefault(int(label), []).append(int(feature))
    return selected


def write_results(args, results, feature_labels, feature_rank, row_order=None):
    """Save the results table, the summary and the figures."""
    if not results:
        print("No samples matched the selection (e.g. no misclassified samples in these splits).")
        return

    df = pd.concat(results, ignore_index=True)
    df["delta_toward_correct"] = np.where(
        df["target"] == args.positive_label, df["delta_prob"], -df["delta_prob"]
    )
    df.to_csv(os.path.join(args.output_dir, "intervention_results.csv"), index=False)

    summary = (
        df.groupby(["condition", "strength"])
        .agg(
            n_samples=("sample", "nunique"),
            flip_to_correct=("flipped_to_correct", "mean"),
            mean_delta_toward_correct=("delta_toward_correct", "mean"),
        )
        .round(3)
    )
    summary.to_csv(os.path.join(args.output_dir, "intervention_summary.csv"))
    print("\n" + summary.to_string())

    cond = INTERVENTION_CONDITIONS
    plot_intervention_per_feature(
        df, sort_strength=args.plot_strength, feature_labels=feature_labels,
        feature_rank=feature_rank, min_samples=args.min_samples_per_feature,
        output_path=os.path.join(args.output_dir, "1_per_feature_amplify.png"))

    if (df["condition"] == cond["suppress_single"]).any():
        plot_intervention_per_feature(
            df, sort_strength=1.0, feature_labels=feature_labels,
            feature_rank=feature_rank, min_samples=args.min_samples_per_feature,
            suppression=True,
            output_path=os.path.join(args.output_dir, "2_per_feature_remove.png"))

    # class_role says whose features the panel moves, so that with --class_colours
    # each row can take the colour of the class actually edited.
    panels = [{"condition": cond["set"], "random_condition": cond["set_random"],
               "strength": args.plot_strength, "class_role": "own",
               "title": f"Own-class features amplified ({args.plot_strength:g}× max)"}]
    if (df["condition"] == cond["suppress_set"]).any():
        panels.append({"condition": cond["suppress_set"],
                       "random_condition": cond["suppress_set_random"],
                       "strength": 1.0, "colour": "wrong", "class_role": "opposite",
                       "title": "Opposite-class features removed"})
    if (df["condition"] == cond["both_set"]).any():
        panels.append({"condition": cond["both_set"],
                       "random_condition": cond["both_set_random"],
                       "strength": args.plot_strength, "colour": "both",
                       "title": "Both together"})
    plot_intervention_per_sample(
        df, strength=args.plot_strength, panels=panels, row_order=row_order,
        max_samples_per_class=args.max_samples_per_class,
        output_path=os.path.join(args.output_dir, "3_per_sample.png"))

    # The same interventions as the per-sample figure, collapsed into one
    # distribution each. No random arm: the question here is whether the
    # combined edit beats its own parts, and the random controls for each
    # intervention are in the figures above.
    short = {cond["set"]: "Own amplified",
             cond["suppress_set"]: "Opposite removed",
             cond["both_set"]: "Both"}
    boxes = [{"label": short[panel["condition"]], "condition": panel["condition"],
              "strength": panel["strength"]} for panel in panels]
    combined_label = next((b["label"] for b in boxes
                           if b["condition"] == cond["both_set"]), None)

    # The figure exists to compare the combined edit against its parts, so
    # without a combined edit there is nothing for it to say.
    if combined_label is None:
        print("\nNo combined intervention to compare against; "
              "skipping the distribution figure and its tests.")
    else:
        tests = compare_interventions(
            df,
            combined=(combined_label, cond["both_set"], args.plot_strength),
            singles=[(b["label"], b["condition"], b["strength"]) for b in boxes
                     if b["label"] != combined_label],
            flip_threshold=args.probability_threshold)
        if not tests.empty:
            tests.to_csv(os.path.join(args.output_dir, "intervention_tests.csv"),
                         index=False)
            print("\n" + tests.round(4).to_string(index=False))

        plot_intervention_distribution(
            df, boxes=boxes, tests=tests, combined_label=combined_label,
            flip_threshold=args.probability_threshold,
            output_path=os.path.join(args.output_dir, "4_distribution.png"))

    print(f"\nResults and plots saved to: {args.output_dir}")


def run_active(args, run, cond, class_names, labels, table, sae, data, splits, maxima):
    """Per-sample selection: the class's features the sample actually has.

    The class's discriminative features are walked in selection order and only
    those active in the sample are kept, so the intervention amplifies evidence
    the sample really shows instead of inventing it. The same walk over the
    opposite class's features gives what the sample carries against itself.

    Two selections are made from each walk. The per-feature conditions keep the
    top --top_k, which decides only which features go on trial one at a time.
    The set conditions are uncapped: they ask what happens when a sample's
    evidence is put right, and that has to mean all of it, the more so on the
    opposite side, where a sample often carries more than --top_k of them.

    The random control is drawn per sample from the features that sample also
    has, the same number of them as the condition it controls for.
    """
    if table is None:
        raise ValueError("--selection active needs --feature_annotations_path.")

    significant = table[table["p_adjusted"] < args.alpha].sort_values("fisher_p_value")
    pool = {
        int(label): significant[significant["favoured_label"] == label]["feature_id"]
                    .astype(int).tolist()
        for label in labels
    }
    thresholds = dict(zip(significant["feature_id"].astype(int), significant["threshold"]))
    # The other class's pool, keyed by the sample's own label. Not 1 - label:
    # the class labels need not be 0 and 1.
    other_pool = {l: pool[next(o for o in labels if o != l)] for l in labels}
    print("Class-associated features to choose from: "
          + ", ".join(f"{class_names[l]} {len(pool[l])}" for l in labels))

    # Only misclassified samples are intervened on; selecting for them alone
    # keeps the saved table to the samples the results are about.
    negative_label = next(l for l in labels if l != args.positive_label)
    predicted = np.where(
        np.asarray(data["prediction"], dtype=float) >= args.probability_threshold,
        args.positive_label, negative_label,
    )
    wrong = predicted != np.asarray(data["target"]).astype(int)
    rows = np.unique(np.concatenate([
        np.asarray(splits[name]).astype(int) for name in args.use_splits
    ]))
    rows = rows[wrong[rows]]

    selected, activity = select_active_features(
        sae, data["embeddings"], data["target"], pool, maxima, rows,
        thresholds=None if args.activity_threshold == "positive" else thresholds,
        top_k=args.top_k, device=args.device,
    )
    activity.to_csv(os.path.join(args.output_dir, "per_sample_features.csv"), index=False)

    # The same walk over the OPPOSITE class's features: what the sample carries
    # against itself, and so what suppression can remove.
    opposite, _ = select_active_features(
        sae, data["embeddings"], data["target"],
        other_pool, maxima, rows,
        thresholds=None if args.activity_threshold == "positive" else thresholds,
        top_k=args.top_k, device=args.device,
    )
    # The same two walks with no cap. The per-feature figures test one feature
    # at a time, so the cap there only decides which features are on trial; the
    # per-sample figure asks what happens when a sample's evidence is put
    # right, and for that the sets have to be everything the sample carries.
    uncapped = max(len(ids) for ids in pool.values())
    selected_all, _ = select_active_features(
        sae, data["embeddings"], data["target"], pool, maxima, rows,
        thresholds=None if args.activity_threshold == "positive" else thresholds,
        top_k=uncapped, device=args.device,
    )
    opposite_all, _ = select_active_features(
        sae, data["embeddings"], data["target"],
        other_pool, maxima, rows,
        thresholds=None if args.activity_threshold == "positive" else thresholds,
        top_k=uncapped, device=args.device,
    )

    row_order = plot_class_feature_activity(
        class_feature_activity(
            sae, data["embeddings"], data["target"], pool, maxima, rows,
            thresholds=None if args.activity_threshold == "positive" else thresholds,
            device=args.device),
        class_names=class_names,
        output_path=os.path.join(args.output_dir, "0_active_features.png"))

    sizes = [len(f) for f in selected.values() if f]
    print(f"Active class features per sample: {min(sizes)}-{max(sizes)} "
          f"(mean {np.mean(sizes):.1f}); "
          f"{sum(1 for f in selected.values() if not f)} samples had none and are left out.")

    activate = dict(samples="misclassified", strengths=tuple(args.strengths))
    # The control must not pick up a discriminative feature by chance.
    class_features = [f for ids in pool.values() for f in ids]

    for i, label in enumerate(labels):
        own = {r: f for r, f in selected.items()
               if f and int(data["target"][r]) == label}
        if not own:
            print(f"No samples of '{class_names[label]}' to intervene on; skipping.")
            continue
        own_all = {r: f for r, f in selected_all.items()
                   if f and int(data["target"][r]) == label}

        # Main: every active own-class feature together, then the top ones
        # one at a time.
        run(cond["set"], None, label, sample_features=own_all, **activate)

        for feature_id in sorted({f for fs in own.values() for f in fs}):
            subset = {r: [feature_id] for r, fs in own.items() if feature_id in fs}
            run(cond["single"], None, label, sample_features=subset,
                set_name=str(feature_id), **activate)

        # Control: random features the sample also has, same number per sample.
        sizes = {r: len(f) for r, f in own_all.items()}
        for draw in range(args.n_random):
            run(cond["set_random"], None, label,
                sample_features=random_active_features(
                    sae, data["embeddings"], maxima, sizes,
                    exclude=class_features, seed=args.seed + 1000 * i + draw,
                    device=args.device),
                set_name=f"random_{draw}", **activate)
            run(cond["single_random"], None, label,
                sample_features=random_active_features(
                    sae, data["embeddings"], maxima, {r: 1 for r in own},
                    exclude=class_features, seed=args.seed + 500 + 1000 * i + draw,
                    device=args.device),
                set_name=f"random_{draw}", **activate)

        # Suppression: silence the OPPOSITE class's features that the sample
        # carries. Bounded by what is there, so a removal is never synthetic.
        remove = dict(samples="misclassified", strengths=(1.0,), mode="suppress")
        # Per feature, a dose of removal to mirror the amplification panels.
        remove_dose = dict(remove, strengths=(0.25, 0.5, 1.0))
        against = {r: f for r, f in opposite.items() if f and r in own}
        against_all = {r: f for r, f in opposite_all.items() if f and r in own_all}

        run(cond["suppress_set"], None, label, sample_features=against_all, **remove)

        for feature_id in sorted({f for fs in against.values() for f in fs}):
            subset = {r: [feature_id] for r, fs in against.items() if feature_id in fs}
            run(cond["suppress_single"], None, label, sample_features=subset,
                set_name=str(feature_id), **remove_dose)

        # Combined: amplify the sample's own features and remove the opposite
        # class's in one edit.
        run(cond["both_set"], None, label, sample_features=own_all,
            sample_suppress=against_all, **activate)

        sizes_against = {r: len(f) for r, f in against_all.items()}
        for draw in range(args.n_random):
            run(cond["suppress_set_random"], None, label,
                sample_features=random_active_features(
                    sae, data["embeddings"], maxima, sizes_against,
                    exclude=class_features, seed=args.seed + 900 + 1000 * i + draw,
                    device=args.device),
                set_name=f"random_{draw}", **remove)
            # Control for the combined edit: the same counts of random
            # features the sample has, drawn together so the two sets are
            # disjoint, one amplified and one removed.
            joint = random_active_features(
                sae, data["embeddings"], maxima,
                {r: len(own_all[r]) + len(against_all.get(r, [])) for r in own_all},
                exclude=class_features, seed=args.seed + 1100 + 1000 * i + draw,
                device=args.device)
            run(cond["both_set_random"], None, label,
                sample_features={r: f[:len(own_all[r])] for r, f in joint.items()},
                sample_suppress={r: f[len(own_all[r]):] for r, f in joint.items()},
                set_name=f"random_{draw}", **activate)

            run(cond["suppress_single_random"], None, label,
                sample_features=random_active_features(
                    sae, data["embeddings"], maxima, {r: 1 for r in against},
                    exclude=class_features, seed=args.seed + 700 + 1000 * i + draw,
                    device=args.device),
                set_name=f"random_{draw}", **remove_dose)

    return row_order


def main(args):
    device = args.device if (
        args.device.startswith("cpu") or torch.cuda.is_available()
    ) else "cpu"

    class_names = (
        {int(k): v for k, v in args.class_names.items()}
        if args.class_names is not None
        else {0: "class_0", 1: "class_1"}
    )
    if len(class_names) != 2 or args.positive_label not in class_names:
        raise ValueError("class_names must contain exactly two classes, including positive_label.")
    labels = sorted(class_names)

    if args.class_colours:
        unknown = set(args.class_colours) - set(class_names.values())
        if unknown:
            raise ValueError(f"class_colours names {sorted(unknown)}, which are not "
                             f"class names ({sorted(class_names.values())}).")
        set_class_colours(args.class_colours)
    set_intervention_colours(random=args.random_colour, both=args.both_colour)

    os.makedirs(args.output_dir, exist_ok=True)

    # Data, SAE, training maxima, classifier
    data = np.load(args.embeddings_path, allow_pickle=True)
    splits = torch.load(args.splits_path, map_location="cpu", weights_only=False)

    sae = ShallowSAE(
        in_dim=args.d_z,
        latent_dim=args.d_z * args.latent_multiplier,
        sparsity_weight=args.sparsity_weight,
    )
    sae.load_state_dict(torch.load(args.checkpoint_path, map_location="cpu", weights_only=True))

    association = torch.load(args.sae_annotation_association_path, map_location="cpu", weights_only=False)
    maxima = torch.as_tensor(association["train_feature_maxima"]).float().reshape(-1)

    classifier = torch.jit.load(args.classifier_path, map_location=device).eval()

    # Feature selection
    table = None
    feature_labels = {}
    feature_rank = {}

    if args.feature_annotations_path is not None:
        feature_annotations = torch.load(args.feature_annotations_path, weights_only=False)
        table = discriminative_feature_table(
            association, feature_annotations,
            class_names=class_names,
            positive_label=args.positive_label,
            probability_threshold=args.probability_threshold,
            min_active=args.min_active,
        )
        feature_labels = dict(zip(table["feature_id"].astype(int), table["annotation"]))
        # Rank rows as the features were selected: by Fisher p-value.
        feature_rank = dict(zip(table["feature_id"].astype(int), table["fisher_p_value"]))

    if args.features:
        selected = parse_features(args.features)
        for label in labels:
            selected.setdefault(label, [])
        print("Using features given with --features.")

    elif table is not None:
        selected, table = select_intervention_features(
            table, alpha=args.alpha, top_k=args.top_k, labels=labels,
        )
        table.to_csv(os.path.join(args.output_dir, "selected_features.csv"), index=False)

    else:
        raise ValueError("Give --feature_annotations_path (from interpretation_plots.py) or --features.")

    for label in labels:
        print(f"Features for '{class_names[label]}': {selected[label] or 'none'}")

    all_selected = [f for features in selected.values() for f in features]
    if not all_selected:
        raise ValueError("No features selected. Try a larger --alpha, or give --features.")

    common = dict(
        sae_model=sae,
        classifier=classifier,
        embeddings=data["embeddings"],
        targets=data["target"],
        feature_maxima=maxima,
        splits=splits,
        use_splits=tuple(args.use_splits),
        positive_label=args.positive_label,
        probability_threshold=args.probability_threshold,
        predictions=None if args.no_prediction_check else data[args.prediction_key],
        prediction_atol=args.prediction_atol,
        sample_ids=data["entities"] if "entities" in data.files else None,
        device=device,
    )

    cond = INTERVENTION_CONDITIONS
    results = []

    def run(condition, features, target_class, **kwargs):
        df = feature_intervention(features=features, target_class=target_class, **common, **kwargs)
        if not df.empty:
            df["condition"] = condition
            df["class"] = class_names[target_class]
            results.append(df)

    if args.selection == "active":
        row_order = run_active(args, run, cond, class_names, labels, table, sae,
                               data, splits, maxima)
        write_results(args, results, feature_labels, feature_rank, row_order=row_order)
        return

    for i, label in enumerate(labels):
        own = selected[label]
        other = [f for other_label in labels if other_label != label for f in selected[other_label]]
        if not own:
            print(f"No features for '{class_names[label]}'; skipping its misclassified samples.")
            continue

        activate = dict(samples="misclassified", strengths=tuple(args.strengths))

        # Main: true-class features, each alone and all together.
        run(cond["single"], own, label, **activate)
        run(cond["set"], [own], label, **activate)

        # Control: random live features (same numbers), excluding all selected features.
        run(cond["single_random"],
            random_feature_sets(maxima, 1, args.n_random, exclude=all_selected, seed=args.seed + i),
            label, **activate)
        run(cond["set_random"],
            random_feature_sets(maxima, len(own), args.n_random, exclude=all_selected,
                                seed=args.seed + 100 + i),
            label, **activate)

        # Control: features of the wrong class.
        if other:
            run(cond["set_wrong"], [other], label, **activate)

    write_results(args, results, feature_labels, feature_rank)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Activate SAE features in misclassified graph embeddings and test whether the prediction changes."
    )

    # Inputs from the GEA workflow
    parser.add_argument("--embeddings_path", required=True, help="Graph embeddings .npz (same file as the GEA stages).")
    parser.add_argument("--splits_path", required=True, help="Splits file from train_sae.py.")
    parser.add_argument("--checkpoint_path", required=True, help="Trained SAE weights from train_sae.py.")
    parser.add_argument("--sae_annotation_association_path", required=True,
                        help="Output of sae_annotation_association.py (activations and training maxima).")
    parser.add_argument("--feature_annotations_path", default=None,
                        help="feature_annotations.pt saved by interpretation_plots.py. Needed for "
                             "automatic feature selection and for feature names in the plots.")
    parser.add_argument("--d_z", type=int, default=1200, help="Embedding dimension.")
    parser.add_argument("--latent_multiplier", type=int, default=8)
    parser.add_argument("--sparsity_weight", type=float, default=1e-3)

    # Classifier
    parser.add_argument("--classifier_path", required=True,
                        help="TorchScript file of the prediction head (embeddings -> logits).")
    parser.add_argument("--no_prediction_check", action="store_true",
                        help="Skip the check that the classifier reproduces the stored predictions.")
    parser.add_argument("--prediction_atol", type=float, default=1e-4,
                        help="Allowed difference between recomputed and stored predictions (default: 1e-4).")
    parser.add_argument("--prediction_key", default="prediction")

    # Feature selection
    parser.add_argument("--features", nargs="+", default=None, metavar="FEATURE:LABEL",
                        help="Manual features with the class they favour, e.g. 1427:1 702:0. "
                             "Overrides automatic selection.")
    parser.add_argument("--alpha", type=float, default=0.05,
                        help="Maximum FDR-adjusted Fisher p-value for automatic selection (default: 0.05).")
    parser.add_argument("--top_k", type=int, default=5,
                        help="Features per class, or at most this many per sample with "
                             "--selection active (default: 5).")
    parser.add_argument("--selection", choices=["class", "active"], default="active",
                        help="active: each sample gets the most discriminative features of its "
                             "class that are actually active in it, so a silent feature is "
                             "skipped for the next one down the list, and the opposite class's "
                             "active features can be removed. class: one set of features per "
                             "class, edited in every sample of that class (default: active).")
    parser.add_argument("--activity_threshold", choices=["annotation", "positive"],
                        default="annotation",
                        help="With --selection active, when a feature counts as present in a "
                             "sample. annotation: above the threshold its annotation was scored "
                             "with. positive: any activation above 0 (default: annotation).")
    parser.add_argument("--min_samples_per_feature", type=int, default=1,
                        help="Drop features from the per-feature plots if they were tested on "
                             "fewer than this many samples. Only bites with --selection active, "
                             "where a feature is edited in the samples that carry it "
                             "(default: 1, keep every feature).")
    parser.add_argument("--min_active", type=int, default=10,
                        help="Minimum number of correctly classified samples in which a feature is active "
                             "to be scored (default: 10, as in interpretation_plots.py).")

    # Intervention
    parser.add_argument("--use_splits", nargs="+", default=["test"], choices=["train", "val", "test"],
                        help="Splits to take samples from (default: test).")
    parser.add_argument("--strengths", type=float, nargs="+", default=[0.5, 1, 2],
                        help="Target activations, in units of each feature's training maximum (default: 0.5 1 2).")
    parser.add_argument("--n_random", type=int, default=20, help="Random feature draws per control (default: 20).")
    parser.add_argument("--seed", type=int, default=0)

    # Classes
    parser.add_argument("--class_names", type=json.loads, default=None,
                        help='JSON mapping of class labels to names, e.g. \'{"0": "class_0", "1": "class_1"}\'.')
    parser.add_argument("--positive_label", type=int, default=1)
    parser.add_argument("--probability_threshold", type=float, default=0.5)

    # Output
    parser.add_argument("--output_dir", default="intervention_results")
    parser.add_argument("--plot_strength", type=float, default=0.5,
                        help="Strength shown in the per-sample plot, and used to order the rows "
                             "of the per-feature plot (default: 0.5).")
    parser.add_argument("--max_samples_per_class", type=int, default=10,
                        help="Rows per true class in the per-sample figure (default: 10). "
                             "Beyond that, half the rows go to the samples with the lowest "
                             "probability of the correct class and half to the ones nearest "
                             "the decision boundary. 0 shows every misclassified sample.")
    parser.add_argument("--class_colours", type=json.loads, default=None,
                        help='JSON mapping of class names to colours, e.g. '
                             '\'{"insoluble": "#BADBC6", "soluble": "#CEAFE1"}\'. Each edited '
                             'feature is then drawn in the colour of the class it belongs to and '
                             'the legends name that class. Without this, edits to a sample\'s own '
                             'class are blue and edits to the opposite class orange.')
    parser.add_argument("--random_colour", default=None,
                        help="Colour of the random-feature controls (default: grey).")
    parser.add_argument("--both_colour", default=None,
                        help="Colour of the panel that amplifies and removes together "
                             "(default: crimson).")
    parser.add_argument("--device", default="cuda")

    main(parser.parse_args())
