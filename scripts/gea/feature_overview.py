"""
Draw the feature-overview figures for a trained SAE.

Runs after ``gea_pipeline.py``. Reads the annotation search results, measures
how the accepted features relate to the dataset variables, the predicted class
and the annotation terms, and writes four figures plus the tables behind them.

The embedding file must be the one holding the original annotation values, as
``gea_pipeline.py`` replaces them with their binarised form in place.

The measurements cover every sample in the embedding file, not only the
evaluation split, because the figures describe what the features encode rather
than scoring the model.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gea.analysis import detect_numeric_annotation_types
from gea.dataloader import EmbeddingDataset
from gea.gea import ShallowSAE
from gea.results import (
    accepted_annotation_variables,
    annotation_bin_curves,
    annotation_effect_matrix,
    annotation_parents,
    build_feature_annotations,
    feature_activity_table,
    load_annotation_hierarchy,
    plot_annotation_bins,
    plot_annotation_specificity,
    plot_feature_overview,
    plot_term_heatmap,
    select_overview_features,
    term_enrichment,
)


def load_sae(args, device):
    """Build the trained SAE and return it ready for inference."""
    sae = ShallowSAE(
        in_dim=args.d_z,
        latent_dim=args.d_z * args.latent_multiplier,
        sparsity_weight=args.sparsity_weight,
    ).to(device)

    checkpoint = torch.load(
        args.checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    sae.load_state_dict(checkpoint)
    sae.eval()

    return sae


def normalised_activations(sae, embeddings, maxima, device, batch_size):
    """Feature activations divided by their training maxima.

    Features with a missing or non-positive maximum cannot be normalised and
    are returned as NaN, which excludes them from every downstream comparison.
    """
    batches = []
    with torch.no_grad():
        for start in range(0, len(embeddings), batch_size):
            batch = embeddings[start : start + batch_size].to(device)
            activations, _ = sae(batch)
            batches.append(activations.cpu().numpy())

    activations = np.concatenate(batches)

    usable = np.isfinite(maxima) & (maxima > 0)
    normalised = np.full(activations.shape, np.nan, dtype=float)
    normalised[:, usable] = activations[:, usable] / maxima[usable]

    return normalised


def load_run(args, device):
    """Read one GEA run into the frames the overview functions expect."""
    dataset = EmbeddingDataset(
        args.embeddings_path,
        prediction_key=args.prediction_key,
    )
    entities = np.array([str(entity) for entity in dataset.entities])

    maxima = torch.load(args.maxima_path, map_location="cpu", weights_only=False)
    maxima = np.asarray(maxima["max_features"], dtype=float)

    sae = load_sae(args, device)
    normalised = normalised_activations(
        sae, dataset.embeddings, maxima, device, args.batch_size
    )

    continuous, counts, binary = detect_numeric_annotation_types(dataset)
    annotations = pd.DataFrame(list(dataset.annotations), index=entities)

    def frame(names):
        columns = [name for name in annotations.columns if name in set(names)]
        return annotations[columns].apply(pd.to_numeric, errors="coerce")

    splits = torch.load(args.splits_path, map_location="cpu", weights_only=False)
    split_of = pd.Series("unused", index=entities)
    for name, indices in splits.items():
        split_of.iloc[np.asarray(indices)] = name

    prediction = np.asarray(dataset.predictions, dtype=float)
    prediction = (prediction >= args.classification_threshold).astype(int)

    return {
        "entities": entities,
        "activations": pd.DataFrame(normalised, index=entities),
        "numeric_variables": continuous + counts,
        "values": frame(continuous + counts),
        "terms": frame(binary).fillna(0),
        "prediction": prediction,
        "target": np.asarray(dataset.targets).astype(int),
        "splits": split_of,
        "n_continuous": len(continuous),
        "n_counts": len(counts),
        "n_binary": len(binary),
    }


def load_annotation_pairs(args, numeric_variables, class_names):
    """Accepted feature-variable pairs from the annotation-association results."""
    results = torch.load(args.gea_result_path, weights_only=False)

    feature_annotations = build_feature_annotations(
        results["concept_feature_pairs"],
        results["numeric_feature_pairs"],
        min_categorical_mean=args.min_categorical_mean,
        max_categorical_gap=args.max_categorical_gap,
        min_categorical_test=args.min_categorical_test,
        min_numeric_mean=args.min_numeric_mean,
        max_numeric_gap=args.max_numeric_gap,
        min_numeric_test=args.min_numeric_test,
    )

    pairs = pd.concat(
        [
            accepted_annotation_variables(
                feature_annotations, numeric_variables, class_names, kind
            )
            for kind in ("numeric", "categorical")
        ],
        ignore_index=True,
    )
    pairs = pairs.sort_values("score", ascending=False, kind="stable")
    pairs = pairs.drop_duplicates(["feature", "variable"]).reset_index(drop=True)

    return feature_annotations, pairs


def main(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    )

    run = load_run(args, device)

    class_names = args.class_names
    if class_names:
        class_names = {int(label): name for label, name in class_names.items()}

    feature_annotations, pairs = load_annotation_pairs(
        args, run["numeric_variables"], class_names
    )

    print(f"Samples                : {len(run['entities']):,}")
    print(f"Continuous / count     : {run['n_continuous']} / {run['n_counts']}")
    print(f"Binary terms           : {run['n_binary']}")
    print(f"Annotated features     : {len(feature_annotations)}")
    print(
        f"Feature-variable pairs : {len(pairs)} over "
        f"{pairs['feature'].nunique() if len(pairs) else 0} features"
    )

    if not len(pairs):
        print(
            "No accepted annotation maps to a numeric dataset variable, so the "
            "overview figures cannot be drawn for this run."
        )
        return

    features = sorted(pairs["feature"].unique())
    active = run["activations"][features] > args.activation_threshold

    activity = feature_activity_table(
        active,
        run["prediction"],
        run["target"],
        run["splits"],
        positive_label=args.positive_label,
    )

    parents = None
    if args.hierarchy_path:
        hierarchy_path = Path(args.hierarchy_path)
        if not hierarchy_path.exists():
            raise FileNotFoundError(f"No annotation hierarchy at {hierarchy_path}.")
        parents = annotation_parents(load_annotation_hierarchy(hierarchy_path))
        print(f"Hierarchy terms        : {len(parents)}")

    delta, annotated, specificity = annotation_effect_matrix(
        active, run["values"], pairs, parents
    )
    summary = activity.merge(specificity, on="feature")

    curves = annotation_bin_curves(
        active,
        run["values"],
        dict(zip(specificity["feature"], specificity["leading_variable"])),
        run["prediction"],
        n_bins=args.n_bins,
        positive_label=args.positive_label,
    )

    enrichment = pd.DataFrame()
    if run["terms"].shape[1]:
        enrichment = term_enrichment(
            active, run["terms"], min_term_samples=args.min_term_samples
        )

    summary.to_csv(output_dir / "features.csv", index=False)
    delta.to_csv(output_dir / "annotation_delta.csv")
    annotated.to_csv(output_dir / "annotation_accepted.csv")
    pairs.to_csv(output_dir / "annotation_pairs.csv", index=False)
    curves.to_csv(output_dir / "bin_curves.csv", index=False)
    if not enrichment.empty:
        enrichment.to_csv(output_dir / "term_enrichment.csv", index=False)

    significant = int((enrichment["q_value"] <= 0.05).sum()) if not enrichment.empty else 0
    print(f"Effect matrix          : {delta.shape[0]} features x {delta.shape[1]} variables")
    print(f"Bin curves             : {curves['feature'].nunique()} features")
    print(f"Enriched terms         : {significant} of {len(enrichment)} tests at q <= 0.05")

    selected = select_overview_features(
        summary,
        top_k=args.top_k,
        min_active=args.min_active,
        min_share=args.min_share,
        rank_by=args.rank_by,
    )
    selected.to_csv(output_dir / "selected_features.csv", index=False)
    print(f"Features in figures    : {len(selected)} of {len(summary)}")

    rows = list(selected["feature"])
    drawn = {
        "overview_features.png": plot_feature_overview(
            selected,
            output_dir / "overview_features.png",
            class_names,
        ),
        "overview_specificity.png": plot_annotation_specificity(
            selected,
            delta.loc[delta.index.intersection(rows)],
            annotated.loc[annotated.index.intersection(rows)],
            output_dir / "overview_specificity.png",
            class_names,
            parents=parents,
        ),
        "overview_bins.png": plot_annotation_bins(
            selected,
            curves[curves["feature"].isin(rows)],
            output_dir / "overview_bins.png",
            class_names,
            positive_label=args.positive_label,
        ),
        "overview_terms.png": (
            plot_term_heatmap(
                selected,
                enrichment,
                output_dir / "overview_terms.png",
                class_names,
                positive_label=args.positive_label,
            )
            if not enrichment.empty
            else False
        ),
    }

    for name, was_drawn in drawn.items():
        print(f"  {name:28s} {'drawn' if was_drawn else 'skipped'}")

    print(f"\nWrote figures and tables to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--embeddings_path", required=True)
    parser.add_argument("--splits_path", required=True)
    parser.add_argument("--checkpoint_path", required=True)

    parser.add_argument(
        "--gea_result_path",
        required=True,
        help="Annotation search results written by gea_pipeline.py.",
    )

    parser.add_argument(
        "--maxima_path",
        type=Path,
        required=True,
        help="Path to the saved training feature maxima.",
    )

    parser.add_argument(
        "--hierarchy_path",
        default=None,
        help="Annotation hierarchy as JSON. Without it the specificity panel is omitted.",
    )

    parser.add_argument("--output_dir", required=True)

    parser.add_argument(
        "--prediction_key",
        choices=("prediction", "prediction_atom_ffn", "prediction_bond_ffn"),
        default="prediction",
    )

    parser.add_argument("--d_z", type=int, default=1200)
    parser.add_argument("--latent_multiplier", type=int, default=8)
    parser.add_argument("--sparsity_weight", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", default="cuda")

    parser.add_argument("--classification_threshold", type=float, default=0.5)
    parser.add_argument("--positive_label", type=int, default=1)

    parser.add_argument(
        "--class_names",
        type=json.loads,
        default=None,
        help='Dictionary mapping class labels to names (e.g. \'{"0": "insoluble", "1": "soluble"}\').',
    )

    parser.add_argument(
        "--activation_threshold",
        type=float,
        default=0.0,
        help="Normalised activation above which a feature counts as active.",
    )

    parser.add_argument("--min_categorical_mean", type=float, default=None)
    parser.add_argument("--max_categorical_gap", type=float, default=None)
    parser.add_argument("--min_categorical_test", type=float, default=None)
    parser.add_argument("--min_numeric_mean", type=float, default=None)
    parser.add_argument("--max_numeric_gap", type=float, default=None)
    parser.add_argument("--min_numeric_test", type=float, default=None)

    parser.add_argument("--n_bins", type=int, default=10)
    parser.add_argument("--min_term_samples", type=int, default=10)

    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--min_active", type=int, default=20)
    parser.add_argument("--min_share", type=float, default=0.01)
    parser.add_argument(
        "--rank_by",
        choices=("prediction_lean", "target_lean", "leading_delta", "specificity_gap"),
        default="prediction_lean",
    )

    main(parser.parse_args())
