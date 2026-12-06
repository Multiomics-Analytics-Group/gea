from copyreg import pickle
import os
import argparse
import torch
import json
import pickle

from gea.results import (
    plot_feature_activity_upset,
    build_feature_annotations,
    plot_top_feature_annotations,
    calculate_feature_metrics,
    select_features,
    plot_selected_features,
    load_annotation_hierarchy,
    plot_hierarchy_decoder_umap,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyse GEA results and generate SAE feature annotation plots."
    )

    # Input files
    parser.add_argument(
        "--gea_result_path",
        type=str,
        required=True,
        help="Path to the GEA results obtained with gea_pipeline.py.",
    )
    parser.add_argument(
        "--sae_annotation_association_path",
        type=str,
        required=True,
        help="Path to the SAE annotation association results obtained with sae_annotation_association.py.",
    )

    # Output directory
    parser.add_argument(
        "--output_dir",
        type=str,
        default="gea_results",
        help="Name or path of the directory where all generated plots will be saved (default: gea_results).",
    )

    # Feature annotation thresholds
    parser.add_argument(
        "--min_categorical_mean",
        type=float,
        default=0.60,
        help="Minimum mean association score required for a categorical feature annotation (default: 0.60).",
    )
    parser.add_argument(
        "--max_categorical_gap",
        type=float,
        default=0.20,
        help="Maximum allowed difference between validation and test association scores for categorical annotations (default: 0.20).",
    )
    parser.add_argument(
        "--min_categorical_test",
        type=float,
        default=0.50,
        help="Minimum test association score required for a categorical feature annotation (default: 0.50).",
    )
    parser.add_argument(
        "--min_numeric_mean",
        type=float,
        default=0.50,
        help="Minimum mean association score required for a numeric feature annotation (default: 0.50).",
    )
    parser.add_argument(
        "--max_numeric_gap",
        type=float,
        default=0.20,
        help="Maximum allowed difference between validation and test association scores for numeric annotations (default: 0.20).",
    )
    parser.add_argument(
        "--min_numeric_test",
        type=float,
        default=0.40,
        help="Minimum test association score required for a numeric feature annotation (default: 0.40).",
    )

    # Feature annotation plots
    parser.add_argument(
        "--top_k_annotations",
        type=int,
        default=30,
        help="Number of top categorical or numeric feature annotations to display in the corresponding plot (default: 30).",
    )
    parser.add_argument(
        "--is_numeric",
        action="store_true",
        help="Generate the numeric feature annotation plot in addition to the categorical feature annotation plot.",
    )

    # Discriminative feature proportions
    parser.add_argument(
        "--class_names",
        type=json.loads,
        default=None,
        help='Mapping between class labels and class names, provided as a JSON dictionary (e.g. \'{"0": "insoluble", "1": "soluble"}\'). Defaults to {0: "class_0", 1: "class_1"}.',
    )
    parser.add_argument(
        "--positive_label",
        type=int,
        default=1,
        help="Label identifying the positive class used in the discriminative feature analysis (default: 1).",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=10,
        help="Number of top discriminative features to include in the feature proportion plots (default: 10).",
    )
    parser.add_argument(
        "--probability_threshold",
        type=float,
        default=0.5,
        help="Probability threshold used to assign predicted class labels when evaluating feature activations (default: 0.5).",
    )
    parser.add_argument(
        "--min_active",
        type=int,
        default=10,
        help="Minimum number of active samples required for a feature to be included in the discriminative feature analysis (default: 10).",
    )
    parser.add_argument(
        "--ylim",
        type=float,
        nargs=2,
        default=(0, 1),
        metavar=("YMIN", "YMAX"),
        help="Lower and upper limits of the y-axis in the discriminative feature proportion plots (default: 0 1).",
    )
    parser.add_argument(
        "--ranking_metric_categorical",
        type=str,
        default="absolute_frequency_difference",
        choices=["absolute_frequency_difference", "specificity_score", "frequency_difference",
                 "positive_error_frequency_difference", "absolute_frequency_difference",
                 "balanced_accuracy", "odds_ratio", "precision_difference"],
        help="Metric used to rank features for selection in the discriminative feature analysis (default: absolute_frequency_difference).",
    )

    parser.add_argument(
        "--ranking_metric_numeric",
        type=str,
        default="absolute_class_correlation_difference",
        choices=["absolute_class_correlation_difference", "class_correlation_difference", "mean_absolute_correlation",
                 "positive_error_correlation_difference", "negative_error_correlation_difference"],
        help="Metric used to rank features for selection in the discriminative feature analysis (default: absolute_frequency_difference).",
    )

    parser.add_argument(
        "--max_fdr",
        type=float,
        default=None,
        help="Maximum false discovery rate (FDR) allowed for feature selection in the discriminative feature analysis. If None, no FDR threshold is applied (default: None).",
    )

    parser.add_argument(
        "--activation_thresholds",
        type=float,
        nargs="+",
        default=[0, 0.15, 0.5, 0.6, 0.8],
        help="One or more activation thresholds."
    )

    # Hierarchy-focused decoder UMAP (optional)
    parser.add_argument(
        "--hierarchy_path",
        type=str,
        default=None,
        help="Optional JSON file with an annotation hierarchy, as a nested dictionary "
             "{term: {child: {...}}} using the dataset's annotation names. If given, a UMAP of "
             "the SAE decoder weights is plotted, highlighting the features below --focus_term.",
    )
    parser.add_argument(
        "--focus_term",
        type=str,
        default=None,
        help="Hierarchy term whose descendants are highlighted in the decoder UMAP "
             "(required with --hierarchy_path).",
    )

    args = parser.parse_args()

    if args.hierarchy_path is not None and args.focus_term is None:
        parser.error("--focus_term is required when --hierarchy_path is given.")

    return args


def main(args):

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Load GEA results
    gea_result = torch.load(args.gea_result_path, weights_only=False)

    # Plot feature activity
    plot_feature_activity_upset(
        gea_result,
        feature_key="active_features",
        title="Active features across data splits",
        output_path=os.path.join(
            args.output_dir, "feature_activity_upset.png"
        ),
        figsize=(9, 5),
    )

    # Build feature annotations
    feature_annotations = build_feature_annotations(
        gea_result["concept_feature_pairs"],
        gea_result["numeric_feature_pairs"],
        min_categorical_mean=args.min_categorical_mean,
        max_categorical_gap=args.max_categorical_gap,
        min_categorical_test=args.min_categorical_test,
        min_numeric_mean=args.min_numeric_mean,
        max_numeric_gap=args.max_numeric_gap,
        min_numeric_test=args.min_numeric_test,
    )

    torch.save(
        feature_annotations,
        os.path.join(args.output_dir, "feature_annotations.pt"),
    )

    # Plot categorical annotations
    plot_top_feature_annotations(
        feature_annotations,
        annotation_type="categorical",
        title=None,
        top_k=args.top_k_annotations,
        path=os.path.join(
            args.output_dir, "top_categorical_features.png"
        ),
    )

    # Plot numeric annotations
    if args.is_numeric:
        plot_top_feature_annotations(
            feature_annotations,
            annotation_type="numeric",
            title=None,
            top_k=args.top_k_annotations,
            path=os.path.join(
                args.output_dir, "top_numeric_features.png"
            ),
        )

    # Load SAE annotation associations
    sae_annotation_association = torch.load(
        args.sae_annotation_association_path,
        weights_only=False,
    )

    # Plot discriminative feature proportions
    class_names = (
        {int(label): name for label, name in args.class_names.items()}
        if args.class_names is not None
        else None
    )

    categorical_metrics = calculate_feature_metrics(
        class_activations=sae_annotation_association,
        feature_annotations=feature_annotations,
        class_names=class_names,
        positive_label=args.positive_label,
        probability_threshold=args.probability_threshold,
        accepted_only=True,
        activation_thresholds=args.activation_thresholds,
        annotation_type="categorical",
    )

    with open(os.path.join(args.output_dir, "categorical_feature_metrics.pkl"), "wb") as f:
        pickle.dump(categorical_metrics, f)

    categorical_selected_features = select_features(
        categorical_metrics,
        ranking_metric=args.ranking_metric_categorical,
        top_k=args.top_k,
        max_fdr=args.max_fdr,
    )

    plot_selected_features(
        metrics=categorical_metrics,
        selected_features=categorical_selected_features,
        figsize_per_feature=(5, 3.5),
        ylim=args.ylim,
        output_path=os.path.join(
            args.output_dir, "categorical_discriminative_feature_proportions.png"
        ),
    )

    # Decoder UMAP focused on a hierarchy term (only if a hierarchy is given)
    if args.hierarchy_path is not None:
        hierarchy = load_annotation_hierarchy(args.hierarchy_path)
        safe_term = "".join(c if c.isalnum() else "_" for c in args.focus_term).strip("_")

        umap_table = plot_hierarchy_decoder_umap(
            gea_result=gea_result,
            feature_annotations=feature_annotations,
            class_activations=sae_annotation_association,
            hierarchy=hierarchy,
            focus_term=args.focus_term,
            class_names=class_names,
            output_path=os.path.join(
                args.output_dir, f"hierarchy_decoder_umap_{safe_term}.png"
            ),
        )

        if umap_table is not None:
            umap_table.to_csv(
                os.path.join(args.output_dir, f"hierarchy_decoder_umap_{safe_term}.csv"),
                index=False,
            )

    if args.is_numeric:
        numeric_metrics = calculate_feature_metrics(
                class_activations=sae_annotation_association,
                feature_annotations=feature_annotations,
                class_names=class_names,
                positive_label=args.positive_label,
                probability_threshold=args.probability_threshold,
                accepted_only=True,
                activation_thresholds=args.activation_thresholds,
                annotation_type="numeric",
        )
    
        with open(os.path.join(args.output_dir, "numeric_feature_metrics.pkl"), "wb") as f:
            pickle.dump(numeric_metrics, f)
    
        numeric_selected_features = select_features(
            numeric_metrics,
            ranking_metric=args.ranking_metric_numeric,
            top_k=args.top_k,
            max_fdr=None,
        )
    
        plot_selected_features(
            metrics=numeric_metrics,
            selected_features=numeric_selected_features,
            figsize_numeric=(10,1),
            ylim=args.ylim,
            output_path=os.path.join(
                args.output_dir, "numeric_discriminative_feature_proportions.png"
            ),
        )



if __name__ == "__main__":
    args = parse_args()
    main(args)