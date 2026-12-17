# Feature intervention

Tests whether the SAE features found by GEA actually drive a classifier's
predictions. For misclassified samples, the graph embedding is edited along the
SAE decoder direction of features associated with the sample's **true** class,
and the classifier is run again. If the prediction flips to the correct class,
more often than with random features, the classifier relies on those features.

Every edit uses the same update, and differs only in how `z_new` is set:

```
z       = SAE encoder(x)                       current feature activations
x_new   = x + Σ_f (z_new_f − z_f) × W_dec[f]   only the chosen features change

amplify   z_new_f = max(z_f, strength × max_f)   never lowers a feature
suppress  z_new_f = (1 − strength) × z_f        strength 1 removes it entirely
```

`max_f` is the feature's training maximum, so strength is in units of how
strongly the feature ever fires. Amplification is applied to features of the
sample's **true** class; suppression to the features of the **opposite** class
that the sample carries. The combined condition does both in one edit, on
disjoint feature sets. Because the head is linear, the combined change in the
logit is the sum of the two separate ones (checked: max discrepancy 7e-05), so
that panel shows the size of the joint move, not an interaction.

**Controls.** For every condition, the control is drawn per sample from the
features that sample *also* has active, excluding all class-associated
features, matched in number to the real edit and repeated `--n_random` times.
The control undergoes the same operation as the condition it controls for.

## Requirements

- **Graph-level embeddings** (one embedding per sample) and **binary classification**.
- The four GEA workflow scripts already run, in this order, on the same
  embeddings `.npz`: `train_sae.py`, `gea_pipeline.py`,
  `sae_annotation_association.py` and `interpretation_plots.py`. The
  intervention reads files they produce, so it is run after them.
- The classifier's **prediction head**: the module that takes these embeddings
  as input and outputs logits, saved as TorchScript:

  ```python
  head = model.classifier.eval()                 # your model's prediction head
  torch.jit.trace(head, example_embeddings).save("classifier.pt")
  ```

  It must output `(N, 2)` logits, or `(N,)` / `(N, 1)` for the positive class.
  The `prediction` field of the embeddings `.npz` must come from this head (the
  script checks this before editing anything; `--no_prediction_check` skips it).

## Usage

```bash
python feature_intervention/feature_intervention.py \
    --embeddings_path graph_embeddings.npz \
    --splits_path splits.pt \
    --checkpoint_path sae_model.pt \
    --sae_annotation_association_path sae_annotation_association.pt \
    --feature_annotations_path gea_results/feature_annotations.pt \
    --d_z 1200 --latent_multiplier 8 \
    --classifier_path classifier.pt \
    --class_names '{"0": "class_0", "1": "class_1"}' \
    --output_dir intervention_results
```

`--d_z`, `--latent_multiplier` and `--sparsity_weight` must match the values
used to train the SAE.

**Feature selection.** By default, every annotated feature is scored with
Fisher's exact test (active in correctly classified samples of one class vs the
other, as in GEA's discriminative feature plot). P-values are
Benjamini-Hochberg adjusted, and the features with adjusted p < `--alpha` are
kept. Each feature's class is the class it is more often active in. Use
`--features 1427:1 702:0` (feature:class) to choose by hand.

**What gets edited in each sample** is set by `--selection`:

- `active` (default): per sample, the class's features in selection order that
  are actually active in it, so a feature is never switched on in a sample that
  does not show it. Most samples therefore get fewer than `--top_k`. The per-feature
  figures use the top `--top_k` of those, which decides only which features go
  on trial one at a time; the per-sample figure uses **all** of them, since it
  asks what happens when a sample's evidence is put right. The opposite
  class's active features are selected the same way and are what suppression
  removes. `--activity_threshold` chooses between the feature's annotation
  threshold (default) and any activation above zero.
- `class`: the same `--top_k` features of the sample's class, edited in every
  sample of that class whether or not they are active in it. Nothing is
  removed in this mode, so `0_active_features.png`,
  `2_per_feature_remove.png` and `per_sample_features.csv` are not written and
  `3_per_sample.png` has only its amplification panel.

Other options: `--use_splits` (default `test`; e.g. `val test`), `--strengths`
(default `0.5 1 2`, in units of each feature's training maximum), `--n_random`
(random draws per control, default 20), `--min_active`, `--plot_strength`
(which of `--strengths` the per-sample figure shows, default `0.5`),
`--min_samples_per_feature` (leave features tested on too few samples out of
the per-feature figures). Run with `--help` for all options.

## Outputs

| File | Content |
|---|---|
| `intervention_results.csv` | One row per sample × feature set × strength × condition |
| `intervention_summary.csv` | Flip-to-correct rate and mean probability change per condition and strength |
| `selected_features.csv` | All scored features with adjusted p-values; `selected` marks the ones used |
| `per_sample_features.csv` | Each sample × class feature, with its activation, threshold, and whether it was active and selected (`--selection active` only) |
| `0_active_features.png` | How many class-associated features each sample carries, own class and opposite, and the activation of each |
| `1_per_feature_amplify.png` | Each own-class feature amplified on its own, one panel per strength, over its matched control |
| `2_per_feature_remove.png` | Each opposite-class feature removed on its own, at 25 / 50 / 100% of its activation |
| `3_per_sample.png` | Each misclassified sample's probability of its correct class: before, after a random set, and after amplification / removal / both |

## Files

- `feature_intervention.py`: the command-line script.
- `intervention.py`: feature scoring and selection, random controls, and the intervention itself.
- `intervention_plots.py`: the plots.
