# `medlatents.evaluation`

Metrics used to evaluate tokenizers and latent generators. Full API docs:
`docs/api/evaluation.rst`.

| Module | Contents |
| --- | --- |
| `reconstruction.py` | `calculate_psnr`, `calculate_ssim` (Gaussian 11x11 window, valid region, range [-1, 1]) |
| `fid.py` | `fid_from_features`, `bootstrap_fid_real_vs_gen`, `bootstrap_fid_noise_floor` |
| `memorization.py` | `InceptionPool3FeatureExtractor` (192-d FID-192 features), `memorization_metrics`, `memorization_pairs`, `nearest_neighbor_gallery_pairs` |
| `generative.py` | `calculate_fid` (torch front end to `fid_from_features`), `calculate_precision_recall`, `calculate_nll`, streaming `FIDCalculator` / `PrecisionRecallCalculator` |
| `features.py` | `get_feature_extractor("inception" \| "radimagenet")` for the streaming calculators |
| `classifier_utility.py` | grayscale ResNet-18 classifier, AUC evaluation, classifier-feature ("domain") FID |
| `factorial.py` | sum-of-squares decomposition and mean ranks for tokenizer x generator grids |

## Conventions

- **PSNR/SSIM** take `(reference, prediction)`. Pass `data_range` explicitly
  (`1.0` for images in [0, 1]); if omitted it is inferred from the reference
  only. PSNR is computed from the MSE pooled over the batch.
- **FID-192** (the paper's metric) uses the TF-ported FID Inception network
  via `torchmetrics` with `feature=192`, i.e. the second max-pool block, not
  the 2048-d pool3 layer. Values are not comparable to standard FID-2048.
  `InceptionPool3FeatureExtractor` extracts exactly these features.
- `get_feature_extractor("inception")` is torchvision's ImageNet InceptionV3
  (2048-d) and is *not* the FID network. `"radimagenet"` needs a weights file
  (`model_path=...`) and otherwise falls back to that InceptionV3 with a warning.
- **Bootstrap**: `bootstrap_fid_real_vs_gen` resamples both feature sets with
  replacement; its `mean` sits above the full-sample `point` estimate because
  FID is biased upward at finite sample size.
- **NLL** (`calculate_nll`) is teacher-forced next-token NLL for causal models;
  pass `bos_token` if the model was trained with a BOS prefix.
- **Memorization**: cosine distances in the 192-d feature space.
  `memorization_ratio = median d(gen, NN train) / median d(train, NN other train)`;
  `auth_pct` is the fraction of generated samples closer to their nearest
  training image than that image is to its own nearest neighbour (higher means
  more copy-like).

## Example

```python
from medlatents.evaluation import (
    InceptionPool3FeatureExtractor,
    bootstrap_fid_real_vs_gen,
    fid_from_features,
    memorization_metrics,
)

extractor = InceptionPool3FeatureExtractor(device="cuda")
real = extractor.extract(real_uint8)  # (N, 192)
gen = extractor.extract(generated_uint8)

fid = fid_from_features(real.numpy(), gen.numpy())
ci = bootstrap_fid_real_vs_gen(real.numpy(), gen.numpy(), B=200)
mem = memorization_metrics(gen, extractor.extract(train_uint8))
```

The scripts that produced the paper's numbers are
`scripts/evaluate_chestmnist_generation.py` (FID-192),
`scripts/fid_bootstrap.py`, `scripts/memorization_probe.py` and
`scripts/compute_domain_fid.py`.
