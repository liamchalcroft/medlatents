"""Latent-space sanity statistics for generated MedMNIST samples.

Generated samples are unconditional, so they are compared with the reference
split as *distributions*, never element by element:

- discrete: codebook usage and entropy, and the total-variation distance
  between generated and reference token frequencies
- continuous: summary statistics and the 1-D Wasserstein distance between the
  pooled generated and reference latent values

Image-space quality (FID-192) is computed by
``scripts/evaluate_chestmnist_generation.py``.

Usage:
    # Evaluate discrete generation
    python examples/evaluate_medmnist.py \
        --generated generated_tokens.npz \
        --ground_truth test_tokens.npz \
        --token_type discrete \
        --vocab_size 512

    # Evaluate continuous generation
    python examples/evaluate_medmnist.py \
        --generated generated_latents.npz \
        --ground_truth test_latents.npz \
        --token_type continuous
"""

from __future__ import annotations

import argparse
import os

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate generated MedMNIST samples")

    parser.add_argument(
        "--generated", type=str, required=True, help="Path to generated samples NPZ"
    )
    parser.add_argument(
        "--ground_truth", type=str, default=None, help="Path to ground truth samples NPZ"
    )
    parser.add_argument("--token_type", type=str, choices=["discrete", "continuous"], required=True)

    parser.add_argument(
        "--vocab_size", type=int, default=512, help="Vocabulary size for discrete tokens"
    )

    parser.add_argument("--output", type=str, default=None, help="Output JSON file for metrics")

    return parser.parse_args()


def compute_vocabulary_usage(tokens: np.ndarray, vocab_size: int) -> dict:
    """Codebook usage and unigram entropy (nats) of discrete tokens."""
    counts = np.bincount(tokens.ravel(), minlength=vocab_size)
    probs = counts[counts > 0] / tokens.size
    return {
        "unique_tokens": int((counts > 0).sum()),
        "vocab_size": vocab_size,
        "usage_fraction": float((counts > 0).sum() / vocab_size),
        "entropy": float(-(probs * np.log(probs)).sum()),
    }


def compute_latent_statistics(latents: np.ndarray) -> dict:
    """Summary statistics of continuous latents."""
    return {
        "mean": float(np.mean(latents)),
        "std": float(np.std(latents)),
        "min": float(np.min(latents)),
        "max": float(np.max(latents)),
        "shape": list(latents.shape),
    }


def evaluate_discrete(
    generated_tokens: np.ndarray,
    reference: np.ndarray | None,
    vocab_size: int,
) -> dict:
    metrics = {"vocabulary_usage": compute_vocabulary_usage(generated_tokens, vocab_size)}
    if reference is not None:
        gen_p = np.bincount(generated_tokens.ravel(), minlength=vocab_size) / generated_tokens.size
        ref_p = np.bincount(reference.ravel(), minlength=vocab_size) / reference.size
        metrics["reference_comparison"] = {
            "reference_usage": compute_vocabulary_usage(reference, vocab_size),
            "token_frequency_tv_distance": float(0.5 * np.abs(gen_p - ref_p).sum()),
        }
    return metrics


def evaluate_continuous(generated_latents: np.ndarray, reference: np.ndarray | None) -> dict:
    from scipy.stats import wasserstein_distance

    metrics = {"latent_statistics": compute_latent_statistics(generated_latents)}
    if reference is not None:
        ref_stats = compute_latent_statistics(reference)
        gen_stats = metrics["latent_statistics"]
        metrics["reference_comparison"] = {
            "mean_diff": abs(gen_stats["mean"] - ref_stats["mean"]),
            "std_diff": abs(gen_stats["std"] - ref_stats["std"]),
            "value_wasserstein_1d": float(
                wasserstein_distance(generated_latents.ravel(), reference.ravel())
            ),
        }
    return metrics


def main():
    args = parse_args()

    generated_data = np.load(args.generated)
    ground_truth_data = None
    if args.ground_truth and os.path.exists(args.ground_truth):
        ground_truth_data = np.load(args.ground_truth)

    if args.token_type == "discrete":
        if "generated_tokens" in generated_data:
            generated = generated_data["generated_tokens"]
        else:
            generated = generated_data["latents"]

        ground_truth = None
        if ground_truth_data is not None:
            if "test_tokens" in ground_truth_data:
                ground_truth = ground_truth_data["test_tokens"]
            elif "val_tokens" in ground_truth_data:
                ground_truth = ground_truth_data["val_tokens"]
            elif "train_tokens" in ground_truth_data:
                ground_truth = ground_truth_data["train_tokens"]
            elif "latents" in ground_truth_data:
                ground_truth = ground_truth_data["latents"]

        metrics = evaluate_discrete(generated, ground_truth, args.vocab_size)

    else:
        if "generated_latents" in generated_data:
            generated = generated_data["generated_latents"]
        else:
            generated = generated_data["latents"]

        ground_truth = None
        if ground_truth_data is not None:
            if "test_latents" in ground_truth_data:
                ground_truth = ground_truth_data["test_latents"]
            elif "val_latents" in ground_truth_data:
                ground_truth = ground_truth_data["val_latents"]
            elif "train_latents" in ground_truth_data:
                ground_truth = ground_truth_data["train_latents"]
            elif "latents" in ground_truth_data:
                ground_truth = ground_truth_data["latents"]

        metrics = evaluate_continuous(generated, ground_truth)

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)

    for category, category_metrics in metrics.items():
        print(f"\n{category}:")
        for key, value in category_metrics.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.6f}")
            else:
                print(f"  {key}: {value}")

    if args.output:
        import json

        with open(args.output, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"\nMetrics saved to {args.output}")

    return metrics


if __name__ == "__main__":
    main()
