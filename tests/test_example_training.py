"""Smoke tests for examples/train_medmnist2d_tokens.py, the paper's training entry point."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

SCRIPT = Path(__file__).parent.parent / "examples" / "train_medmnist2d_tokens.py"


@pytest.fixture(scope="module")
def train_module():
    spec = importlib.util.spec_from_file_location("train_medmnist2d_tokens", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_split_dir(root: Path, continuous: bool) -> Path:
    rng = np.random.default_rng(0)
    root.mkdir()
    for split, n in (("train", 8), ("val", 4)):
        if continuous:
            np.savez(root / f"{split}.npz", latents=rng.normal(size=(n, 2, 4, 4)).astype("f4"))
        else:
            np.savez(root / f"{split}.npz", codes=rng.integers(0, 16, size=(n, 4, 4)))
    if not continuous:
        (root / "metadata.json").write_text(json.dumps({"vocab_size": 16}))
    return root


def _argv(data, logdir, model, epochs=2):
    return [
        "train",
        f"--tokens_path={data}",
        f"--model={model}",
        f"--epochs={epochs}",
        "--batch_size=4",
        "--hidden_size=16",
        "--depth=1",
        "--num_heads=2",
        "--mixed_precision=no",
        "--no-use_wandb",
        "--no-pin_memory",
        f"--logdir={logdir}",
        "--name=run",
        "--val_interval=1",
        "--generate_samples_every=2",
        "--diffusion_steps=4",
        "--bfn_num_steps=4",
        "--flow_num_steps=4",
    ]


@pytest.mark.parametrize(
    "model",
    [
        "transformer",
        "maskgit",
        "flow",
        "d3pm",
        "sedd",
        "bayesian_flow",
        "diffusion",
        "continuous_flow",
    ],
)
def test_train_two_epochs_and_checkpoint(train_module, tmp_path, monkeypatch, model):
    continuous = model in train_module.CONTINUOUS_MODELS
    data = _write_split_dir(tmp_path / "data", continuous)
    argv = _argv(data, tmp_path / "ckpt", model)
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    train_module.main()

    last = torch.load(tmp_path / "ckpt" / "run" / "checkpoint.pt", weights_only=False)
    best = torch.load(tmp_path / "ckpt" / "run" / "checkpoint_best.pt", weights_only=False)
    assert last["epoch"] == 1
    # checkpoint.pt must carry the best metric so that resuming does not forget it.
    assert last["metric"] == best["metric"]
    assert "ema" in last


def test_last_checkpoint_keeps_best_metric(train_module, tmp_path, monkeypatch):
    """A worse final epoch must not overwrite the best metric stored for resume."""
    data = _write_split_dir(tmp_path / "data", continuous=False)
    losses = iter([1.0, 2.0])
    monkeypatch.setattr(train_module.TransformerTrainer, "validate", lambda self: next(losses))
    monkeypatch.setattr(sys, "argv", _argv(data, tmp_path / "ckpt", "transformer"))
    train_module.main()

    last = torch.load(tmp_path / "ckpt" / "run" / "checkpoint.pt", weights_only=False)
    assert last["epoch"] == 1
    assert last["metric"] == 1.0


@pytest.mark.parametrize(
    "model", ["transformer", "maskgit", "flow", "d3pm", "bayesian_flow", "diffusion"]
)
def test_train_3d_script(tmp_path, monkeypatch, model):
    spec = importlib.util.spec_from_file_location(
        "train_medmnist3d_tokens", SCRIPT.with_name("train_medmnist3d_tokens.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    rng = np.random.default_rng(0)
    data = tmp_path / "data.npz"
    if model == "diffusion":
        np.savez(
            data,
            train_latents=rng.normal(size=(4, 2, 2, 2, 2)).astype("f4"),
            val_latents=rng.normal(size=(2, 2, 2, 2, 2)).astype("f4"),
        )
    else:
        np.savez(
            data,
            train_tokens=rng.integers(0, 16, size=(4, 2, 2, 2)),
            val_tokens=rng.integers(0, 16, size=(2, 2, 2, 2)),
        )
    argv = [a for a in _argv(data, tmp_path / "ckpt", model) if not a.startswith("--flow_num")]
    monkeypatch.setattr(sys, "argv", [*argv, "--vocab_size=16", "--bfn_beta=1.0"])
    module.main()
    assert (tmp_path / "ckpt" / "run" / "checkpoint_best.pt").exists()


def test_scripts_train_flow_model_accepts_mask_source():
    """scripts/train.py must build a masked DiT when the flow source is the mask token."""
    from types import SimpleNamespace

    path = SCRIPT.parent.parent / "scripts" / "train.py"
    spec = importlib.util.spec_from_file_location("scripts_train", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    args = SimpleNamespace(
        model_type="flow",
        model_size="nano",
        seq_length=8,
        vocab_size=16,
        chunk_size=None,
        source_dist="mask",
    )
    model = module.create_model(args)
    x = torch.full((1, 8), 16)  # mask token id == vocab_size
    assert model(x=x, t=torch.zeros(1)).shape[:2] == (1, 8)
