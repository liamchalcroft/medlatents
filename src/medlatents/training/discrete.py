"""Trainer for discrete latent generative models, plus the token-level objectives it uses."""

import logging
import os
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb
from accelerate import Accelerator
from accelerate.utils import set_seed
from torch.utils.data import DataLoader
from torch_ema import ExponentialMovingAverage
from tqdm import tqdm

from ..common.schedules import get_cosine_schedule_with_warmup
from ..data.tokenized_datasets import validate_discrete_tokens
from ..diffusion import D3PM
from ..flow_matching.discrete import (
    get_loss_function,
    get_path,
    get_source_distribution,
)
from .checkpointing import load_checkpoint, resume_from_checkpoint
from .profiling import TrainingProfiler
from .schedulers import get_mask_ratio

logger = logging.getLogger(__name__)


def autoregressive_loss(
    model: nn.Module, tokens: torch.Tensor, bos_token: int | None
) -> torch.Tensor:
    """Next-token cross-entropy over a whole sequence.

    The input is ``[BOS, x_0, ..., x_{L-2}]`` and the target is ``[x_0, ..., x_{L-1}]``,
    so the model learns ``p(x_0 | BOS)`` and sampling from a one-token BOS prompt
    (``generate(bos, max_length=L + 1)[:, 1:]``) matches training. With
    ``bos_token=None`` the classic shift is used and ``x_0`` is never modelled.
    """
    if bos_token is None:
        inputs, targets = tokens[:, :-1], tokens[:, 1:]
    else:
        bos = tokens.new_full((tokens.shape[0], 1), bos_token)
        inputs, targets = torch.cat([bos, tokens[:, :-1]], dim=1), tokens
    logits = model(inputs)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))


def sample_mask_ratio(
    batch_size: int,
    schedule: Literal["cosine", "linear", "square"] = "cosine",
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Per-sample MaskGIT training mask ratios ``gamma(u)`` with ``u ~ U(0, 1)``."""
    return get_mask_ratio(torch.rand(batch_size, device=device), schedule)


def masked_token_loss(
    model: nn.Module, tokens: torch.Tensor, mask_ratio: float | torch.Tensor
) -> torch.Tensor:
    """MaskGIT objective: cross-entropy on the masked positions only.

    ``mask_ratio`` is a scalar or a per-sample ``[B]`` tensor. At least one position per
    sample is masked. The mask is passed to ``model(tokens, mask=mask)`` explicitly, so
    the objective is the same in train and eval mode.
    """
    B, L = tokens.shape
    ratio = torch.as_tensor(mask_ratio, device=tokens.device, dtype=torch.float32)
    mask = torch.rand(B, L, device=tokens.device) < ratio.reshape(-1, 1)
    forced = F.one_hot(torch.randint(0, L, (B,), device=tokens.device), L).bool()
    mask = mask | (forced & ~mask.any(dim=1, keepdim=True))

    logits = model(tokens, mask=mask)
    ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tokens.reshape(-1), reduction="none")
    weights = mask.reshape(-1).to(ce.dtype)
    return (ce * weights).sum() / weights.sum()


class NaNLossError(RuntimeError):
    """Raised when training produces NaN or Inf loss."""

    pass


def _check_loss_finite(loss: torch.Tensor, step: int, context: str = "training") -> None:
    """Check that loss is finite. Raises NaNLossError if not.

    Args:
        loss: Loss tensor
        step: Current training step
        context: Context string for error message

    Raises:
        NaNLossError: If loss is NaN or Inf
    """
    if not torch.isfinite(loss).all():
        loss_val = loss.item() if loss.numel() == 1 else loss.detach().cpu().numpy()
        raise NaNLossError(
            f"Non-finite loss detected during {context} at step {step}: {loss_val}. "
            "This typically indicates numerical instability. Check:\n"
            "  1. Learning rate may be too high\n"
            "  2. Gradient clipping value may be too high\n"
            "  3. Input data may contain NaN/Inf values\n"
            "  4. Model weights may have exploded"
        )


def _check_gradients_finite(model: nn.Module, step: int) -> dict:
    """Check gradients for NaN/Inf and return statistics.

    Args:
        model: Model to check
        step: Current training step

    Returns:
        dict with gradient statistics

    Raises:
        NaNLossError: If any gradients are NaN or Inf
    """
    grads = [p.grad.detach() for p in model.parameters() if p.grad is not None]
    grad_count = len(grads)

    if grad_count == 0:
        return {"grad_norm/total": 0.0, "grad_count": 0}

    stacked_norms = torch.stack([g.norm(2) for g in grads])
    has_nan = torch.stack([torch.isnan(g).any() for g in grads]).any()
    has_inf = torch.stack([torch.isinf(g).any() for g in grads]).any()

    if has_nan or has_inf:
        nan_count = sum(torch.isnan(g).sum().item() for g in grads)
        inf_count = sum(torch.isinf(g).sum().item() for g in grads)
        raise NaNLossError(
            f"Non-finite gradients at step {step}: {nan_count} NaN, {inf_count} Inf. "
            "This indicates numerical instability in the backward pass."
        )

    total_norm = stacked_norms.norm(2).item()

    return {
        "grad_norm/total": total_norm,
        "grad_count": grad_count,
    }


class DiscreteLatentTrainer:
    """Trainer for discrete latent generators.

    Supported ``model_type`` values: ``autoreg`` (causal transformer), ``maskgit``
    (bidirectional masked-token model), ``flow`` (discrete flow matching on a
    DiscreteDiT), ``d3pm`` (D3PM on a DiscreteDiT) and ``bayesian_flow`` (a model
    exposing ``compute_loss(tokens)``). Handles EMA, gradient accumulation, AMP and
    multi-GPU via Accelerate, cosine LR with warmup, and checkpoint/resume.
    """

    def __init__(
        self,
        model_type: Literal["autoreg", "maskgit", "flow", "d3pm", "bayesian_flow"],
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        args,
        accelerator: Accelerator | None = None,
        use_ema: bool = True,
        ema_decay: float = 0.9999,
        log_gradients: bool = True,
        generate_samples_every: int | None = None,
        enable_profiling: bool = False,
        profile_log_interval: int = 100,
        check_gradients_finite: bool = False,
        use_compile: bool = False,
        compile_mode: str = "reduce-overhead",
    ):
        self.model_type = model_type
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.args = args
        self.log_gradients = log_gradients
        self.generate_samples_every = generate_samples_every
        self.profiler = TrainingProfiler(enabled=enable_profiling)
        self.profile_log_interval = profile_log_interval
        self.check_gradients_finite = check_gradients_finite

        special_tokens = getattr(model, "special_tokens", None)
        self.bos_token = special_tokens.bos if special_tokens is not None else None
        self._mask_token = special_tokens.mask if special_tokens is not None else None

        self.model = torch.compile(model, mode=compile_mode) if use_compile else model

        if accelerator is None:
            fsdp_plugin = None
            if getattr(args, "use_fsdp", False):
                from accelerate import FullyShardedDataParallelPlugin
                from torch.distributed.fsdp.fully_sharded_data_parallel import (
                    FullOptimStateDictConfig,
                    FullStateDictConfig,
                )

                fsdp_plugin = FullyShardedDataParallelPlugin(
                    state_dict_config=FullStateDictConfig(offload_to_cpu=True, rank0_only=False),
                    optim_state_dict_config=FullOptimStateDictConfig(
                        offload_to_cpu=True, rank0_only=False
                    ),
                )

            self.accelerator = Accelerator(
                gradient_accumulation_steps=args.gradient_accumulation_steps,
                log_with="wandb",
                mixed_precision=getattr(args, "mixed_precision", "fp16"),
                fsdp_plugin=fsdp_plugin,
            )
        else:
            self.accelerator = accelerator
        self.grad_accum = self.accelerator.gradient_accumulation_steps

        if getattr(args, "seed", None) is not None:
            set_seed(args.seed)

        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=getattr(args, "weight_decay", 0.01),
            fused=torch.cuda.is_available() and getattr(args, "fused_optimizer", True),
        )

        self.use_ema = use_ema
        if self.use_ema:
            self.ema = ExponentialMovingAverage(model.parameters(), decay=ema_decay)
            self.ema.to(self.accelerator.device)

        self._setup_model_specifics()

        self.model, self.optimizer, self.train_loader, self.val_loader = self.accelerator.prepare(
            self.model, self.optimizer, self.train_loader, self.val_loader
        )

        self.global_step = 0

    def _setup_model_specifics(self):
        if self.model_type == "flow":
            self.path = get_path(self.args.scheduler_type, self.args.scheduler_power)
            self.loss_fn = get_loss_function(self.args.loss_type, self.path)
            self.source_dist = get_source_distribution(
                self.args.source_dist, self.args.vocab_size, mask_token=self._mask_token
            )
        elif self.model_type == "d3pm":
            self.diffusion = D3PM(
                num_classes=self.args.vocab_size,
                num_timesteps=getattr(self.args, "diffusion_steps", 1000),
                schedule_type=getattr(self.args, "diffusion_schedule", "cosine"),
                transition_type=getattr(self.args, "diffusion_transition", "absorbing"),
                hybrid_loss_coeff=getattr(self.args, "diffusion_hybrid_coeff", 0.001),
                device=self.accelerator.device,
            )
        elif self.model_type == "bayesian_flow" and not hasattr(self.model, "compute_loss"):
            raise ValueError("Bayesian flow models must implement compute_loss(tokens) -> Tensor.")

    def _optimizer_steps(self, micro_steps: int) -> int:
        return micro_steps // self.grad_accum

    def _mask_ratio(self, batch_size: int, step: int | None) -> float | torch.Tensor:
        """Training mask ratio: linear 0.15 -> 0.6 curriculum, or per-sample ``gamma(u)``."""
        if getattr(self.args, "use_curriculum", False) and step is not None:
            progress = step / (self.args.epochs * len(self.train_loader))
            return 0.15 + 0.45 * min(progress, 1.0)
        return sample_mask_ratio(
            batch_size, getattr(self.args, "mask_schedule", "cosine"), self.accelerator.device
        )

    def compute_loss(self, batch, step=None):
        """Compute the training loss for one batch of tokens ``[B, L]`` (dtype long).

        Returns a scalar loss, or ``(loss, extra_metrics)`` for MaskGIT.
        """
        if self.model_type == "bayesian_flow" and isinstance(batch, dict):
            if "input_ids" not in batch:
                raise ValueError(
                    f"Batch dict must contain 'input_ids' for bayesian_flow; got {list(batch)}"
                )
            batch = batch["input_ids"]

        # D3PM/flow with an absorbing source may see the mask id at vocab_size.
        validate_discrete_tokens(
            batch,
            vocab_size=self.args.vocab_size,
            allow_special=self.model_type in ("autoreg", "maskgit", "bayesian_flow"),
            context=f"DiscreteLatentTrainer.compute_loss ({self.model_type})",
        )

        if self.model_type == "autoreg":
            return autoregressive_loss(self.model, batch, self.bos_token)
        if self.model_type == "maskgit":
            ratio = self._mask_ratio(batch.shape[0], step)
            loss = masked_token_loss(self.model, batch, ratio)
            return loss, {"mask_ratio": float(torch.as_tensor(ratio).float().mean())}
        if self.model_type == "flow":
            return self._compute_flow_loss(batch)
        if self.model_type == "d3pm":
            return self.diffusion.compute_loss(
                self.model, batch, loss_type=getattr(self.args, "diffusion_loss_type", "hybrid")
            )
        if self.model_type == "bayesian_flow":
            return self.model.compute_loss(batch)
        raise ValueError(f"Unknown model_type: {self.model_type}")

    def _compute_flow_loss(self, batch):
        with torch.no_grad():
            x_0 = self.source_dist.sample_like(batch)
            t = torch.rand(batch.shape[0], device=batch.device) * (1.0 - self.args.time_eps)
            path_sample = self.path.sample(t=t, x_0=x_0, x_1=batch)

        logits = self.model(x=path_sample.x_t, t=t)
        if isinstance(self.loss_fn, nn.CrossEntropyLoss):
            loss = self.loss_fn(logits.flatten(0, 1), batch.flatten(0, 1))
        else:  # MixturePathGeneralizedKL
            loss = self.loss_fn(logits=logits, x_1=batch, x_t=path_sample.x_t, t=t)
        return loss.mean()

    def _lr(self) -> float:
        steps_per_epoch = len(self.train_loader) // self.grad_accum
        return get_cosine_schedule_with_warmup(
            step=self._optimizer_steps(self.global_step),
            warmup_steps=self.args.lr_warmup_epochs * steps_per_epoch,
            total_steps=self.args.epochs * steps_per_epoch,
            max_lr=self.args.lr,
            min_lr=self.args.min_lr,
        )

    def train_epoch(self, epoch):
        self.model.train()
        progress_bar = tqdm(
            enumerate(self.train_loader),
            total=len(self.train_loader),
            disable=not self.accelerator.is_local_main_process,
        )
        progress_bar.set_description(f"Epoch {epoch}")

        for step, batch in progress_bar:
            self.global_step = epoch * len(self.train_loader) + step
            grad_metrics = {}

            with self.accelerator.accumulate(self.model):
                with self.profiler.section("forward"):
                    loss_output = self.compute_loss(batch, step=self.global_step)
                if isinstance(loss_output, tuple):
                    loss, extra_metrics = loss_output
                else:
                    loss, extra_metrics = loss_output, {}

                _check_loss_finite(loss, self.global_step, context="forward pass")

                with self.profiler.section("backward"):
                    self.accelerator.backward(loss)

                lr = self._lr()
                if self.accelerator.sync_gradients:
                    if self.check_gradients_finite:
                        grad_metrics = _check_gradients_finite(self.model, self.global_step)
                    grad_norm = self.accelerator.clip_grad_norm_(
                        self.model.parameters(), self.args.grad_clip
                    )
                    if self.log_gradients:
                        grad_metrics["grad_norm/total"] = float(grad_norm)
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = lr

                with self.profiler.section("optimizer"):
                    self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)

                if self.use_ema and self.accelerator.sync_gradients:
                    self.ema.update()

            loss_value = loss.item()
            log_dict = {"train/loss": loss_value, "train/lr": lr}
            log_dict.update({f"train/{k}": v for k, v in extra_metrics.items()})
            log_dict.update(grad_metrics)
            if self.profiler.enabled and (step + 1) % self.profile_log_interval == 0:
                log_dict.update(self.profiler.get_wandb_metrics())
            self.accelerator.log(log_dict, step=self.global_step)
            progress_bar.set_postfix({"loss": f"{loss_value:.4f}", "lr": f"{lr:.6f}"})

        if (
            self.generate_samples_every is not None
            and (epoch + 1) % self.generate_samples_every == 0
        ):
            self._generate_and_log_samples(epoch)

    @torch.no_grad()
    def _generate_and_log_samples(self, epoch, num_samples: int = 4):
        """Log a histogram of tokens sampled with the EMA weights."""
        model = self.accelerator.unwrap_model(self.model)
        seq_len = self.args.seq_length
        device = self.accelerator.device

        if self.use_ema:
            self.ema.store()
            self.ema.copy_to()
        model.eval()
        try:
            if self.model_type == "autoreg":
                if self.bos_token is None:
                    raise ValueError("Autoregressive sampling needs a model with a BOS token")
                prompt = torch.full((num_samples, 1), self.bos_token, device=device)
                samples = model.generate(prompt, max_length=seq_len + 1, temperature=0.9)[:, 1:]
            elif self.model_type == "maskgit":
                x = torch.full((num_samples, seq_len), model.mask_token, device=device)
                samples = model.generate(x, num_steps=12, temperature=0.9)
            elif self.model_type == "d3pm":
                samples = self.diffusion.sample(model, (num_samples, seq_len), temperature=0.9)
            elif self.model_type == "bayesian_flow":
                samples = model.sample((num_samples, seq_len), temperature=0.9)
            else:
                samples = None
        finally:
            if self.use_ema:
                self.ema.restore()
            model.train()

        if samples is not None:
            self.accelerator.log(
                {f"samples/epoch_{epoch}_tokens": wandb.Histogram(samples.cpu().numpy().ravel())},
                step=self.global_step,
            )

    @torch.no_grad()
    def validate(self):
        """Mean training-objective loss on the validation set (EMA weights if enabled)."""
        if self.use_ema:
            self.ema.store()
            self.ema.copy_to()
        self.model.eval()

        total = torch.zeros(2, device=self.accelerator.device)
        for batch in self.val_loader:
            loss = self.compute_loss(batch)
            if isinstance(loss, tuple):
                loss = loss[0]
            n = len(batch["input_ids"] if isinstance(batch, dict) else batch)
            total += torch.stack([loss.detach().float() * n, total.new_tensor(n)])
        total = self.accelerator.reduce(total, reduction="sum")

        if self.use_ema:
            self.ema.restore()
        self.model.train()

        val_loss = (total[0] / total[1]).item() if total[1] > 0 else float("nan")
        self.accelerator.log({"val/loss": val_loss}, step=self.global_step)
        return val_loss

    def _save_checkpoints(self, epoch: int, val_loss: float, metric_best: float) -> float:
        """Write ``checkpoint.pt`` (and ``checkpoint_best.pt`` on improvement); return best."""
        is_best = val_loss < metric_best
        metric_best = min(val_loss, metric_best)
        state = {
            "net": self.accelerator.get_state_dict(self.model),
            "opt": self.optimizer.state_dict(),
            "epoch": epoch,
            "metric": metric_best,
            "wandb": wandb.run.id if wandb.run is not None else None,
            "hparams": getattr(self.args, "hparams", None),
        }
        if self.use_ema:
            state["ema"] = self.ema.state_dict()

        if self.accelerator.is_main_process:
            out_dir = os.path.join(self.args.logdir, self.args.name)
            os.makedirs(out_dir, exist_ok=True)
            torch.save(state, os.path.join(out_dir, "checkpoint.pt"))
            if is_best:
                torch.save(state, os.path.join(out_dir, "checkpoint_best.pt"))
        self.accelerator.wait_for_everyone()
        return metric_best

    def train(self, resume=False, resume_best=False, reset_wandb=False):
        """Train for ``args.epochs`` epochs, validating every ``args.val_interval``."""
        start_epoch = 0
        metric_best = float("inf")
        wandb_id = None

        if resume or resume_best:
            checkpoint = load_checkpoint(
                self.args.logdir, self.args.name, best=resume_best, weights_only=False
            )
            if checkpoint is not None:
                start_epoch, metric_best, wandb_id = resume_from_checkpoint(
                    checkpoint, self.accelerator.unwrap_model(self.model), self.optimizer
                )
                if self.use_ema and "ema" in checkpoint:
                    self.ema.load_state_dict(checkpoint["ema"])
                logger.info(f"Resuming from epoch {start_epoch} with W&B id {wandb_id}")
            else:
                logger.info("No checkpoint found; starting from epoch 0")

        resume_run = (resume or resume_best) and not reset_wandb and wandb_id is not None
        self.accelerator.init_trackers(
            f"{self.model_type}-discrete-latents",
            config=vars(self.args),
            init_kwargs={
                "wandb": {
                    "entity": getattr(self.args, "wandb_entity", None),
                    "name": self.args.name,
                    "settings": wandb.Settings(start_method="fork"),
                    "resume": "must" if resume_run else None,
                    "id": wandb_id if resume_run else None,
                }
            },
        )

        for epoch in range(start_epoch, self.args.epochs):
            self.train_epoch(epoch)
            if (epoch + 1) % self.args.val_interval == 0:
                metric_best = self._save_checkpoints(epoch, self.validate(), metric_best)

        self.accelerator.end_training()
