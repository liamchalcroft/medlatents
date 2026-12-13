"""Core transformer infrastructure for discrete latent models."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from jaxtyping import Complex, Float

from ..utils import SpecialTokenIds

# ============================================================================
# Weight Initialization
# ============================================================================


def init_weights(module: nn.Module, std: float = 0.02) -> None:
    """Standard transformer weight initialization (GPT-2 style).

    Args:
        module: The module to initialize
        std: Standard deviation for normal initialization (default: 0.02)
    """
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, std=std)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, std=std)
    elif isinstance(module, nn.LayerNorm):
        if module.weight is not None:
            nn.init.ones_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


# ============================================================================
# RoPE (Rotary Position Embeddings) utilities
# ============================================================================


def precompute_freqs_cis(dim: int, length: int, theta: float = 10000.0) -> torch.Tensor:
    """RoPE rotations ``exp(i * pos * theta**(-2k/dim))`` as a complex ``[length, dim // 2]``.

    Reference: Su et al., "RoFormer" (arXiv:2104.09864).
    """
    if dim % 2 != 0:
        raise ValueError(f"Dimension {dim} must be even for RoPE (got {dim})")
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    freqs = torch.outer(torch.arange(length, dtype=torch.float32), inv_freq)
    return torch.polar(torch.ones_like(freqs), freqs)


def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    """Rotate adjacent channel pairs ``(x[2k], x[2k+1])`` of ``x`` by the RoPE angles.

    Uses real arithmetic so it works in bf16/fp16.

    Args:
        x: ``[batch, heads, seq_len, head_dim]``.
        freqs_cis: Complex ``[seq_len, head_dim // 2]`` shared by the batch, or
            ``[batch, seq_len, head_dim // 2]`` for per-sample positions.
    """
    B, H, L, D = x.shape
    if D % 2 != 0:
        raise ValueError(f"Head dimension must be even for RoPE (got {D})")

    cos = freqs_cis.real.to(dtype=x.dtype, device=x.device)
    sin = freqs_cis.imag.to(dtype=x.dtype, device=x.device)
    if cos.dim() == 2:  # [L, D/2] -> [1, 1, L, D/2]
        cos, sin = cos[None, None], sin[None, None]
    else:  # [B, L, D/2] -> [B, 1, L, D/2]
        cos, sin = cos[:, None], sin[:, None]

    pairs = x.view(B, H, L, D // 2, 2)
    x_even, x_odd = pairs[..., 0], pairs[..., 1]
    rotated = torch.stack([cos * x_even - sin * x_odd, sin * x_even + cos * x_odd], dim=-1)
    return rotated.view(B, H, L, D)


# ============================================================================
# Normalization Layers
# ============================================================================


class RMSNorm(nn.Module):
    """``x / sqrt(mean(x**2) + eps) * weight`` (Zhang & Sennrich, arXiv:1910.07467)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self._norm(x.float()).type_as(x)
        return output * self.weight


class RMSNormZero(nn.Module):
    """``x + gate(c) * RMSNorm(x) * (1 + scale(c))`` with zero-initialised ``gate``/``scale``.

    Starts as the identity, like adaLN-Zero.
    """

    def __init__(self, dim: int, condition_dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.dim = dim

        # Learnable scale (gamma)
        self.weight = nn.Parameter(torch.ones(dim))

        # Modulation: predict scale_mod and gate from condition
        self.modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(condition_dim, dim * 2),  # scale_mod, gate
        )

        # Zero-init for stable training start
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        x_norm = self._norm(x.float()).type_as(x)
        x_norm = x_norm * self.weight

        # Get modulation parameters
        mod = self.modulation(condition)
        while mod.ndim < x.ndim:
            mod = mod.unsqueeze(1)
        scale_mod, gate = mod.chunk(2, dim=-1)

        # Apply gated modulation
        return x + gate * (x_norm * (1 + scale_mod))


# ============================================================================
# Attention and Transformer Block
# ============================================================================


def _attend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attention_mask: torch.Tensor | None,
    causal: bool,
) -> torch.Tensor:
    """SDPA where ``causal`` is honoured together with ``attention_mask`` and a KV cache.

    The causal mask is aligned bottom-right, so ``Lq < Lk`` (new queries against cached
    keys) lets query ``i`` see keys ``<= Lk - Lq + i``. A boolean ``attention_mask`` uses
    SDPA semantics (True = may attend).
    """
    lq, lk = q.shape[-2], k.shape[-2]
    if causal and (attention_mask is not None or lq != lk):
        allowed = torch.ones(lq, lk, dtype=torch.bool, device=q.device).tril(diagonal=lk - lq)
        if attention_mask is None:
            attention_mask = allowed
        elif attention_mask.dtype == torch.bool:
            attention_mask = attention_mask & allowed
        else:
            attention_mask = attention_mask.masked_fill(~allowed, -float("inf"))
        causal = False
    return F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask, is_causal=causal)


class Attention(nn.Module):
    """Multi-head self-attention with RoPE, optional QK-LayerNorm and KV caching.

    QK-norm (arXiv:2312.16903) is applied per head before the rotary embedding.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        causal: bool = False,
        qkv_bias: bool = True,
        qk_norm: bool = False,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.hidden_size = hidden_size
        self.causal = causal

        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=qkv_bias)
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.q_norm = nn.LayerNorm(self.head_dim) if qk_norm else None
        self.k_norm = nn.LayerNorm(self.head_dim) if qk_norm else None

    def _qkv(
        self, x: torch.Tensor, freqs_cis: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L, _ = x.shape
        q, k, v = self.qkv(x).reshape(B, L, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        # QK-norm must precede RoPE; normalising rotated vectors breaks relative positions.
        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)
        return apply_rotary_emb(q, freqs_cis), apply_rotary_emb(k, freqs_cis), v

    def forward(
        self,
        x: Float[torch.Tensor, "batch seq_len hidden"],
        freqs_cis: Complex[torch.Tensor, "seq_len head_dim"],
        attention_mask: torch.Tensor | None = None,
    ) -> Float[torch.Tensor, "batch seq_len hidden"]:
        B, L, C = x.shape
        q, k, v = self._qkv(x, freqs_cis)
        out = _attend(q, k, v, attention_mask, self.causal)
        return self.proj(out.transpose(1, 2).reshape(B, L, C))

    def forward_with_cache(
        self,
        x: Float[torch.Tensor, "batch seq_len hidden"],
        freqs_cis: Complex[torch.Tensor, "seq_len head_dim"],
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[Float[torch.Tensor, "batch seq_len hidden"], tuple[torch.Tensor, torch.Tensor]]:
        """Attend the new tokens ``x`` to the cached keys/values plus their own.

        Args:
            x: New tokens ``[batch, new_len, hidden]``.
            freqs_cis: RoPE rotations for the new positions only, ``[new_len, head_dim // 2]``.
            past_kv: Cached ``(k, v)``, each ``[batch, heads, past_len, head_dim]``.
            attention_mask: Optional ``[.., new_len, past_len + new_len]`` mask.

        Returns:
            ``(output, (k, v))`` with the cache extended by the new tokens.
        """
        B, L, C = x.shape
        q, k, v = self._qkv(x, freqs_cis)
        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        out = _attend(q, k, v, attention_mask, self.causal)
        return self.proj(out.transpose(1, 2).reshape(B, L, C)), (k, v)


class AttentionWithValueResidual(Attention):
    """``Attention`` with ``v <- v + lambda_h * (W_r x)_h`` and per-head ``lambda_h``.

    ``lambda_h`` starts at ``value_residual_mix`` (0 gives plain attention). Note that this
    is a reparametrisation of the value projection within one layer, not the cross-layer
    value residual of ResFormer.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        causal: bool = False,
        qkv_bias: bool = True,
        qk_norm: bool = False,
        value_residual_mix: float = 0.0,
    ):
        super().__init__(hidden_size, num_heads, causal=causal, qkv_bias=qkv_bias, qk_norm=qk_norm)
        self.value_residual_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.value_residual_lambda = nn.Parameter(torch.full((num_heads, 1, 1), value_residual_mix))

    def forward(
        self,
        x: Float[torch.Tensor, "batch seq_len hidden"],
        freqs_cis: Complex[torch.Tensor, "seq_len head_dim"],
        attention_mask: torch.Tensor | None = None,
    ) -> Float[torch.Tensor, "batch seq_len hidden"]:
        B, L, C = x.shape
        q, k, v = self._qkv(x, freqs_cis)
        v_res = self.value_residual_proj(x).view(B, L, self.num_heads, self.head_dim)
        v = v + self.value_residual_lambda * v_res.transpose(1, 2)
        out = _attend(q, k, v, attention_mask, self.causal)
        return self.proj(out.transpose(1, 2).reshape(B, L, C))

    def forward_with_cache(self, *args, **kwargs):
        raise NotImplementedError("AttentionWithValueResidual does not support KV caching")


class TransformerBlock(nn.Module):
    """Pre-LN transformer block (causal or bidirectional).

    ``qk_norm`` enables QK-LayerNorm (arXiv:2312.16903); ``peri_ln`` adds output
    LayerNorms on both sublayers (Peri-LN, arXiv:2502.02732).
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        causal: bool = False,
        qk_norm: bool = False,
        peri_ln: bool = False,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.peri_ln = peri_ln
        self.norm1_out = nn.LayerNorm(hidden_size) if peri_ln else None
        self.norm2_out = nn.LayerNorm(hidden_size) if peri_ln else None

        self.attn = Attention(hidden_size, num_heads, causal=causal, qk_norm=qk_norm)

        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden_dim),
            nn.SiLU(),
            nn.Linear(mlp_hidden_dim, hidden_size),
        )

    def _finish(self, x: torch.Tensor, attn_out: torch.Tensor) -> torch.Tensor:
        if self.norm1_out is not None:
            attn_out = self.norm1_out(attn_out)
        x = x + attn_out
        mlp_out = self.mlp(self.norm2(x))
        if self.norm2_out is not None:
            mlp_out = self.norm2_out(mlp_out)
        return x + mlp_out

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self._finish(x, self.attn(self.norm1(x), freqs_cis, attention_mask))

    def forward_with_cache(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Like :meth:`forward` for new tokens only; see :meth:`Attention.forward_with_cache`."""
        attn_out, new_kv = self.attn.forward_with_cache(
            self.norm1(x), freqs_cis, past_kv, attention_mask
        )
        return self._finish(x, attn_out), new_kv


# ============================================================================
# Base Transformer
# ============================================================================


class _BaseTransformer(nn.Module):
    """Shared infrastructure for transformer backbones."""

    def __init__(
        self,
        seq_length: int,
        hidden_size: int,
        num_heads: int,
        rope_theta: float = 10000.0,
        allow_dynamic_seq_length: bool = True,
        chunk_size: int | None = None,
        gradient_checkpointing: bool = True,
    ) -> None:
        super().__init__()

        if hidden_size % num_heads != 0:
            raise ValueError(
                f"hidden_size {hidden_size} must be divisible by num_heads {num_heads}"
            )

        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        if self.head_dim % 2 != 0:
            raise ValueError(
                f"head dimension {self.head_dim} must be even (hidden_size={hidden_size}, num_heads={num_heads})"
            )
        self.rope_theta = rope_theta
        self.allow_dynamic_seq_length = allow_dynamic_seq_length
        self.chunk_size = chunk_size
        self.gradient_checkpointing = gradient_checkpointing

        self.register_buffer(
            "freqs_cis",
            precompute_freqs_cis(self.head_dim, seq_length, theta=rope_theta),
        )
        self.seq_len_cached = seq_length

    @property
    def device(self) -> torch.device:
        """Return the device of model parameters."""
        return next(self.parameters()).device

    def update_rotary_cache(self, seq_length: int) -> None:
        """Pre-compute and cache rotary embeddings for given sequence length."""
        if seq_length == self.seq_len_cached:
            return

        self.register_buffer(
            "freqs_cis",
            precompute_freqs_cis(self.head_dim, seq_length, theta=self.rope_theta).to(
                device=self.freqs_cis.device, dtype=self.freqs_cis.dtype
            ),
        )
        self.seq_len_cached = seq_length

    def set_chunk_size(self, chunk_size: int | None):
        """Store ``chunk_size``. No forward pass currently uses it."""
        if chunk_size is not None and chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        self.chunk_size = chunk_size

    def ckpt_wrapper(self, module):
        """Wrapper for gradient checkpointing."""

        def ckpt_forward(*inputs):
            return module(*inputs)

        return ckpt_forward


class DiscreteTransformer(_BaseTransformer):
    """Transformer backbone purpose-built for discrete token sequences."""

    def __init__(
        self,
        seq_length: int,
        vocab_size: int,
        hidden_size: int,
        num_heads: int,
        rope_theta: float = 10000.0,
        allow_dynamic_seq_length: bool = True,
        chunk_size: int | None = None,
        gradient_checkpointing: bool = True,
        special_tokens: SpecialTokenIds | None = None,
    ) -> None:
        super().__init__(
            seq_length=seq_length,
            hidden_size=hidden_size,
            num_heads=num_heads,
            rope_theta=rope_theta,
            allow_dynamic_seq_length=allow_dynamic_seq_length,
            chunk_size=chunk_size,
            gradient_checkpointing=gradient_checkpointing,
        )
        self.vocab_size = vocab_size
        self.special_tokens = special_tokens

    @torch.no_grad()
    def _logits_and_token_probs(
        self, x: torch.Tensor, **forward_kwargs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.eval()
        logits = self(x=x, **forward_kwargs) if forward_kwargs else self(x)
        probs = F.softmax(logits, dim=-1)
        return logits, torch.gather(probs, -1, x.unsqueeze(-1).long()).squeeze(-1)

    def detect_anomalies(
        self, x: torch.Tensor, likelihood_threshold: float = 0.005, **forward_kwargs
    ) -> torch.Tensor:
        """Boolean ``[batch, seq_len]`` mask of tokens with model probability below threshold.

        Puts the model in eval mode.
        """
        _, token_probs = self._logits_and_token_probs(x, **forward_kwargs)
        return token_probs < likelihood_threshold

    @torch.no_grad()
    def inpaint_anomalies(
        self,
        x: torch.Tensor,
        likelihood_threshold: float = 0.005,
        temperature: float = 1.0,
        top_k: int | None = None,
        **forward_kwargs,
    ) -> torch.Tensor:
        """Replace anomalous tokens (see :meth:`detect_anomalies`) with samples from the same
        forward pass's predictive distribution."""
        logits, token_probs = self._logits_and_token_probs(x, **forward_kwargs)
        anomaly_mask = token_probs < likelihood_threshold
        if not anomaly_mask.any():
            return x

        logits = logits / temperature
        if top_k is not None:
            kth = torch.topk(logits, top_k, dim=-1).values[..., -1:]
            logits = logits.masked_fill(logits < kth, -float("inf"))
        probs = F.softmax(logits, dim=-1)
        samples = torch.multinomial(probs.view(-1, self.vocab_size), num_samples=1).view(x.shape)
        return torch.where(anomaly_mask, samples, x)


class ContinuousTransformer(_BaseTransformer):
    """Transformer backbone for continuous latent vectors."""

    def __init__(
        self,
        seq_length: int,
        hidden_size: int,
        num_heads: int,
        rope_theta: float = 10000.0,
        allow_dynamic_seq_length: bool = True,
        chunk_size: int | None = None,
        gradient_checkpointing: bool = True,
    ) -> None:
        super().__init__(
            seq_length=seq_length,
            hidden_size=hidden_size,
            num_heads=num_heads,
            rope_theta=rope_theta,
            allow_dynamic_seq_length=allow_dynamic_seq_length,
            chunk_size=chunk_size,
            gradient_checkpointing=gradient_checkpointing,
        )
