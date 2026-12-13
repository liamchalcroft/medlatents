"""Shared utilities for managing BOS/EOS/PAD/MASK token ids."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SpecialTokenIds:
    """Container for special token identifiers."""

    bos: int
    eos: int
    pad: int
    mask: int

    def as_dict(self) -> dict:
        return {"bos": self.bos, "eos": self.eos, "pad": self.pad, "mask": self.mask}


def derive_special_tokens(
    base_vocab_size: int,
    bos_token_id: int | None = None,
    eos_token_id: int | None = None,
    pad_token_id: int | None = None,
    mask_token_id: int | None = None,
) -> tuple[int, SpecialTokenIds]:
    """Allocate BOS/EOS/PAD/MASK ids, by default as ``base_vocab_size + 0..3``.

    Explicit ids are kept as given; the remaining ones are assigned sequentially
    from ``base_vocab_size``, skipping ids already taken.

    Returns:
        ``(extended_vocab_size, special_tokens)``, where the extended size covers
        both the base vocabulary and every special id.
    """

    requested = [bos_token_id, eos_token_id, pad_token_id, mask_token_id]
    explicit = [r for r in requested if r is not None]
    if len(set(explicit)) != len(explicit):
        raise ValueError(f"Special token ids must be distinct, got {explicit}")
    taken = set(explicit)
    next_id = base_vocab_size

    def _assign(requested_id: int | None) -> int:
        nonlocal next_id
        if requested_id is not None:
            return requested_id
        while next_id in taken:
            next_id += 1
        taken.add(next_id)
        return next_id

    bos, eos, pad, mask = (_assign(r) for r in requested)

    special = SpecialTokenIds(bos=bos, eos=eos, pad=pad, mask=mask)
    extended_vocab = max(base_vocab_size, max(special.as_dict().values()) + 1)
    return extended_vocab, special


def resolve_special_tokens(
    base_vocab_size: int,
    special_tokens: SpecialTokenIds | None = None,
    add_special_tokens: bool = True,
) -> tuple[int, SpecialTokenIds]:
    """Resolve the model vocab size and special-token ids.

    With ``add_special_tokens=True`` the specials are appended after the base
    vocabulary (see :func:`derive_special_tokens`). With ``False`` they reuse ids
    inside it (by default the last four).
    """

    if not add_special_tokens:
        if special_tokens is None:
            if base_vocab_size < 4:
                raise ValueError(
                    "base_vocab_size must be >= 4 when reusing in-vocab special token ids"
                )
            special_tokens = SpecialTokenIds(
                bos=base_vocab_size - 4,
                eos=base_vocab_size - 3,
                pad=base_vocab_size - 2,
                mask=base_vocab_size - 1,
            )
        extended_vocab = max(base_vocab_size, max(special_tokens.as_dict().values()) + 1)
        return extended_vocab, special_tokens

    return derive_special_tokens(
        base_vocab_size,
        bos_token_id=getattr(special_tokens, "bos", None) if special_tokens else None,
        eos_token_id=getattr(special_tokens, "eos", None) if special_tokens else None,
        pad_token_id=getattr(special_tokens, "pad", None) if special_tokens else None,
        mask_token_id=getattr(special_tokens, "mask", None) if special_tokens else None,
    )


__all__ = ["SpecialTokenIds", "derive_special_tokens", "resolve_special_tokens"]
