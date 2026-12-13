"""State-dict compatibility helpers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch.nn as nn

# Prefixes added by torch.compile (``_orig_mod.``) and DDP/DataParallel (``module.``).
_WRAPPER_PREFIXES = ("_orig_mod.", "module.")


def _strip_wrapper_prefixes(
    state_dict: Mapping[str, Any], expected_keys: set[str]
) -> Mapping[str, Any]:
    """Remove wrapper prefixes that every key carries but the target module does not expect."""
    changed = True
    while changed and state_dict:
        changed = False
        for prefix in _WRAPPER_PREFIXES:
            if all(k.startswith(prefix) for k in state_dict) and not any(
                k.startswith(prefix) for k in expected_keys
            ):
                state_dict = {k[len(prefix) :]: v for k, v in state_dict.items()}
                changed = True
    return state_dict


def load_state_dict_compat(
    module: nn.Module,
    state_dict: Mapping[str, Any],
    *,
    ignored_suffixes: tuple[str, ...] = ("freqs_cis",),
) -> None:
    """Load a state dict strictly, tolerating wrapper prefixes and rotary caches.

    - Keys prefixed by ``torch.compile`` (``_orig_mod.``) or DDP (``module.``)
      are unwrapped when ``module`` itself is not wrapped.
    - Buffers ending in ``ignored_suffixes`` (rotary ``freqs_cis`` caches, whose
      length depends on the longest sequence seen) are skipped on both sides.

    Raises:
        RuntimeError: if any other key is missing or unexpected.
    """
    state_dict = _strip_wrapper_prefixes(state_dict, set(module.state_dict().keys()))
    filtered = {
        key: value for key, value in state_dict.items() if not key.endswith(ignored_suffixes)
    }
    incompat = module.load_state_dict(filtered, strict=False)
    missing = [key for key in incompat.missing_keys if not key.endswith(ignored_suffixes)]
    unexpected = [key for key in incompat.unexpected_keys if not key.endswith(ignored_suffixes)]
    if missing or unexpected:
        raise RuntimeError(
            f"Incompatible state_dict load. Missing keys: {missing}. Unexpected keys: {unexpected}."
        )
