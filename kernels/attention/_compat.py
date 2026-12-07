"""Compatibility helpers for the attention wrappers across transformers versions."""

import torch


def resolve_cache(cache=None, past_key_values=None, past_key_value=None):
    """Return the KV cache passed to an attention module, whatever its kwarg name.

    transformers has renamed the attention-layer cache argument over time:
    ``past_key_value`` (<4.56), ``past_key_values`` (4.56 - 5.x) and ``cache``
    (5.2x+, with ``past_key_values`` kept as a deprecated alias).
    """
    for candidate in (cache, past_key_values, past_key_value):
        if candidate is not None:
            return candidate
    return None


def update_cache(cache, key_states, value_states, layer_idx, sin, cos, cache_position=None):
    """Update ``cache`` with the new key/value states, if a cache is in use."""
    if cache is None:
        return key_states, value_states
    # The cache kwargs dict is accepted positionally by every Cache.update
    # signature (older versions name it ``cache_kwargs``; newer ones take
    # ``*args, **kwargs``).
    cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
    return cache.update(key_states, value_states, layer_idx, cache_kwargs)


def apply_qk_norm(attention: torch.nn.Module, query_states, key_states):
    """Apply per-head q/k RMSNorm (Qwen3, Gemma3, OLMo2...) when the module has it.

    Expects states shaped ``[batch, seq, heads, head_dim]``.
    """
    q_norm = getattr(attention, "q_norm", None)
    k_norm = getattr(attention, "k_norm", None)
    if q_norm is not None:
        query_states = q_norm(query_states)
    if k_norm is not None:
        key_states = k_norm(key_states)
    return query_states, key_states
