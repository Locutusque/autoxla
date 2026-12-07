"""Flash/splash attention wrappers against Hugging Face eager attention.

The real kernels only run on TPU, so here they are replaced by a reference
causal attention in plain torch. This checks everything the wrappers do around
the kernel (projections, q/k norms, RoPE, KV cache updates, GQA, output
layout, scaling, soft-capping) for each supported architecture, and that it
tracks the current transformers attention-module interface.
"""

import importlib
import inspect

import pytest
import torch
import transformers
from transformers import AutoModelForCausalLM

from AutoXLA.kernels.attention.flash_attention.fa_xla import XLAFlashAttentionWrapper
from AutoXLA.kernels.attention.impl_utils import SplashAttentionPatcher, XLAFlashAttentionPatcher
from AutoXLA.kernels.attention.splash_attention import SplashAttentionConfig
from AutoXLA.kernels.attention.splash_attention.models import ATTN_CLASSES
from AutoXLA.utils import prepare_model_for_checkpoint

_COMMON = dict(
    vocab_size=128,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    max_position_embeddings=64,
)

CONFIGS = {
    "llama": lambda: transformers.LlamaConfig(**_COMMON),
    "mistral": lambda: transformers.MistralConfig(**_COMMON, sliding_window=None),
    "qwen3": lambda: transformers.Qwen3Config(**_COMMON, head_dim=16),
    "gemma2": lambda: transformers.Gemma2Config(
        **_COMMON,
        head_dim=16,
        attn_logit_softcapping=50.0,
        final_logit_softcapping=None,
        sliding_window=4096,
        query_pre_attn_scalar=16,
    ),
    "ministral3": lambda: transformers.Ministral3Config(**_COMMON, head_dim=16, sliding_window=None),
}

# The flash wrapper does not implement logit soft-capping.
FLASH_UNSUPPORTED = {"gemma2"}


def _reference_attention(q, k, v, scale=None, soft_cap=None):
    """Causal attention on [batch, heads, seq, dim]; supports GQA and a KV prefix."""
    if k.shape[1] != q.shape[1]:
        repeats = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(repeats, dim=1)
        v = v.repeat_interleave(repeats, dim=1)
    scores = (q @ k.transpose(-1, -2)) * (1.0 if scale is None else scale)
    if soft_cap is not None:
        scores = torch.tanh(scores / soft_cap) * soft_cap
    q_len, kv_len = q.shape[2], k.shape[2]
    mask = torch.ones(q_len, kv_len, dtype=torch.bool).tril(kv_len - q_len)
    scores = scores.masked_fill(~mask, float("-inf"))
    return torch.softmax(scores.float(), dim=-1).to(q.dtype) @ v


@pytest.fixture
def reference_kernels(monkeypatch):
    fa = importlib.import_module("AutoXLA.kernels.attention.flash_attention.fa_xla")
    monkeypatch.setattr(
        fa, "flash_attention", lambda q, k, v, causal, sm_scale, **kw: _reference_attention(q, k, v, sm_scale)
    )
    for model_type in ATTN_CLASSES:
        module = importlib.import_module(f"AutoXLA.kernels.attention.splash_attention.models.{model_type}")
        monkeypatch.setattr(
            module,
            "splash_attention",
            lambda q, k, v, config_json, decoder_segment_ids=None, attn_logits_soft_cap=None: _reference_attention(
                q, k, v, None, attn_logits_soft_cap
            ),
        )


def _input_ids():
    return torch.randint(0, _COMMON["vocab_size"], (2, 12), generator=torch.Generator().manual_seed(0))


def _cached_decode(model, input_ids, split=8):
    """Prefill input_ids[:, :split] then decode the rest against the KV cache."""
    new_api = "cache" in inspect.signature(model.forward).parameters
    with torch.no_grad():
        prefill = model(input_ids[:, :split], use_cache=True)
        cache = prefill.cache if new_api else prefill.past_key_values
        assert cache is not None and cache.get_seq_length() == split
        kwargs = {"cache": cache} if new_api else {"past_key_values": cache}
        return model(input_ids[:, split:], use_cache=True, **kwargs).logits


def _patch(model, kind, config):
    soft_cap = getattr(config, "attn_logit_softcapping", None)
    if kind == "flash":
        XLAFlashAttentionPatcher(mesh=None, partition_spec=None, logits_soft_cap=soft_cap).patch_model(model)
    else:
        SplashAttentionPatcher(splash_config=SplashAttentionConfig(), logits_soft_cap=soft_cap).patch_model(model)


CASES = [(name, kind) for name in CONFIGS for kind in ("flash", "splash")
         if not (kind == "flash" and name in FLASH_UNSUPPORTED)]


@pytest.mark.parametrize("model_type, kind", CASES)
def test_wrapper_matches_eager(reference_kernels, model_type, kind):
    config = CONFIGS[model_type]()
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(config, attn_implementation="eager").eval()
    input_ids = _input_ids()
    with torch.no_grad():
        reference = model(input_ids).logits

    _patch(model, kind, config)
    expected_cls = XLAFlashAttentionWrapper if kind == "flash" else ATTN_CLASSES[model_type]
    assert isinstance(model.model.layers[0].self_attn, expected_cls)

    with torch.no_grad():
        logits = model(input_ids).logits
    torch.testing.assert_close(logits, reference, rtol=1e-4, atol=1e-4)

    # Incremental decoding must reproduce the full forward pass, which only
    # holds if the wrapper reads and updates the KV cache.
    torch.testing.assert_close(_cached_decode(model, input_ids), reference[:, 8:], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("kind", ["flash", "splash"])
def test_prepare_model_for_checkpoint_restores_eager_attention(kind):
    config = CONFIGS["llama"]()
    model = AutoModelForCausalLM.from_config(config, attn_implementation="eager")
    original = model.model.layers[0].self_attn
    _patch(model, kind, config)
    assert model.model.layers[0].self_attn is not original

    prepare_model_for_checkpoint(model)
    assert model.model.layers[0].self_attn is original
