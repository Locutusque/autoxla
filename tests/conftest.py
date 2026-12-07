"""Shared test setup.

The suite runs entirely on CPU: PyTorch/XLA is pointed at its CPU PJRT client
with 8 virtual devices (so every sharding strategy, including 3D, can build a
mesh), and JAX/Pallas kernels run in interpret mode on the JAX CPU backend,
also with 8 devices.
The environment must be configured before torch_xla or jax is imported.

SPMD mode is enabled once, up front: torch_xla requires it before the first
XLA device is used (otherwise it segfaults), and the fixtures below hand out
devices before ``from_pretrained`` (which also calls ``use_spmd()``) runs.
"""

import os

os.environ.setdefault("PJRT_DEVICE", "CPU")
os.environ.setdefault("CPU_NUM_DEVICES", "8")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
# Give JAX the same 8 CPU devices, so torch_xla meshes map onto JAX meshes
# (splash attention converts one into the other).
os.environ["XLA_FLAGS"] = (
    os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=8"
).strip()
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import pytest  # noqa: E402
import torch  # noqa: E402
import torch_xla.runtime as xr  # noqa: E402
from transformers import (  # noqa: E402
    LlamaConfig,
    LlamaForCausalLM,
    SegformerConfig,
    SegformerForSemanticSegmentation,
)

xr.use_spmd()

VOCAB_SIZE = 256


@pytest.fixture(scope="session")
def tiny_llama_dir(tmp_path_factory):
    """A tiny randomly initialised Llama checkpoint saved to disk."""
    path = tmp_path_factory.mktemp("tiny_llama")
    config = LlamaConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    torch.manual_seed(0)
    LlamaForCausalLM(config).save_pretrained(path)
    return str(path)


@pytest.fixture(scope="session")
def tiny_segformer_dir(tmp_path_factory):
    """A tiny randomly initialised SegFormer checkpoint saved to disk."""
    path = tmp_path_factory.mktemp("tiny_segformer")
    config = SegformerConfig(
        num_channels=3,
        num_encoder_blocks=2,
        depths=[1, 1],
        sr_ratios=[2, 1],
        hidden_sizes=[16, 32],
        num_attention_heads=[1, 2],
        decoder_hidden_size=32,
        num_labels=3,
        patch_sizes=[7, 3],
        strides=[4, 2],
    )
    torch.manual_seed(0)
    SegformerForSemanticSegmentation(config).save_pretrained(path)
    return str(path)


@pytest.fixture
def xla_device():
    import torch_xla

    return torch_xla.device()
