"""Pallas TPU kernels, run in Pallas interpret mode on the JAX CPU backend.

Interpret mode executes the kernel body with the same block specs, grid and
scratch buffers as on TPU, so this catches JAX/Pallas API changes and
numerical regressions without TPU hardware.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel

import AutoXLA.kernels.quantization.quantized_matmul as qm
from AutoXLA.kernels.attention.splash_attention.sa_kernel import (
    SplashAttentionConfig,
    splash_attention_jax_wrapper,
)
from AutoXLA.kernels.quantization.tuned_block_sizes import TunedValue


@pytest.fixture
def interpret_quantized_matmul(monkeypatch):
    original = pl.pallas_call

    def pallas_call(*args, **kwargs):
        kwargs["interpret"] = True
        return original(*args, **kwargs)

    monkeypatch.setattr(qm.pl, "pallas_call", pallas_call)
    # No TPU to query for its VMEM size.
    monkeypatch.setattr(qm, "get_device_vmem_limit", lambda: 64 * 1024 * 1024)


@pytest.fixture
def interpret_splash(monkeypatch):
    monkeypatch.setattr(
        splash_attention_kernel,
        "make_splash_mha",
        functools.partial(splash_attention_kernel.make_splash_mha, interpret=True),
    )


@pytest.mark.parametrize("x_q_dtype, tolerance", [(None, 1e-5), (jnp.int8, 0.02)], ids=["w8a16", "w8a8"])
def test_quantized_matmul(interpret_quantized_matmul, x_q_dtype, tolerance):
    rng = np.random.default_rng(0)
    # Deliberately not multiples of the block size, to exercise padding.
    n_batch, n_in, n_out = 100, 200, 300
    x = jnp.asarray(rng.standard_normal((n_batch, n_in)), jnp.float32)
    w = rng.standard_normal((n_out, n_in)).astype(np.float32)
    w_scale = np.abs(w).max(axis=1) / 127.0
    w_q = np.round(w / w_scale[:, None]).astype(np.int8)
    reference = x @ (w_q.astype(np.float32) * w_scale[:, None]).T

    out = qm.quantized_matmul_kernel(
        x, jnp.asarray(w_q), jnp.asarray(w_scale), x_q_dtype=x_q_dtype, tuned_value=TunedValue(128, 128, 128)
    )
    assert out.shape == (n_batch, n_out)
    rel_err = float(jnp.abs(out - reference).mean() / jnp.abs(reference).mean())
    assert rel_err < tolerance, rel_err


def _splash_config():
    from torch_xla.distributed.spmd import Mesh

    # Same mesh as AutoXLA's "fsdp" strategy: batch sharded over 8 devices.
    assert jax.device_count() == 8
    mesh = Mesh(np.arange(8), (8, 1), ("fsdp", "model"))
    blocks = {name: 128 for name in (
        "sa_block_q", "sa_block_kv", "sa_block_kv_compute",
        "sa_block_q_dkv", "sa_block_kv_dkv", "sa_block_kv_dkv_compute",
    )}
    return SplashAttentionConfig(
        mesh=str(mesh),
        qkv_partition_spec=("fsdp", None, None, None),
        segment_ids_partition_spec=("fsdp", None),
        **blocks,
    )


def _reference_attention(q, k, v, soft_cap=None):
    k = jnp.repeat(k, q.shape[1] // k.shape[1], axis=1)
    v = jnp.repeat(v, q.shape[1] // v.shape[1], axis=1)
    logits = jnp.einsum("bhqd,bhkd->bhqk", q, k)
    if soft_cap is not None:
        logits = jnp.tanh(logits / soft_cap) * soft_cap
    seq_len = q.shape[2]
    logits = jnp.where(jnp.tril(jnp.ones((seq_len, seq_len), bool)), logits, -jnp.inf)
    return jnp.einsum("bhqk,bhkd->bhqd", jax.nn.softmax(logits, axis=-1), v)


@pytest.mark.parametrize(
    "num_kv_heads, soft_cap", [(4, None), (2, None), (4, 30.0)], ids=["mha", "gqa", "softcap"]
)
def test_splash_attention(interpret_splash, num_kv_heads, soft_cap):
    rng = np.random.default_rng(0)
    batch, heads, seq_len, head_dim = 8, 4, 256, 128
    q = jnp.asarray(rng.standard_normal((batch, heads, seq_len, head_dim)), jnp.float32)
    k, v = (jnp.asarray(rng.standard_normal((batch, num_kv_heads, seq_len, head_dim)), jnp.float32)
            for _ in range(2))
    config = _splash_config()

    out = splash_attention_jax_wrapper(q, k, v, None, config, soft_cap)
    np.testing.assert_allclose(out, _reference_attention(q, k, v, soft_cap), atol=1e-4, rtol=1e-4)

    grad = jax.grad(lambda q: splash_attention_jax_wrapper(q, k, v, None, config, soft_cap).sum())(q)
    reference_grad = jax.grad(lambda q: _reference_attention(q, k, v, soft_cap).sum())(q)
    np.testing.assert_allclose(grad, reference_grad, atol=1e-3, rtol=1e-3)
