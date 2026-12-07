"""AutoXLAModelForCausalLM: loading, sharding, FSDPv2 wrapping and training."""

import pytest
import torch
import torch_xla

from AutoXLA import AutoXLAModelForCausalLM, QuantizationConfig
from AutoXLA.optim.came import CAME
from AutoXLA.optim.lion import Lion
from AutoXLA.optim.sm3 import SM3

VOCAB_SIZE = 256  # matches the tiny_llama_dir fixture


def _batch(device, batch_size=8, seq_len=16, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, VOCAB_SIZE, (batch_size, seq_len), generator=generator).to(device)


def _train(model, optimizer, input_ids, steps):
    losses = []
    for _ in range(steps):
        loss = model(input_ids=input_ids, labels=input_ids).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        torch_xla.sync()
        losses.append(loss.item())
    return losses


@pytest.mark.parametrize("strategy", ["fsdp", "2d", "3d"])
def test_sharded_training_step(tiny_llama_dir, xla_device, strategy):
    model = AutoXLAModelForCausalLM.from_pretrained(
        tiny_llama_dir, sharding_strategy=strategy, verbose=False
    )
    optimizer = Lion(model.parameters(), lr=1e-4)
    (loss,) = _train(model, optimizer, _batch(xla_device), steps=1)
    assert torch.isfinite(torch.tensor(loss))


@pytest.mark.parametrize("strategy", ["dp", "mp"])
def test_sharding_without_fsdp_wrap(tiny_llama_dir, xla_device, strategy):
    model = AutoXLAModelForCausalLM.from_pretrained(
        tiny_llama_dir, sharding_strategy=strategy, use_fsdp_wrap=False, verbose=False
    )
    optimizer = Lion(model.parameters(), lr=1e-4)
    (loss,) = _train(model, optimizer, _batch(xla_device), steps=1)
    assert torch.isfinite(torch.tensor(loss))


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="Known bug: the dp/mp meshes have no 'fsdp' axis, which FSDPv2 wrapping "
    "(the default) requires. Remove this marker once fixed.",
)
@pytest.mark.parametrize("strategy", ["dp", "mp"])
def test_sharding_with_fsdp_wrap_dp_mp(tiny_llama_dir, strategy):
    AutoXLAModelForCausalLM.from_pretrained(
        tiny_llama_dir, sharding_strategy=strategy, verbose=False
    )


@pytest.mark.parametrize(
    "optimizer_cls, lr", [(Lion, 1e-3), (CAME, 1e-3), (SM3, 1e-1)], ids=["lion", "came", "sm3"]
)
def test_optimizers_reduce_loss(tiny_llama_dir, xla_device, optimizer_cls, lr):
    model = AutoXLAModelForCausalLM.from_pretrained(tiny_llama_dir, verbose=False)
    optimizer = optimizer_cls(model.parameters(), lr=lr)
    losses = _train(model, optimizer, _batch(xla_device), steps=5)
    assert all(torch.isfinite(torch.tensor(losses)))
    assert losses[-1] < losses[0], losses


@pytest.mark.parametrize("bits, tolerance", [(8, 0.02), (4, 0.25)])
def test_quantized_model_matches_reference(tiny_llama_dir, xla_device, bits, tolerance):
    from transformers import AutoModelForCausalLM

    input_ids = _batch("cpu")
    reference_model = AutoModelForCausalLM.from_pretrained(tiny_llama_dir, attn_implementation="eager")
    with torch.no_grad():
        reference = reference_model.eval()(input_ids).logits

    model = AutoXLAModelForCausalLM.from_pretrained(
        tiny_llama_dir,
        verbose=False,
        gradient_checkpointing=False,
        do_quant=True,
        quantization_config=QuantizationConfig(n_bits=bits),
    )
    with torch.no_grad():
        logits = model.eval()(input_ids=input_ids.to(xla_device)).logits.cpu()

    rel_err = ((logits - reference).abs().mean() / reference.abs().mean()).item()
    assert rel_err < tolerance, rel_err


def test_invalid_arguments(tiny_llama_dir):
    with pytest.raises(ValueError, match="auto_shard"):
        AutoXLAModelForCausalLM.from_pretrained(tiny_llama_dir, auto_shard=False, verbose=False)
    with pytest.raises(ValueError, match="quantization"):
        AutoXLAModelForCausalLM.from_pretrained(tiny_llama_dir, do_quant=True, verbose=False)
    with pytest.raises(NotImplementedError):
        AutoXLAModelForCausalLM._create_mesh(8, strategy="4d")
