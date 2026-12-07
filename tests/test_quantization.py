"""ModelQuantizer on plain CPU modules (pure-torch dequantize + matmul path)."""

import copy

import pytest
import torch

from AutoXLA import ModelQuantizer, QuantizationConfig
from AutoXLA.quantization.language_model_quantizer import (
    QuantizedLinear,
    pack_int4_to_int8,
    unpack_int8_to_int4,
)


@pytest.fixture
def linear_model():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(256, 128), torch.nn.GELU(), torch.nn.Linear(128, 64))


@pytest.mark.parametrize(
    "bits, block_size, symmetric, tolerance",
    [
        (8, -1, True, 0.02),
        (8, 64, True, 0.02),
        (8, -1, False, 0.02),
        (4, -1, True, 0.2),
        (4, 64, True, 0.2),
    ],
)
def test_quantized_output_close_to_float(linear_model, bits, block_size, symmetric, tolerance):
    x = torch.randn(8, 256, generator=torch.Generator().manual_seed(1))
    reference = linear_model(x)
    config = QuantizationConfig(n_bits=bits, block_size=block_size, symmetric=symmetric)
    quantized = ModelQuantizer(config).quantize_model(copy.deepcopy(linear_model))

    assert sum(isinstance(m, QuantizedLinear) for m in quantized.modules()) == 2
    rel_err = ((quantized(x) - reference).abs().mean() / reference.abs().mean()).item()
    assert rel_err < tolerance, rel_err


def test_int4_pack_roundtrip():
    values = torch.randint(-8, 8, (16, 32), dtype=torch.int8)
    packed, shape = pack_int4_to_int8(values)
    assert packed.numel() == values.numel() // 2
    assert torch.equal(unpack_int8_to_int4(packed, shape), values)


def test_exclude_layers(linear_model):
    config = QuantizationConfig(n_bits=8, exclude_layers=["2"])
    quantized = ModelQuantizer(config).quantize_model(copy.deepcopy(linear_model))
    assert isinstance(quantized[0], QuantizedLinear)
    assert isinstance(quantized[2], torch.nn.Linear)


def test_invalid_bit_width():
    with pytest.raises(AssertionError):
        QuantizationConfig(n_bits=3)
