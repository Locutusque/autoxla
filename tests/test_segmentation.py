"""AutoXLAModelForImageSegmentation: loading, quantization and sharding."""

import pytest
import torch
import torch_xla
from transformers import AutoModelForSemanticSegmentation

from AutoXLA import AutoXLAModelForImageSegmentation, QuantizationConfig


def _pixels(batch_size=8):
    return torch.randn(batch_size, 3, 64, 64, generator=torch.Generator().manual_seed(0))


def test_resolves_semantic_segmentation_auto_class(tiny_segformer_dir):
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(tiny_segformer_dir)
    auto_cls = AutoXLAModelForImageSegmentation._resolve_auto_class(config)
    assert auto_cls.__name__ == "AutoModelForSemanticSegmentation"


@pytest.mark.parametrize("strategy", ["fsdp", "2d"])
def test_from_pretrained_matches_reference(tiny_segformer_dir, xla_device, strategy):
    pixels = _pixels()
    reference_model = AutoModelForSemanticSegmentation.from_pretrained(tiny_segformer_dir).eval()
    with torch.no_grad():
        reference = reference_model(pixel_values=pixels).logits

    model = AutoXLAModelForImageSegmentation.from_pretrained(
        tiny_segformer_dir, sharding_strategy=strategy, verbose=False
    ).eval()
    with torch.no_grad():
        logits = model(pixel_values=pixels.to(xla_device)).logits
    torch_xla.sync()

    assert logits.shape == reference.shape
    torch.testing.assert_close(logits.cpu(), reference, rtol=1e-3, atol=1e-3)


def test_from_model_with_quantization(tiny_segformer_dir, xla_device):
    model = AutoModelForSemanticSegmentation.from_pretrained(tiny_segformer_dir)
    model = AutoXLAModelForImageSegmentation.from_model(
        model,
        verbose=False,
        do_quant=True,
        quantization_config=QuantizationConfig(n_bits=8),
    ).eval()
    with torch.no_grad():
        logits = model(pixel_values=_pixels().to(xla_device)).logits
    torch_xla.sync()
    assert torch.isfinite(logits.cpu()).all()
