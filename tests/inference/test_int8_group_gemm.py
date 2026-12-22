"""Run on the target GPU before a distributed benchint8 sweep."""
import pytest
import torch
from torch import nn

from hymm.models.dit.modules.int8_stored_bf16_linear import (
    Int8StoredBF16Linear, configure_w8a8, quantize_weight,
)


def test_scope_reversible():
    model = nn.Module()
    model.img_mlp = nn.Module()
    model.img_mlp.fc1 = Int8StoredBF16Linear(nn.Linear(128, 2))
    model.proj = Int8StoredBF16Linear(nn.Linear(128, 3))
    assert configure_w8a8(model, "all_linear") == 2
    assert configure_w8a8(model, "img_mlp") == 1
    assert model.img_mlp.fc1.use_w8a8 and not model.proj.use_w8a8
    for scope, compiled in [("invalid", False), ("img_mlp", True)]:
        with pytest.raises(ValueError):
            configure_w8a8(model, scope, compiled=compiled)
    assert configure_w8a8(model, "none") == 0
    assert not model.img_mlp.fc1.use_w8a8
    with pytest.raises(ValueError, match="matched no"):
        configure_w8a8(nn.Linear(128, 1), "all_linear")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("m,n,k,bias", [(1, 7, 64, False), (35, 73, 301, True),
                                        (8, 64, 256, False), (64, 128, 2048, True)])
def test_group128_gpu(m, n, k, bias):
    torch.manual_seed(42)
    original = nn.Linear(k, n, bias=bias, dtype=torch.bfloat16, device="cuda")
    layer = Int8StoredBF16Linear(original)
    weight = original.weight.detach().clone()
    weight[::2, :128] *= 32
    weight[0, :128] = 0
    layer.weight_q, layer.weight_scale = quantize_weight(weight)
    x = torch.randn(2, k, m, dtype=torch.bfloat16, device="cuda").transpose(1, 2)
    x[0, 0] = 0
    x[1, :, 128:256] *= 8
    before = layer(x)
    state = {key: t.clone() for key, t in layer.state_dict().items()}
    configure_w8a8(layer, "all_linear")
    actual = layer(x)
    # Exact integer dot products via FP64, with independent per-group scaling.
    expected = torch.zeros_like(actual, dtype=torch.float64)
    for g, a in enumerate(x.float().split(128, dim=-1)):
        peak = a.abs().amax(-1, keepdim=True)
        sx = torch.where(peak == 0, 1., peak / 127)
        normalized = a.double().abs() * 127 / torch.where(peak == 0, 1., peak)
        aq = a.sign() * (normalized + 0.5).floor().clamp_max(127)
        w = layer.weight_q[:, g * 128:(g + 1) * 128]
        expected += (aq.double() @ w.double().T) * sx * layer.weight_scale[:, g]
    if bias:
        expected += layer.bias
    torch.testing.assert_close(actual, expected.bfloat16(), rtol=0.008, atol=0.0001)
    configure_w8a8(layer, "none")
    assert torch.equal(before, layer(x))
    assert all(torch.equal(value, state[key]) for key, value in layer.state_dict().items())
