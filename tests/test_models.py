"""Model tests (plan Phase 2): shapes, spike counts, MACs, SynOps, tie-break, CPU loading."""
import io

import pytest
import torch

from src.models import build_model, count_macs, fanouts, input_shape, predict_snn, synops

T = 25


def _spikes(T, B, C, H, p=0.3, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(T, B, C, H, H, generator=g) < p).float()


@pytest.mark.parametrize("dataset,hw", [("mnist", 28), ("fmnist", 28), ("cifar10g", 32)])
@pytest.mark.parametrize("cin", [1, 2])
def test_snn_shapes_and_spike_counts(dataset, hw, cin):
    torch.manual_seed(0)
    m = build_model("snn", dataset, cin)
    x = _spikes(5, 3, cin, hw)
    spk, mem = m(x)
    assert spk.shape == (5, 3, 10) and mem.shape == (5, 3, 10)
    n_hidden = 2 if dataset != "cifar10g" else 3
    assert list(m.spike_counts) == ["input"] + [f"L{i + 1}" for i in range(n_hidden)] + ["out"]
    for v in m.spike_counts.values():
        assert v.shape == (3,) and not v.requires_grad
    assert torch.equal(m.spike_counts["input"], x.sum(dim=(0, 2, 3, 4)))
    assert torch.equal(m.spike_counts["out"], spk.sum(dim=(0, 2)))


@pytest.mark.parametrize("dataset,hw", [("mnist", 28), ("cifar10g", 32)])
def test_cnn_shapes(dataset, hw):
    m = build_model("cnn", dataset, 2)
    assert m(torch.rand(4, 2, hw, hw)).shape == (4, 10)


def test_small_cnn_macs_exact():
    """Plan Phase 2: conv1 172,800 + conv2 614,400 + fc 5,120 = 792,320."""
    m = build_model("cnn", "mnist", 1)
    assert count_macs(m, input_shape("mnist", 1)) == 792_320


def test_small_cnn_macs_two_channels():
    m = build_model("cnn", "mnist", 2)
    assert count_macs(m, (2, 28, 28)) == 2 * 172_800 + 614_400 + 5_120


def test_lif_config_is_locked_values():
    m = build_model("snn", "mnist", 1)
    for lif in list(m.lifs) + [m.lif_out]:
        assert float(lif.beta) == pytest.approx(0.9)
        assert float(lif.threshold) == pytest.approx(1.0)
        assert lif.reset_mechanism == "subtract"
        assert not isinstance(lif.beta, torch.nn.Parameter)


def test_fanouts_small():
    m = build_model("snn", "mnist", 1)
    assert fanouts(m) == {"input": 12 * 25, "L1": 32 * 25, "L2": 10}


def test_synops_toy_hand_computed():
    """Toy SNN-like counts: SynOps = sum(input spikes to layer) x fan-out."""
    m = build_model("snn", "mnist", 1)
    counts = {"input": torch.tensor([10.0, 0.0]), "L1": torch.tensor([2.0, 1.0]),
              "L2": torch.tensor([3.0, 4.0]), "out": torch.tensor([5.0, 5.0])}
    # image 0: 10*300 + 2*800 + 3*10 = 4630 ; image 1: 0 + 800 + 40 = 840 (output spikes have no fan-out)
    assert synops(m, counts).tolist() == [4630.0, 840.0]


def test_synops_single_conv_layer_by_hand():
    """One conv layer, C_out=4, k=3, stride 1: each input spike reaches 4*9 = 36 synapses."""
    m = build_model("snn", "mnist", 1)
    m.convs[0] = torch.nn.Conv2d(1, 4, 3)
    assert fanouts(m)["input"] == 36
    counts = {"input": torch.tensor([7.0]), "L1": torch.tensor([0.0]), "L2": torch.tensor([0.0])}
    assert synops(m, counts).item() == 7 * 36


def test_layerwise_forward_equals_stepwise_reference():
    """The layer-by-layer forward must equal the usual step-by-step snnTorch loop (values and grads)."""
    torch.manual_seed(1)
    m = build_model("snn", "mnist", 1)
    x = _spikes(T, 4, 1, 28, p=0.4, seed=3)
    spk, mem = m(x)
    loss = (mem.sum() + spk.sum())
    loss.backward()
    g_fast = [p.grad.clone() for p in m.parameters()]
    m.zero_grad()

    mems = [None] * 3
    ref_spk, ref_mem = [], []
    lifs = list(m.lifs) + [m.lif_out]
    for t in range(T):
        h = x[t]
        for i, conv in enumerate(m.convs):
            cur = m.pool(conv(h))
            if mems[i] is None:
                mems[i] = torch.zeros_like(cur)
            h, mems[i] = lifs[i](cur, mems[i])
        cur = m.fc(h.flatten(1))
        if mems[2] is None:
            mems[2] = torch.zeros_like(cur)
        s, mems[2] = m.lif_out(cur, mems[2])
        ref_spk.append(s)
        ref_mem.append(mems[2])
    ref_spk, ref_mem = torch.stack(ref_spk), torch.stack(ref_mem)
    (ref_mem.sum() + ref_spk.sum()).backward()
    assert torch.equal(spk, ref_spk)
    assert torch.allclose(mem, ref_mem, atol=1e-5)
    for a, p in zip(g_fast, m.parameters()):
        assert torch.allclose(a, p.grad, atol=1e-4, rtol=1e-4)


def test_hidden_state_reset_between_batches():
    torch.manual_seed(0)
    m = build_model("snn", "mnist", 1)
    x = _spikes(T, 2, 1, 28, seed=5)
    a, _ = m(x)
    m(_spikes(T, 2, 1, 28, p=0.9, seed=6))  # a different batch in between
    b, _ = m(x)
    assert torch.equal(a, b)


def test_surrogate_gradients_nonzero():
    torch.manual_seed(0)
    m = build_model("snn", "mnist", 1)
    spk, mem = m(_spikes(T, 2, 1, 28, p=0.5))
    spk.sum().backward()
    assert m.convs[0].weight.grad.abs().sum() > 0


def test_predict_snn_tie_break_picks_higher_membrane():
    spk = torch.zeros(3, 2, 10)
    mem = torch.zeros(3, 2, 10)
    # image 0: classes 2 and 7 tie on 2 spikes; class 7 has higher summed membrane
    spk[0, 0, 2] = spk[1, 0, 2] = 1
    spk[0, 0, 7] = spk[2, 0, 7] = 1
    mem[:, 0, 2] = 0.1
    mem[:, 0, 7] = 0.5
    mem[:, 0, 4] = 9.0           # highest membrane but fewer spikes -> must not win
    # image 1: no output spikes at all -> membrane decides (class 5), not class 0
    mem[:, 1, 5] = 0.3
    assert predict_snn(spk, mem).tolist() == [7, 5]


def test_predict_snn_clear_winner():
    spk = torch.zeros(4, 1, 10)
    spk[:, 0, 3] = 1
    spk[0, 0, 8] = 1
    mem = torch.zeros(4, 1, 10)
    mem[:, 0, 8] = 100.0
    assert predict_snn(spk, mem).tolist() == [3]


@pytest.mark.parametrize("model_type", ["snn", "cnn"])
def test_state_dict_loads_on_cpu(model_type):
    m = build_model(model_type, "mnist", 1)
    buf = io.BytesIO()
    torch.save(m.state_dict(), buf)
    buf.seek(0)
    m2 = build_model(model_type, "mnist", 1)
    m2.load_state_dict(torch.load(buf, map_location="cpu", weights_only=True))
    for a, b in zip(m.state_dict().values(), m2.state_dict().values()):
        assert torch.equal(a, b)


def test_build_model_rejects_unknown():
    with pytest.raises(ValueError):
        build_model("rnn", "mnist", 1)
    with pytest.raises(ValueError):
        build_model("snn", "imagenet", 1)


# --------------------------------------------------------------------------- CIFAR model (Phase 5)
def test_cifar_cnn_macs_exact():
    """conv1 294,912 + conv2 4,718,592 + conv3 4,718,592 + fc 20,480 = 9,752,576."""
    m = build_model("cnn", "cifar10g", 1)
    assert count_macs(m, input_shape("cifar10g", 1)) == 9_752_576


def test_cifar_cnn_macs_two_channels():
    m = build_model("cnn", "cifar10g", 2)
    assert count_macs(m, input_shape("cifar10g", 2)) == 2 * 294_912 + 2 * 4_718_592 + 20_480


def test_fanouts_cifar():
    m = build_model("snn", "cifar10g", 2)
    assert fanouts(m) == {"input": 32 * 9, "L1": 64 * 9, "L2": 128 * 9, "L3": 10}


@pytest.mark.parametrize("model_type", ["snn", "cnn"])
@pytest.mark.parametrize("cin", [1, 2])
def test_cifar_one_batch_forward_backward(model_type, cin):
    """Smoke test: one batch of the CIFAR model through the training loss, backward and one Adam step."""
    from src.train import loss_fn

    torch.manual_seed(0)
    m = build_model(model_type, "cifar10g", cin)
    y = torch.arange(4) % 10
    if model_type == "snn":
        out = m(_spikes(T, 4, cin, 32, p=0.3))
        assert out[0].shape == (T, 4, 10)
    else:
        out = m(torch.rand(4, cin, 32, 32))
        assert out.shape == (4, 10)
    loss = loss_fn(model_type, out, y)
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    assert m.convs[0].weight.grad.abs().sum() > 0
    before = m.convs[0].weight.detach().clone()
    torch.optim.Adam(m.parameters(), lr=5e-4).step()
    assert not torch.equal(before, m.convs[0].weight)
