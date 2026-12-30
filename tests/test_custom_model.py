"""Path-based integration, with no Transformers or FlashAttention dependency."""
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from flash_core_eval import FlashCoreEval, ModelAdapter, load_prepared
from scoring_reference import forward_selected
from flash_core_eval.attention import shared_prefix_attn
from flash_core_eval.model import ModelGeometry, UnsupportedModelError
from test_data import TINY_TASKS, TinyTokenizer, make_artifact, tiny_rows


def flash(q, k, v, *, causal, window_size, softmax_scale, softcap):
    # Independent reference for the FlashAttention calling convention.
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    scores = (q @ k.transpose(-2, -1)) * softmax_scale
    scores = softcap * torch.tanh(scores / softcap)
    pos = torch.arange(q.size(2))
    age = pos[:, None] - pos
    mask = age < 0
    if window_size[0] >= 0:
        mask |= age > window_size[0]
    return (scores.masked_fill(mask, -torch.inf).softmax(-1) @ v).transpose(1, 2)


class Block(nn.Module):
    def __init__(self, sdpa, left):
        super().__init__()
        self.qkv = nn.Linear(16, 48)
        self.kernel = F.scaled_dot_product_attention if sdpa else flash
        self.sdpa = sdpa
        self.window = (left, 0)
        self.extra = {}

    def forward(self, x, cos, sin):
        def rotate(t):
            a, b = t.chunk(2, -1)
            return cos * t + sin * torch.cat((-b, a), -1)

        q, k, v = self.qkv(x).view(*x.shape[:2], 3, 2, 8).unbind(2)
        q, k = rotate(q), rotate(k)
        if self.sdpa:
            y = self.kernel(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                            is_causal=True, scale=0.73, **self.extra).transpose(1, 2)
        else:
            y = self.kernel(q, k, v, causal=True, window_size=self.window,
                            softmax_scale=0.73, softcap=1.5, **self.extra)
        return x + y.reshape_as(x)


class TinyLM(nn.Module):
    def __init__(self, sdpa):
        super().__init__()
        self.config = SimpleNamespace(n_layers=2, n_heads=2, sliding_window=None if sdpa else 2)
        self.embed = nn.Embedding(128, 16)
        self.blocks = nn.ModuleList([Block(sdpa, 1), Block(sdpa, -1)])
        self.output = nn.Linear(16, 128)
        phase = torch.arange(64)[:, None, None] * 0.8
        self.register_buffer("cos", phase.cos())
        self.register_buffer("sin", phase.sin())
        self.register_buffer("cache", torch.stack((self.cos, self.sin), -1))
        self.split = sdpa

    def features(self, ids):
        x = self.embed(ids)
        cos, sin = (self.cos, self.sin) if self.split else self.cache.unbind(-1)
        for block in self.blocks:
            x = block(x, cos[:ids.size(1)], sin[:ids.size(1)])
        return x

    def forward(self, ids):
        return self.output(self.features(ids))


def spec(sdpa):
    return ModelAdapter(attention="blocks.*.kernel", rope=("cos", "sin") if sdpa else "cache",
                        lm_head="output")


@pytest.mark.parametrize("sdpa", [True, False])
def test_custom_packed_matches_native(sdpa, tmp_path):
    torch.manual_seed(7)
    model = TinyLM(sdpa)
    model.blocks[1].eval()
    tok = TinyTokenizer()
    ev = FlashCoreEval(model, tok, batch_size=4, adapter=spec(sdpa))
    ids = torch.tensor([[1, 3, 4, 5, 6, 7, 8]])
    positions = torch.tensor([[0, 1, 2, 3, 4, 3, 4]])
    segments = torch.tensor([[0, 3, 0], [3, 5, 3], [5, 7, 3]])
    actual = forward_selected(
        ev.adapter, ids, positions=positions, segments=segments, attention_op=shared_prefix_attn,
        select=torch.tensor([[0, 4], [0, 6]]))
    expected = model(torch.tensor([[1, 3, 4, 5, 6], [1, 3, 4, 7, 8]]))
    torch.testing.assert_close(actual.logits, expected[:, -1])
    assert model.training and not model.blocks[1].training

    artifact = make_artifact(tmp_path / "data", "cap16", 16, tiny_rows(), TINY_TASKS)
    ds = load_prepared(artifact, "cap16", tokenizer=tok, cache_dir=tmp_path / "cache")
    native = FlashCoreEval(model, tok, batch_size=1, adapter=spec(sdpa)).prepare_eval(ds, strategy="ordinary")
    ev.prepare_eval(ds, strategy="packed")
    before = ev.evaluate(return_details=True)
    assert before == native.evaluate(return_details=True)
    model.output = nn.Linear(16, 128)
    with torch.no_grad():
        model.output.weight.zero_()
        model.output.bias.zero_()
    after = ev.evaluate(return_details=True)
    assert after == native.evaluate(return_details=True)
    assert after.predictions != before.predictions


def test_geometry_aliases_and_unknown_width():
    model = TinyLM(True)
    cfg = model.config
    cfg.num_attention_heads = cfg.num_key_value_heads = None
    adapter = spec(True).bind(model, None)
    assert adapter.geometry() == ModelGeometry(16, 2, 2, 8, 64)
    assert ModelGeometry.from_config(cfg, 16, require_heads=True) == adapter.geometry()
    assert not adapter.capabilities.gqa
    cfg.n_kv_heads = 1
    assert spec(True).bind(model, None).capabilities.gqa
    assert ModelGeometry.from_config(cfg, 17).head_dim is None
    cfg.head_dim = 12
    assert ModelGeometry.from_config(cfg, 17).head_dim == 12
    with pytest.raises(UnsupportedModelError, match="head count"):
        ModelGeometry.from_config(None, 16, require_heads=True)


def test_custom_reject_and_restore():
    model = TinyLM(False)
    tok = TinyTokenizer()
    with pytest.raises(UnsupportedModelError, match="missing"):
        FlashCoreEval(model, tok, batch_size=4, adapter=ModelAdapter(attention="blocks.*.missing", rope="cache"))
    ev = FlashCoreEval(model, tok, batch_size=4, adapter=spec(False))
    ids = torch.tensor([[1, 2, 3]])
    cache, head = model.cache, model.output
    for extra, error in [({"mystery": 1}, TypeError), ({}, UnsupportedModelError)]:
        model.blocks[1].extra = extra
        model.blocks[1].window = (2, 1)
        with pytest.raises(error):
            ev.adapter.forward_hidden(ids, positions=ids, attention_op=shared_prefix_attn)
        assert all(block.kernel is flash for block in model.blocks)
        assert model.training and model.cache is cache and model.output is head


def test_custom_invalid_paths_and_positions():
    model, tok = TinyLM(True), TinyTokenizer()
    with pytest.raises(UnsupportedModelError, match="every layer"):
        FlashCoreEval(model, tok, batch_size=4, adapter=ModelAdapter(attention="blocks.0.kernel", rope="cache"))
    ev = FlashCoreEval(model, tok, batch_size=4, adapter=spec(True))
    ids = torch.tensor([[1, 2], [1, 3]])
    with pytest.raises(UnsupportedModelError, match="arange"):
        ev.adapter.forward_hidden(ids, positions=ids)
    model.blocks[1].extra = {"attn_mask": torch.ones(2, 2)}
    with pytest.raises(UnsupportedModelError, match="mask"):
        ev.adapter.forward_hidden(ids, attention_op=shared_prefix_attn)
    assert model.blocks[1].kernel is F.scaled_dot_product_attention
    model.blocks[1].kernel = partial(F.scaled_dot_product_attention, scale=0.73)
    with pytest.raises(UnsupportedModelError, match="pre-bound"):
        FlashCoreEval(model, tok, batch_size=4, adapter=spec(True))
    with pytest.raises(TypeError, match="custom paths"):
        ModelAdapter(model, tok, attention="blocks.*.kernel", rope="cache")
    model.blocks[1].kernel = F.scaled_dot_product_attention
    model.config.logits_softcap = 2.0
    with pytest.raises(UnsupportedModelError, match="linear output"):
        FlashCoreEval(model, tok, batch_size=4, adapter=spec(True))
    model.config.logits_softcap = None
    model.config.rope_type = "dynamic"
    with pytest.raises(UnsupportedModelError, match="dynamic"):
        FlashCoreEval(model, tok, batch_size=4, adapter=spec(True))


def test_custom_attention_bypass_fails_and_restores():
    model = TinyLM(False)
    ev = FlashCoreEval(model, TinyTokenizer(), batch_size=4, adapter=spec(False))
    model.blocks[1].forward = lambda x, cos, sin: x
    with pytest.raises(UnsupportedModelError, match="exactly once"):
        ev.adapter.forward_hidden(torch.tensor([[1, 2]]), attention_op=shared_prefix_attn)
    assert all(block.kernel is flash for block in model.blocks)


def test_custom_compiled_training_uses_one_graph():
    model = TinyLM(False)
    ev = FlashCoreEval(model, TinyTokenizer(), batch_size=4, adapter=spec(False))
    graphs = []

    def record(graph, inputs):
        graphs.append(graph)
        return graph.forward

    train_model = torch.compile(model, backend=record, dynamic=False, fullgraph=True)
    ids = torch.tensor([[1, 2, 3, 4]])
    train_model(ids).sum().backward()
    ev.adapter.forward_hidden(ids, positions=torch.tensor([[0, 1, 2, 2]]),
                              segments=torch.tensor([[0, 2, 0], [2, 3, 2], [3, 4, 2]]),
                              attention_op=shared_prefix_attn)
    torch.testing.assert_close(train_model(ids), model(ids))
    assert len(graphs) == 1
