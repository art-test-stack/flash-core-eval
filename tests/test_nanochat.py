"""Parity and isolation against the optional upstream nanochat checkout."""
from copy import deepcopy

import pytest
import torch

from flash_core_eval import FlashCoreEval, load_prepared
from flash_core_eval.attention import shared_prefix_attn
from flash_core_eval.integrations import nanochat
from scoring_reference import forward_selected
from test_data import TINY_TASKS, TinyTokenizer, make_artifact, tiny_rows

gpt = pytest.importorskip("nanochat.gpt")


@pytest.fixture
def model():
    torch.manual_seed(7)
    net = gpt.GPT(gpt.GPTConfig(sequence_len=32, vocab_size=127, n_layer=2, n_head=2, n_kv_head=1, n_embd=32))
    net.init_weights()
    # The stock initialization zeros both smear and the attention output.
    with torch.no_grad():
        net.smear_lambda.fill_(0.7)
        net.lm_head.weight.normal_(std=0.4)
        for block in net.transformer.h:
            block.attn.c_proj.weight.normal_(std=0.08)
    net.window_sizes = [(2, 0), (32, 0)]
    return net


@torch.no_grad()
def test_packed_matches_independent_forwards(model, tmp_path):
    tok = TinyTokenizer()
    adapter = nanochat(model, tok)
    rows = torch.tensor([[1, 2, 3, 4], [1, 2, 5, 6], [7, 8, 9, 10], [7, 8, 11, 12]])
    expected = model(rows)[:, -1]
    ids = torch.arange(1, 13).view(1, -1)
    pos = torch.tensor([[0, 1, 2, 3, 2, 3] * 2])
    seg = torch.tensor([[0, 2, 0, -1], [2, 4, 2, 0], [4, 6, 2, 0], [6, 6, 2, 0],
                        [6, 8, 0, -1], [8, 10, 2, 4], [10, 12, 2, 4]])
    select = torch.tensor([[0, 3], [0, 5], [0, 9], [0, 11]])
    for n, segments in [(2, seg[:3, :3]), (4, seg)]:
        width = 3 * n
        actual = forward_selected(adapter, ids[:, :width], positions=pos[:, :width], segments=segments,
                                  select=select[:n], attention_op=shared_prefix_attn)
        torch.testing.assert_close(actual.logits, expected[:n])

    artifact = make_artifact(tmp_path / "data", "cap16", 16, tiny_rows(), TINY_TASKS)
    ds = load_prepared(artifact, "cap16", tokenizer=tok, cache_dir=tmp_path / "cache")
    ev = FlashCoreEval(adapter, batch_size=4)
    native = ev.prepare_eval(ds).evaluate(return_details=True)
    assert ev.prepare_eval(ds, strategy="packed-multi").evaluate(return_details=True) == native


@torch.no_grad()
def test_isolation_and_restoration(model):
    adapter = nanochat(model, TinyTokenizer())
    model.transformer.h[0].eval()
    cos, sin = model.cos, model.sin
    other = deepcopy(model)
    original = gpt.flash_attn
    ids = torch.tensor([[1, 2, 3, 4]])
    before = model(ids)

    def fail(*args, **kwargs):
        assert gpt.flash_attn is original
        torch.testing.assert_close(other(ids), before)
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        adapter.forward_hidden(ids, positions=torch.tensor([[0, 1, 0, 1]]),
                               segments=torch.tensor([[0, 2, 0], [2, 4, 0]]), attention_op=fail)
    assert model.training and not model.transformer.h[0].training
    assert model.cos is cos and model.sin is sin
    assert all("forward" not in vars(block.attn) for block in model.transformer.h)
    assert not model.smear_gate._forward_hooks and not model.transformer.h[0]._forward_pre_hooks
    torch.testing.assert_close(model(ids), before)
    # A single-token choice can leave just the BOS predictor.
    bos = forward_selected(adapter, ids[:, :1], positions=torch.tensor([[0]]),
                           segments=torch.tensor([[0, 1, 0, -1]]), select=torch.tensor([[0, 0]]),
                           attention_op=shared_prefix_attn)
    torch.testing.assert_close(bos.logits, before[:, 0])
