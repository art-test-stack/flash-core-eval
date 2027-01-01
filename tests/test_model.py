"""A1 tests for the C4 model adapter (src/flash_core_eval/model.py + tests/gptlab.py).

Real tiny causal transformers within laptop limits (<=2 layers, d_model/depth
<= 32, <=2 query heads, context <= 258, <=4 rows per forward), on CPU:

- HF transformers 5.27 (bench extra): tiny LlamaForCausalLM, attention registry
  layout (B,H,T,D) in / (B,T,H,D) out, scaling supplied by the module.
- GPT-Lab @ 3a2b132 (read-only reference, path via CORE_EVAL_GPTLAB_SRC): tiny
  DenseTransformer, attention layout (B,T,H,D) both ways.

Verified against the native full forward for identical inputs/positions, with
checks of full-head calls and shapes, exception
restoration, and ordinary + injected (C5) attention contracts.
"""

import os
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from scoring_reference import forward_selected
from flash_core_eval.attention import (  # noqa: E402
    UnsupportedBackendError,
    get_attention_backend,
)
from flash_core_eval.model import (  # noqa: E402
    ModelAdapter,
    UnsupportedModelError,
    hf_backend,
)

transformers = pytest.importorskip("transformers", reason="bench extra: transformers not installed")

_gptlab_src = os.environ.get("CORE_EVAL_GPTLAB_SRC")
if _gptlab_src:
    sys.path.insert(0, _gptlab_src)


class DummyTokenizer:
    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size
        self.bos_token_id = 0
        self.eos_token_id = 1


# ---------------------------------------------------------------------- #
# C5 reference attention op (torch math) used as the injected op         #
# ---------------------------------------------------------------------- #

def torch_shared_prefix_attn(q, k, v, *, segments, positions, scale, softcap=None, window=None):
    """C5 op: q (T,Hq,D), k/v (T,Hkv,D) -> (T,Hq,D).

    Visibility = shared root prefix [0, prefix_len) + own segment, plus logical
    causal/window condition on positions (bottom-right aligned).
    """
    T, Hq, D = q.shape
    Hkv = k.shape[1]
    assert Hq % Hkv == 0, "GQA: Hq must be divisible by Hkv"
    rep = Hq // Hkv
    if rep > 1:
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    pos = positions.detach().to(torch.long).cpu()
    seg = segments.detach().to(torch.long).cpu()
    visible = torch.zeros(T, T, dtype=torch.bool)
    for s, e, p in seg.tolist():
        visible[s:e, s:e] = True   # own segment
        visible[s:e, :p] = True    # shared root prefix
    causal = pos[:, None] >= pos[None, :]
    if window is not None:
        # C5 contract (settled in TODO section 14): window is None or a positive
        # int = LEFT-only logical window; right is always 0 (adapters reject
        # right != 0 before the op is called).
        left = int(window)
        causal &= pos[None, :] > (pos[:, None] - left)
    mask = visible & causal
    scores = torch.einsum("qhd,khd->hqk", q.float(), k.float()) * scale
    if softcap is not None:
        scores = softcap * torch.tanh(scores / softcap)
    scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
    w = torch.softmax(scores, dim=-1)
    out = torch.einsum("hqk,khd->qhd", w, v.float())
    return out.to(q.dtype)


# ---------------------------------------------------------------------- #
# tiny model fixtures                                                     #
# ---------------------------------------------------------------------- #

def _hf_config(**kw):
    from transformers import LlamaConfig
    base = dict(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
        head_dim=16, max_position_embeddings=32,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        attention_bias=False, tie_word_embeddings=False,
    )
    base.update(kw)
    return LlamaConfig(**base)


def make_hf_model(**kw):
    from transformers import LlamaForCausalLM
    torch.manual_seed(1234)
    cfg = _hf_config(**kw)
    model = LlamaForCausalLM(cfg).to("cpu").eval()
    return model, DummyTokenizer(cfg.vocab_size)


def _gptlab():
    return pytest.importorskip(
        "gpt_lab.model.gpt", reason="gpt-lab source not available; set CORE_EVAL_GPTLAB_SRC")


def make_gptlab_model(**overrides):
    gpt = _gptlab()
    from gpt_lab.model.gpt import DenseTransformer
    from gpt_lab.utils.schemas import TransformerConfig
    torch.manual_seed(1234)
    base = dict(
        vocab_size=100, max_context=32, d_model=32, d_ffn=64,
        n_heads=2, n_kv_heads=2, n_layers=2, d_head=16,
        window_pattern="L", attn_impl="sdpa", softcap=18.0,
    )
    base.update(overrides)
    cfg = TransformerConfig(**base)
    model = DenseTransformer(cfg).to("cpu")
    model.init_weights()
    model.eval()
    return model, DummyTokenizer(cfg.vocab_size)


def make_gptlab_adapter(**overrides):
    model, tok = make_gptlab_model(**overrides)
    import gptlab as gptlab_glue
    return gptlab_glue.gptlab_adapter(model, tok), model


def make_hf_adapter(**kw):
    model, tok = make_hf_model(**kw)
    return ModelAdapter(model, tok, attention="standard", project="head"), model


def _ids(B, T, vocab, seed=7):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab, (B, T), generator=g)


def _select(B, T, cols):
    rows = torch.arange(B).repeat_interleave(len(cols))
    c = torch.tensor(cols).repeat(B)
    return torch.stack([rows, c], dim=1)


# ---------------------------------------------------------------------- #
# capability flags                                                        #
# ---------------------------------------------------------------------- #

def test_capabilities_hf():
    adapter, model = make_hf_adapter(num_key_value_heads=1)
    cap = adapter.capabilities
    attn0 = model.model.layers[0].self_attn
    assert cap.attn_layout == "BHTD"           # HF registry 5.27: (B,H,T,D) in
    assert cap.positional == "rope" and cap.rope_type == "default"
    assert cap.native_scale == attn0.scaling == 16 ** -0.5   # supplied scale, not guessed
    assert cap.gqa is True
    assert cap.sliding_window is False
    assert cap.logits_softcap is None and cap.attention_softcap is None
    assert cap.head_bias is False
    assert cap.head_dtype == model.lm_head.weight.dtype
    assert cap.tied_embeddings is False
    assert cap.max_context == 32
    assert cap.attn_impl == "sdpa"


def test_capabilities_hf_sliding_window():
    adapter, _ = make_hf_adapter(sliding_window=8, layer_types=["sliding_attention", "full_attention"])
    assert adapter.capabilities.sliding_window is True


def test_capabilities_gptlab():
    adapter, model = make_gptlab_adapter()
    cap = adapter.capabilities
    assert cap.attn_layout == "BTHD"           # GPT-Lab @3a2b132: (B,T,H,D)
    assert cap.positional == "rope" and cap.rope_type == "default"
    assert cap.native_scale is None            # native passes softmax_scale=None -> 1/sqrt(d_head)
    assert cap.logits_softcap == 18.0
    assert cap.attention_softcap is None
    assert cap.gqa is False and cap.qk_norm is True
    assert cap.sliding_window is False
    assert cap.head_bias is False
    assert cap.tied_embeddings is False        # default "embs;value_embs;head" has no multi-name group
    assert cap.max_context == 32
    assert cap.attn_impl == "sdpa"


def test_capabilities_gptlab_gqa_window_tied_softcap():
    adapter, model = make_gptlab_adapter(
        n_kv_heads=1, window_pattern="SS", window_size=4, softcap=12.0,
        tie_embeddings="embs,head",
    )
    cap = adapter.capabilities
    assert cap.gqa is True
    assert cap.sliding_window is True
    assert model.window_sizes == [(4, 0), (-1, 0)]
    assert cap.logits_softcap == 12.0
    assert cap.tied_embeddings is True         # lm_head.weight IS embeds.weight
    assert model.lm_head.weight is model.embeds.weight


# ---------------------------------------------------------------------- #
# selected-output parity vs native full forward                           #
# ---------------------------------------------------------------------- #

def test_hf_selected_parity_and_trunk_hidden():
    adapter, model = make_hf_adapter()
    ids = _ids(2, 6, adapter.vocab_size)
    select = _select(2, 6, [1, 3, 5])

    ref = model(input_ids=ids)  # logits_to_keep=0 -> full (B,T,V)
    trunk_ref = model.model(input_ids=ids, use_cache=False).last_hidden_state

    out = forward_selected(adapter, ids, select=select)
    # trunk hidden equals native trunk exactly (same native modules, one call)
    hidden = adapter.forward_hidden(ids).hidden
    assert torch.equal(hidden, trunk_ref)
    # selected logits equal native full-forward logits at the same positions
    assert out.logits.shape == (select.shape[0], adapter.vocab_size)
    ref_sel = ref.logits[select[:, 0], select[:, 1]]
    assert torch.allclose(out.logits, ref_sel, atol=1e-6, rtol=1e-6)


def test_gptlab_selected_parity_and_trim_softcap():
    adapter, model = make_gptlab_adapter()  # vocab 100, padded head 128
    assert model.lm_head.weight.shape[0] == 128  # padded
    ids = _ids(2, 6, adapter.vocab_size)
    select = _select(2, 6, [0, 2, 5])

    ref = model(ids, labels=ids)  # labels path: all positions, compute dtype, softcapped, trimmed
    assert ref.logits.shape == (2, 6, 100)

    out = forward_selected(adapter, ids, select=select)
    assert out.logits.shape == (select.shape[0], 100)
    ref_sel = ref.logits[select[:, 0], select[:, 1]]
    assert torch.allclose(out.logits, ref_sel, atol=1e-6, rtol=1e-6)

    # trunk hidden equals native trunk (final norm applied) bitwise on CPU.
    # Reference-side capture: hook on the last block; its output is the
    # post-last-layer hidden, so apply the native final norm to compare.
    captured = []
    handle = model.blocks[-1].register_forward_hook(lambda m, inp, out: captured.append(out[0].detach()))
    try:
        model(ids, labels=ids)
    finally:
        handle.remove()
    final_hidden = model.norm(captured[-1])
    hidden = adapter.forward_hidden(ids).hidden
    assert torch.equal(hidden, final_hidden)

    # generation-path (labels=None) semantics: last position only, fp32 upcast
    gen_ref = model(ids).logits  # (B, 1, V) float32
    last = adapter.head(adapter.forward_hidden(ids).hidden[:, -1, :], upcast=True)
    assert last.dtype == torch.float32
    assert torch.allclose(last, gen_ref[:, 0, :], atol=1e-6)


def test_gptlab_loss_semantics_parity():
    adapter, model = make_gptlab_adapter()
    ids = _ids(2, 6, adapter.vocab_size)
    ref = model(ids, labels=ids)
    hidden = adapter.forward_hidden(ids).hidden
    full_logits = adapter.head(hidden.reshape(-1, hidden.shape[-1])).reshape(2, 6, -1)
    loss = model.loss_fn(full_logits.float(), ids, reduction="mean")
    assert loss.dtype == torch.float32  # native upcasts logits to fp32 before CE
    assert torch.allclose(loss, ref.loss, atol=1e-6)


def test_hf_loss_semantics_parity():
    adapter, model = make_hf_adapter()
    ids = _ids(2, 6, adapter.vocab_size)
    ref = model(input_ids=ids, labels=ids)
    hidden = adapter.forward_hidden(ids).hidden
    full_logits = adapter.head(hidden.reshape(-1, hidden.shape[-1])).reshape(2, 6, -1)
    loss = model.loss_function(logits=full_logits, labels=ids, vocab_size=adapter.vocab_size)
    assert torch.allclose(loss, ref.loss, atol=1e-6)


# ---------------------------------------------------------------------- #
# instrumentation: trunk skips the full head                              #
# ---------------------------------------------------------------------- #

def _head_hook(model):
    calls = []
    handle = model.lm_head.register_forward_hook(lambda m, inp, out: calls.append(tuple(inp[0].shape)))
    return calls, handle


def test_head_not_called_during_trunk_gptlab():
    adapter, model = make_gptlab_adapter()
    ids = _ids(2, 6, adapter.vocab_size)
    select = _select(2, 6, [1, 4])
    calls, handle = _head_hook(model)
    try:
        out = adapter.forward_hidden(ids)
        assert calls == []                       # ZERO full-head calls in the trunk forward
        sel = forward_selected(adapter, ids, select=select)
        assert len(calls) == 1 and calls[0] == (select.shape[0], model.config.d_model)  # selected rows only
        ref = model(ids, labels=ids)            # native full forward: one head call over (B,T,D)
        assert calls[-1] == (2, 6, model.config.d_model)
    finally:
        handle.remove()


def test_head_not_called_during_trunk_hf():
    adapter, model = make_hf_adapter()
    ids = _ids(2, 6, adapter.vocab_size)
    select = _select(2, 6, [2, 5])
    calls, handle = _head_hook(model)
    try:
        adapter.forward_hidden(ids)
        assert calls == []
        forward_selected(adapter, ids, select=select)
        assert len(calls) == 1 and calls[0] == (select.shape[0], 1, 32)
        model(input_ids=ids)
        assert calls[-1] == (2, 6, 32)
    finally:
        handle.remove()


# ---------------------------------------------------------------------- #
# attention substitution: ordinary mode, shapes, scale, restoration      #
# ---------------------------------------------------------------------- #

def test_gptlab_injected_attention_ordinary_parity_and_scale():
    adapter, model = make_gptlab_adapter()
    ids = _ids(2, 6, adapter.vocab_size)
    select = _select(2, 6, [1, 3, 5])
    ref = model(ids, labels=ids).logits[select[:, 0], select[:, 1]]

    orig = [b.attention.flash_attn.flash_attn_func for b in model.blocks]
    metadata = []

    def checked_op(q, k, v, **kwargs):
        assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
        assert q.shape == k.shape == (12, 2, 16)
        assert kwargs["scale"] == pytest.approx(0.25)
        assert kwargs["window"] is None
        metadata.append((kwargs["segments"], kwargs["positions"]))
        return torch_shared_prefix_attn(q, k, v, **kwargs)

    out = forward_selected(adapter, ids, select=select, attention_op=checked_op)
    assert len(metadata) == 2
    assert metadata[0][0] is metadata[1][0] and metadata[0][1] is metadata[1][1]
    assert torch.allclose(out.logits, ref, atol=1e-5, rtol=1e-5)
    # native callables restored after normal exit (identity)
    for block, o in zip(model.blocks, orig):
        assert block.attention.flash_attn.flash_attn_func is o


def test_gptlab_injected_attention_window_and_gqa():
    adapter, model = make_gptlab_adapter(n_kv_heads=1, window_pattern="SS", window_size=3, max_context=16)
    with torch.no_grad():
        for block in model.blocks:
            block.attention.o_proj.weight.normal_(0, 0.1)
        model.lm_head.weight.normal_(0, 0.1)
    ids = _ids(1, 6, adapter.vocab_size, seed=11)
    select = _select(1, 6, [2, 4, 5])
    ref = model(ids, labels=ids).logits[select[:, 0], select[:, 1]]
    op = Mock(wraps=torch_shared_prefix_attn)
    out = forward_selected(adapter, ids, select=select, attention_op=op)
    assert [c.kwargs["window"] for c in op.call_args_list] == [4, None]
    assert all(c.args[0].shape[1] == 2 and c.args[1].shape[1] == 1 for c in op.call_args_list)
    assert torch.allclose(out.logits, ref, atol=1e-5, rtol=1e-5)


def test_gptlab_override_refreshes_implicit_metadata_for_new_row_shape():
    adapter, model = make_gptlab_adapter()
    with torch.no_grad():
        for block in model.blocks:
            block.attention.o_proj.weight.normal_(0, 0.10)
    inputs = [torch.tensor([[1, 2, 3, 4]]), torch.tensor([[1, 2], [3, 4]]),
              torch.tensor([[5, 6], [3, 4]])]
    native = [adapter.forward_hidden(ids).hidden.detach() for ids in inputs]
    metadata = []

    def recording_op(q, k, v, **kwargs):
        metadata.append((kwargs["segments"], kwargs["positions"]))
        return torch_shared_prefix_attn(q, k, v, **kwargs)

    with adapter.attention_override(recording_op):
        actual = [adapter.forward_hidden(ids).hidden.detach() for ids in inputs]
    assert metadata[2][0].tolist() == [[0, 2, 0], [2, 4, 0]]
    assert metadata[2][1].tolist() == [0, 1, 0, 1]
    for i in (0, 2, 4):
        assert metadata[i][0] is metadata[i + 1][0]
        assert metadata[i][1] is metadata[i + 1][1]
    for result, reference in zip(actual, native):
        assert torch.allclose(result, reference, atol=1e-5, rtol=1e-5)
    assert torch.equal(actual[1][1], actual[2][1])


def test_hf_injected_attention_ordinary_parity_and_scale():
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    adapter, model = make_hf_adapter(num_key_value_heads=1)
    ids = _ids(2, 6, adapter.vocab_size)
    select = _select(2, 6, [0, 2, 5])
    ref = model(input_ids=ids).logits[select[:, 0], select[:, 1]]

    assert "sdpa" not in ALL_ATTENTION_FUNCTIONS._local_mapping
    op = Mock(wraps=torch_shared_prefix_attn)
    out = forward_selected(adapter, ids, select=select, attention_op=op)
    assert op.call_count == 2
    for call in op.call_args_list:
        assert call.args[0].shape == (12, 2, 16)
        assert call.args[1].shape == (12, 1, 16)
        assert call.kwargs["scale"] == pytest.approx(model.model.layers[0].self_attn.scaling)
    assert torch.allclose(out.logits, ref, atol=1e-5, rtol=1e-5)
    # registry restored: local mapping empty again
    assert "sdpa" not in ALL_ATTENTION_FUNCTIONS._local_mapping


def test_attention_override_restored_on_exception_gptlab():
    adapter, model = make_gptlab_adapter()
    ids = _ids(1, 5, adapter.vocab_size)
    orig = [block.attention.flash_attn.flash_attn_func for block in model.blocks]
    model.train()  # adapter must restore train state too
    model.blocks[0].eval()
    states = [m.training for m in model.modules()]
    assert model.training

    calls = {"n": 0}

    def boom(q, k, v, **kw):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("injected failure")
        return torch_shared_prefix_attn(q, k, v, **kw)

    with pytest.raises(RuntimeError, match="injected failure"):
        adapter.forward_hidden(ids, attention_op=boom)
    assert calls["n"] == 2
    for block, o in zip(model.blocks, orig):
        assert block.attention.flash_attn.flash_attn_func is o   # original callable restored
    assert model.training is True                                 # train state restored
    assert [m.training for m in model.modules()] == states


def test_attention_override_restored_on_exception_hf():
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    adapter, model = make_hf_adapter()
    ids = _ids(1, 5, adapter.vocab_size)
    model.train()
    model.model.layers[0].eval()
    states = [m.training for m in model.modules()]
    reg = ALL_ATTENTION_FUNCTIONS
    assert "sdpa" not in reg._local_mapping

    def boom(q, k, v, **kw):
        raise RuntimeError("injected failure")

    with pytest.raises(RuntimeError, match="injected failure"):
        adapter.forward_hidden(ids, attention_op=boom)
    assert "sdpa" not in reg._local_mapping      # local registry entry removed
    assert model.training is True
    assert [m.training for m in model.modules()] == states


def test_eval_train_state_restored_normal_exit(monkeypatch):
    adapter, model = make_gptlab_adapter()
    model.train()
    model.blocks[0].eval()
    states = [m.training for m in model.modules()]
    ids = _ids(1, 4, adapter.vocab_size)
    adapter.forward_hidden(ids)
    assert model.training is True
    assert [m.training for m in model.modules()] == states
    adapter.forward_hidden(ids, attention_op=torch_shared_prefix_attn)
    assert model.training is True
    assert [m.training for m in model.modules()] == states
    with monkeypatch.context() as patch:
        def boom(*args, **kwargs):
            raise RuntimeError("native trunk failure")
        patch.setattr(adapter.backend, "trunk", boom)
        with pytest.raises(RuntimeError, match="native trunk failure"):
            adapter.forward_hidden(ids)
        assert [m.training for m in model.modules()] == states
    model.eval()
    adapter.forward_hidden(ids)
    assert model.training is False


# ---------------------------------------------------------------------- #
# packed shared-prefix: branch-local positions through the adapter       #
# ---------------------------------------------------------------------- #

def _packed_case(vocab, seed=5):
    g = torch.Generator().manual_seed(seed)
    prefix = torch.randint(0, vocab, (5,), generator=g)
    b1 = torch.randint(0, vocab, (4,), generator=g)
    b2 = torch.randint(0, vocab, (3,), generator=g)
    packed = torch.cat([prefix, b1, b2])                      # T = 12
    segments = torch.tensor([[0, 5, 5], [5, 9, 5], [9, 12, 5]], dtype=torch.int32)
    positions = torch.cat([torch.arange(5), torch.arange(5, 9), torch.arange(5, 8)]).unsqueeze(0)
    return prefix, b1, b2, packed, segments, positions


def test_hf_packed_rejects_missing_rotary_module():
    from flash_core_eval import FlashCoreEval

    model, tok = make_hf_model()
    model.model.rotary_emb = None
    with pytest.raises(UnsupportedModelError, match="rotary_emb"):
        FlashCoreEval(ModelAdapter(model, tok, attention="standard", project="head"), batch_size=4).prepare_eval(strategy="packed")


@pytest.mark.parametrize("backend", ["hf", "gptlab"])
def test_packed_rope_bypass_fails_and_restores_hooks(backend):
    adapter, model = make_hf_adapter() if backend == "hf" else make_gptlab_adapter()
    _, _, _, packed, segments, positions = _packed_case(adapter.vocab_size)
    if backend == "hf":
        target, key = model.model, "position_ids"
    else:
        target, key = model.blocks[-1].attention, "rope_cache"

    def substitute(module, args, kwargs):
        kwargs[key] = kwargs[key].roll(1, dims=-1)

    def forward():
        return adapter.forward_hidden(packed[None], positions=positions, segments=segments,
                                      attention_op=torch_shared_prefix_attn)

    hooks = [(dict(m._forward_hooks), dict(m._forward_pre_hooks)) for m in model.modules()]
    # An ordinary call with explicit positions must not consume the packed check.
    adapter.forward_hidden(packed[None], positions=torch.arange(packed.numel())[None],
                           attention_op=torch_shared_prefix_attn)
    with target.register_forward_pre_hook(substitute, with_kwargs=True):
        with pytest.raises(UnsupportedModelError, match="RoPE"):
            forward()
    assert hooks == [(dict(m._forward_hooks), dict(m._forward_pre_hooks)) for m in model.modules()]
    forward()


def test_gptlab_rejects_packed_attention_bypass(monkeypatch):
    adapter, model = make_gptlab_adapter()
    _, _, _, packed, segments, positions = _packed_case(adapter.vocab_size)
    attn = model.blocks[-1].attention
    original = attn.flash_attn.flash_attn_func
    with monkeypatch.context() as patch:
        patch.setattr(attn, "forward", lambda x, **kw: (x, None))
        with pytest.raises(UnsupportedModelError, match="intercept"):
            adapter.forward_hidden(packed[None], positions=positions, segments=segments,
                                   attention_op=torch_shared_prefix_attn)
    assert attn.flash_attn.flash_attn_func is original


def test_gptlab_packed_positions_parity():
    adapter, model = make_gptlab_adapter()
    vocab = adapter.vocab_size
    prefix, b1, b2, packed, segments, positions = _packed_case(vocab)
    T = packed.numel()

    # selected packed positions: all branch tokens (predictors of scored spans)
    sel_cols = torch.cat([torch.arange(5, 9), torch.arange(9, T)])
    select = torch.stack([torch.zeros_like(sel_cols), sel_cols], dim=1)

    out = forward_selected(
        adapter, packed.unsqueeze(0), select=select,
        positions=positions, segments=segments,
        attention_op=torch_shared_prefix_attn,
    )

    # native reference: each branch as its own full row (prefix + branch), arange positions
    ref1 = model(torch.cat([prefix, b1]).unsqueeze(0), labels=torch.cat([prefix, b1]).unsqueeze(0)).logits[0, 5:]
    ref2 = model(torch.cat([prefix, b2]).unsqueeze(0), labels=torch.cat([prefix, b2]).unsqueeze(0)).logits[0, 5:]
    ref = torch.cat([ref1, ref2], dim=0)
    assert torch.allclose(out.logits, ref, atol=1e-5, rtol=1e-5)

    # prefix states also match the native rows (shared prefix computed once)
    sel_pre = torch.stack([torch.zeros(5, dtype=torch.long), torch.arange(5)], dim=1)
    out_pre = forward_selected(
        adapter, packed.unsqueeze(0), select=sel_pre,
        positions=positions, segments=segments,
        attention_op=torch_shared_prefix_attn,
    )
    ref_pre = model(torch.cat([prefix, b1]).unsqueeze(0),
                    labels=torch.cat([prefix, b1]).unsqueeze(0)).logits[0, :5]
    assert torch.allclose(out_pre.logits, ref_pre, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("implementation", ["sdpa", "eager"])
def test_hf_packed_positions_parity(implementation):
    if implementation == "eager":
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        if not hasattr(ALL_ATTENTION_FUNCTIONS, "get_interface"):
            pytest.skip("native eager bypasses the substitution registry")
    model, tok = make_hf_model()
    model.config._attn_implementation = implementation
    adapter = ModelAdapter(model, tok, attention="standard", project="head")
    vocab = adapter.vocab_size
    prefix, b1, b2, packed, segments, positions = _packed_case(vocab)
    T = packed.numel()
    sel_cols = torch.cat([torch.arange(5, 9), torch.arange(9, T)])
    select = torch.stack([torch.zeros_like(sel_cols), sel_cols], dim=1)

    out = forward_selected(
        adapter, packed.unsqueeze(0), select=select,
        positions=positions, segments=segments,
        attention_op=torch_shared_prefix_attn,
    )
    ref1 = model(input_ids=torch.cat([prefix, b1]).unsqueeze(0)).logits[0, 5:]
    ref2 = model(input_ids=torch.cat([prefix, b2]).unsqueeze(0)).logits[0, 5:]
    ref = torch.cat([ref1, ref2], dim=0)
    assert torch.allclose(out.logits, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("implementation", ["sdpa", "eager"])
def test_hf_injected_path_avoids_native_dense_mask_and_restores_state(monkeypatch, implementation):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as attention

    if implementation == "eager" and not hasattr(attention, "get_interface"):
        pytest.skip("native eager bypasses the substitution registry")
    masks = getattr(pytest.importorskip("transformers.masking_utils"), "ALL_MASK_ATTENTION_FUNCTIONS", None)
    if masks is None:
        pytest.skip("Transformers mask registry unavailable")
    model, tok = make_hf_model()
    model.config._attn_implementation = implementation
    adapter = ModelAdapter(model, tok, attention="standard", project="head")
    _, _, _, packed, segments, positions = _packed_case(adapter.vocab_size)
    native_mask = masks[implementation]
    allocated = []

    def mask_spy(**kwargs):
        mask = native_mask(**kwargs)
        allocated.append(None if mask is None else tuple(mask.shape))
        return mask

    monkeypatch.setitem(masks._local_mapping, implementation, mask_spy)
    before_masks, before_attention = dict(masks._local_mapping), dict(attention._local_mapping)
    before_hooks = dict(model.model._forward_hooks)
    adapter.forward_hidden(packed.unsqueeze(0), positions=positions, segments=segments,
                           attention_op=torch_shared_prefix_attn)
    assert allocated == []
    assert dict(masks._local_mapping) == before_masks
    assert dict(attention._local_mapping) == before_attention
    assert dict(model.model._forward_hooks) == before_hooks
    assert model.config._attn_implementation == implementation

    def boom(*args, **kwargs):
        raise RuntimeError("injected attention failure")

    with pytest.raises(RuntimeError, match="injected attention failure"):
        adapter.forward_hidden(packed.unsqueeze(0), positions=positions, segments=segments,
                               attention_op=boom)
    assert allocated == []
    assert dict(masks._local_mapping) == before_masks
    assert dict(attention._local_mapping) == before_attention
    assert dict(model.model._forward_hooks) == before_hooks
    assert model.config._attn_implementation == implementation
    model(packed.unsqueeze(0), position_ids=positions, use_cache=False)
    assert allocated == [(1, 1, packed.numel(), packed.numel())]


@pytest.mark.parametrize("bypassed_layers", [(0,), (0, 1)])
def test_hf_rejects_registry_bypass_before_returning_packed_states(monkeypatch, bypassed_layers):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as attention

    masks = getattr(pytest.importorskip("transformers.masking_utils"), "ALL_MASK_ATTENTION_FUNCTIONS", None)
    if masks is None or not hasattr(attention, "get_interface"):
        pytest.skip("Transformers registry-based eager attention unavailable")
    model, tok = make_hf_model()
    model.config._attn_implementation = "eager"
    adapter = ModelAdapter(model, tok, attention="standard", project="head")
    before_attention, before_masks = dict(attention._local_mapping), dict(masks._local_mapping)
    before_hooks = dict(model.model._forward_hooks)
    for i in bypassed_layers:
        native_forward = model.model.layers[i].self_attn.forward

        def bypass(*args, _forward=native_forward, **kwargs):
            with monkeypatch.context() as patch:
                patch.setattr(attention, "get_interface", lambda key, default: default)
                return _forward(*args, **kwargs)

        monkeypatch.setattr(model.model.layers[i].self_attn, "forward", bypass)
    _, _, _, packed, segments, positions = _packed_case(adapter.vocab_size)
    with pytest.raises(UnsupportedModelError, match="intercept"):
        adapter.forward_hidden(packed.unsqueeze(0), positions=positions, segments=segments,
                               attention_op=torch_shared_prefix_attn)
    assert dict(attention._local_mapping) == before_attention
    assert dict(masks._local_mapping) == before_masks
    assert dict(model.model._forward_hooks) == before_hooks
    assert model.config._attn_implementation == "eager"


# ---------------------------------------------------------------------- #
# dtype / autocast                                                         #
# ---------------------------------------------------------------------- #

def test_gptlab_autocast_bf16_dtype_parity():
    adapter, model = make_gptlab_adapter()
    assert adapter.compute_dtype == torch.float32
    ids = _ids(2, 6, adapter.vocab_size)
    select = _select(2, 6, [1, 4])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert adapter.compute_dtype == torch.bfloat16
        ref = model(ids, labels=ids)  # labels path keeps autocast compute dtype
        assert ref.logits.dtype == torch.bfloat16
        out = forward_selected(adapter, ids, select=select)
        assert out.hidden.dtype == torch.bfloat16
        assert out.logits.dtype == torch.bfloat16   # projection compute dtype follows autocast, not weight storage
        ref_sel = ref.logits[select[:, 0], select[:, 1]]
        assert torch.allclose(out.logits.float(), ref_sel.float(), atol=5e-2, rtol=2e-2)
        # loss semantics: fp32 upcast inside, same call as native _forward
        hidden = adapter.forward_hidden(ids).hidden
        full = adapter.head(hidden.reshape(-1, hidden.shape[-1])).reshape(2, 6, -1)
        loss = model.loss_fn(full.float(), ids, reduction="mean")
        assert loss.dtype == torch.float32
        assert abs(float(loss.detach()) - float(ref.loss.detach())) < 0.2  # bf16 head GEMM row-block difference only


def test_hf_autocast_bf16_dtype_parity():
    adapter, model = make_hf_adapter()
    assert adapter.compute_dtype == torch.float32
    ids = _ids(2, 6, adapter.vocab_size)
    select = _select(2, 6, [2, 5])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert adapter.compute_dtype == torch.bfloat16
        ref = model(input_ids=ids)
        assert ref.logits.dtype == torch.bfloat16
        out = forward_selected(adapter, ids, select=select)
        assert out.logits.dtype == torch.bfloat16
        ref_sel = ref.logits[select[:, 0], select[:, 1]]
        assert torch.allclose(out.logits.float(), ref_sel.float(), atol=5e-2, rtol=2e-2)


# ---------------------------------------------------------------------- #
# rejection of unsupported semantics BEFORE forward + capacity            #
# ---------------------------------------------------------------------- #

def test_reject_gptlab_absolute_positions():
    with pytest.raises(UnsupportedModelError, match="positional_encoding"):
        make_gptlab_adapter(positional_encoding="positional")


def test_reject_gptlab_rope_type_variants():
    with pytest.raises(UnsupportedModelError, match="rope_type"):
        make_gptlab_adapter(rope_params={"rope_type": "yarn", "factor": 8.0})
    with pytest.raises(UnsupportedModelError, match="rope_type"):
        make_gptlab_adapter(rope_params={"type": "dynamic", "factor": 8.0})  # legacy "type" key handled


def test_reject_hf_dynamic_rope():
    model, tok = make_hf_model(rope_parameters={"rope_type": "dynamic", "factor": 8.0})
    with pytest.raises(UnsupportedModelError, match="rope_type"):
        ModelAdapter(model, tok, attention="standard", project="head")


def test_legacy_rope_and_native_flash_checks():
    from types import SimpleNamespace
    from flash_core_eval.model import HFBackend

    for kind in ("dynamic", "yarn", "longrope"):
        cfg = SimpleNamespace(rope_scaling={"type": kind})
        with pytest.raises(UnsupportedModelError, match="rope_type"):
            HFBackend(attention="standard", project="head").validate(SimpleNamespace(config=cfg))
    model, tok = make_hf_model()
    for impl in ("flash_attention_3", "flash_attention_4"):
        model.config._attn_implementation = impl
        with pytest.raises(UnsupportedModelError, match="BF16 CUDA"):
            ModelAdapter(model, tok, attention="standard", project="head")


@pytest.mark.parametrize("argument", [
    {"attention_mask": torch.ones(1, 1, 2, 2, dtype=torch.bool)},
    {"position_bias": torch.arange(2).float()[None, None, None]},
    {"is_causal": False}, {"sliding_window": 2}, {"s_aux": torch.ones(2)},
])
def test_hf_rejects_unrepresentable_substitution(argument):
    adapter, model = make_hf_adapter()
    module = model.model.layers[0].self_attn

    def change(_, args, kwargs):
        return args, {**kwargs, **argument}

    with module.register_forward_pre_hook(change, with_kwargs=True), pytest.raises(UnsupportedModelError):
        adapter.forward_hidden(torch.tensor([[1, 2]]), attention_op=torch_shared_prefix_attn)


def test_hf_exclusive_override_and_partial_install(monkeypatch):
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS as masks
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as attention

    adapter, model = make_hf_adapter()
    other, _ = make_hf_model()
    ids = torch.tensor([[1, 2]])
    native = other(ids).logits
    model.train()
    model.model.layers[0].eval()
    monkeypatch.setitem(masks._local_mapping, "sdpa", masks["sdpa"])

    def state():
        return (dict(masks._local_mapping), dict(attention._local_mapping),
                dict(model.model._forward_hooks), [m.training for m in model.modules()])

    before = state()
    install = type(masks).__setitem__

    def fail(registry, key, value):
        install(registry, key, value)
        raise RuntimeError("mask install failed")

    with monkeypatch.context() as patch:
        patch.setattr(type(masks), "__setitem__", fail)
        with pytest.raises(RuntimeError, match="mask install"):
            adapter.forward_hidden(ids, attention_op=torch_shared_prefix_attn)
    assert state() == before
    with adapter.attention_override(torch_shared_prefix_attn):
        with pytest.raises(UnsupportedModelError, match="exclusive|intercept"):
            other(ids)
        with pytest.raises(UnsupportedModelError, match="nested"):
            adapter.forward_hidden(ids, attention_op=torch_shared_prefix_attn)
        adapter.forward_hidden(ids)
    assert state() == before
    torch.testing.assert_close(other(ids).logits, native)


def test_reject_packed_width_over_capacity():
    adapter, model = make_gptlab_adapter()  # max_context = 32
    ids = _ids(1, 40, adapter.vocab_size)    # physical width 40 > 32
    with pytest.raises(UnsupportedModelError, match="capacity"):
        adapter.forward_hidden(ids)
    # logical position reuse does not lift the physical width limit
    positions = torch.zeros(1, 40, dtype=torch.long)
    with pytest.raises(UnsupportedModelError, match="capacity"):
        adapter.forward_hidden(ids, positions=positions)


def test_reject_positions_out_of_range():
    adapter, _ = make_gptlab_adapter()
    ids = _ids(1, 6, adapter.vocab_size)
    bad = torch.full((1, 6), 40, dtype=torch.long)  # >= max_context
    with pytest.raises(UnsupportedModelError, match="positions"):
        adapter.forward_hidden(ids, positions=bad)


def test_reject_bad_segments_and_select():
    adapter, _ = make_gptlab_adapter()
    ids = _ids(1, 6, adapter.vocab_size)
    bad_seg = torch.tensor([[0, 9, 0]], dtype=torch.int32)  # end > T
    with pytest.raises(ValueError, match="segments"):
        adapter.forward_hidden(ids, segments=bad_seg)
    with pytest.raises(ValueError, match="select"):
        forward_selected(adapter, ids, select=torch.tensor([[0, 6]]))


def test_non_hf_model_requires_explicit_backend():
    class Toy(torch.nn.Module):
        pass
    with pytest.raises(UnsupportedModelError, match="backend"):
        ModelAdapter(Toy(), DummyTokenizer(8))
    assert hf_backend.__name__ == "hf_backend"


# ---------------------------------------------------------------------- #
# I1 — attention backend dispatch (flash_core_eval.attention) + Metal op       #
# ---------------------------------------------------------------------- #

_MPS = torch.backends.mps.is_available()


def _packed_case_c3(vocab, seed=5):
    """The C3 root is independent; keep the same branches and local positions."""
    case = _packed_case(vocab, seed)
    case[4][0, 2] = 0
    return case


def test_attention_backend_dispatch_and_rejections():
    # known names resolve; unknown names are rejected
    assert get_attention_backend("torch").name == "torch"
    assert callable(get_attention_backend("torch").op_for_batch(
        segments=None, positions=None, n_rows=2, row_width=3))
    assert get_attention_backend("native").op_for_batch(
        segments=None, positions=None, n_rows=2, row_width=3) is None
    with pytest.raises(ValueError, match="unknown attention_backend"):
        get_attention_backend("flash-attn-2")
    # metal on non-MPS hardware is rejected (no silent fallback)
    with pytest.raises(UnsupportedBackendError, match="MPS"):
        get_attention_backend("metal", device="cpu")
    if _MPS:
        with pytest.raises(UnsupportedBackendError, match="dtype"):
            get_attention_backend("metal", device="mps", dtype=torch.float64)


def test_metal_load_error_surfaces_without_toolchain_env(monkeypatch):
    if not _MPS:
        pytest.skip("MPS not available on this host")
    for var in ("CORE_EVAL_METAL_DEV_JIT", "CORE_EVAL_METAL_METALLIB", "CORE_EVAL_LOCAL_KERNELS"):
        monkeypatch.delenv(var, raising=False)
    # strict: the original binding load error is surfaced (chained), not swallowed
    with pytest.raises(UnsupportedBackendError, match="load/exec probe") as ei:
        get_attention_backend("metal", device="mps", allow_metal_jit=False)
    assert ei.value.__cause__ is not None
    assert "no Metal shader library" in str(ei.value.__cause__)


def test_hf_metal_packed_injected_mps_if_available():
    """I1: the K4a Metal op substituted into the HF native forward on a packed
    batch (original contiguous unique Q/K/V) matches independent native
    teacher-forced rows with registry + train state restored."""
    if not _MPS:
        pytest.skip("MPS not available on this host")
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    adapter, model = make_hf_adapter()
    model.to("mps")
    vocab = adapter.vocab_size
    prefix, b1, b2, packed, segments, positions = _packed_case_c3(vocab)
    T = packed.numel()
    sel_cols = torch.arange(5, T)  # all branch tokens
    select = torch.stack([torch.zeros_like(sel_cols), sel_cols], dim=1)

    backend = get_attention_backend("metal", device="mps", allow_metal_jit=True, dtype=torch.float32)
    op = backend.op_for_batch(
        segments=segments, positions=positions.reshape(-1), n_rows=1, row_width=T, device="mps"
    )
    # native reference (eval mode): each branch as its own full row (prefix + branch)
    ref1 = model(input_ids=torch.cat([prefix, b1]).unsqueeze(0).to("mps")).logits[0, 5:]
    ref2 = model(input_ids=torch.cat([prefix, b2]).unsqueeze(0).to("mps")).logits[0, 5:]
    ref = torch.cat([ref1, ref2], dim=0)
    model.train()  # adapter must restore the train state on exit
    out = forward_selected(
        adapter, packed.unsqueeze(0), select=select,
        positions=positions, segments=segments, attention_op=op,
    )
    max_d = (out.logits - ref).abs().max().item()
    assert max_d < 1e-4, f"metal packed vs native rows max logit diff {max_d}"

    # registry + train state restored on normal exit
    assert "sdpa" not in ALL_ATTENTION_FUNCTIONS._local_mapping
    assert model.training is True


def test_metal_packed_sibling_isolation_mps_if_available():
    """I1: perturbing one sibling branch must not change another branch's (or
    the shared prefix's) selected states through the Metal packed path."""
    if not _MPS:
        pytest.skip("MPS not available on this host")
    adapter, model = make_hf_adapter()
    model.to("mps")
    vocab = adapter.vocab_size
    prefix, b1, b2, packed, segments, positions = _packed_case_c3(vocab)
    T = packed.numel()
    g = torch.Generator().manual_seed(99)
    b2p = torch.randint(0, vocab, b2.shape, generator=g)  # perturbed sibling
    packed_p = torch.cat([prefix, b1, b2p])
    sel_cols = torch.arange(0, T)  # all positions: rows 0..4 prefix, 5..8 b1, 9..11 b2
    select = torch.stack([torch.zeros_like(sel_cols), sel_cols], dim=1)

    backend = get_attention_backend("metal", device="mps", allow_metal_jit=True)
    op = backend.op_for_batch(
        segments=segments, positions=positions.reshape(-1), n_rows=1, row_width=T, device="mps"
    )
    out1 = forward_selected(adapter, packed.unsqueeze(0), select=select,
                                    positions=positions, segments=segments, attention_op=op)
    out2 = forward_selected(adapter, packed_p.unsqueeze(0), select=select,
                                    positions=positions, segments=segments, attention_op=op)
    # prefix (rows 0..4) and sibling b1 (rows 5..8) states must be unchanged
    d = (out1.logits[:9] - out2.logits[:9]).abs().max().item()
    assert d <= 1e-7, f"sibling perturbation leaked into prefix/b1: max diff {d}"
    d_b2 = (out1.logits[9:] - out2.logits[9:]).abs().max().item()  # b2 rows: must differ
    assert d_b2 > 0.0, "perturbed sibling states should change"
    print(f"metal sibling isolation: prefix+b1 states unchanged under sibling perturbation "
          f"(max diff {d:.2e}); perturbed branch changed (max diff {d_b2:.2e})")


def test_metal_override_restored_on_exception_hf_mps_if_available(monkeypatch):
    """I1: an exec error inside the Metal op propagates unchanged and the
    native attention registry + train state are restored (exceptional exit)."""
    if not _MPS:
        pytest.skip("MPS not available on this host")
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    adapter, model = make_hf_adapter()
    model.to("mps")
    vocab = adapter.vocab_size
    prefix, b1, b2, packed, segments, positions = _packed_case_c3(vocab)
    T = packed.numel()
    backend = get_attention_backend("metal", device="mps", allow_metal_jit=True)
    op = backend.op_for_batch(
        segments=segments, positions=positions.reshape(-1), n_rows=1, row_width=T, device="mps"
    )
    calls = {"n": 0}
    real = backend.module.shared_prefix_attn

    def boom(*a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("injected metal exec failure")
        return real(*a, **k)

    monkeypatch.setattr(backend.module, "shared_prefix_attn", boom)
    model.train()
    with pytest.raises(RuntimeError, match="injected metal exec failure"):
        adapter.forward_hidden(packed.unsqueeze(0), positions=positions, segments=segments,
                               attention_op=op)
    assert calls["n"] == 2  # the error surfaced from the 2nd layer call, unaltered
    assert "sdpa" not in ALL_ATTENTION_FUNCTIONS._local_mapping  # registry restored
    assert model.training is True                                 # train state restored


# FA4 dispatch stubs prove wiring only.

import types  # noqa: E402  (scoped to the FA4 dispatch tests below)


def test_fa4_backend_names_accepted_and_strict_on_non_cuda():
    """CPU routing: the fa4 names are accepted by the dispatch (no longer
    "unknown"), and on every non-CUDA device they raise the strict
    UnsupportedBackendError with the ORIGINAL device error chained — exactly
    like the metal arm off-MPS.  Unknown names are still rejected."""
    from flash_core_eval import attention as attn_mod

    assert "fa4-mask" in attn_mod.ATTENTION_BACKENDS
    assert "fa4-sparse" in attn_mod.ATTENTION_BACKENDS
    with pytest.raises(ValueError, match="unknown attention_backend"):
        get_attention_backend("fa4", device="cpu")
    with pytest.raises(ValueError, match="unknown attention_backend"):
        get_attention_backend("flash-attn-4", device="cpu")
    # every non-CUDA device choice on this host: strict, chained, never faked
    devices = ["cpu", "mps"] + ([] if torch.cuda.is_available() else ["cuda"])
    for name in ("fa4-mask", "fa4-sparse"):
        for dev in devices:
            with pytest.raises(UnsupportedBackendError, match="CUDA SM90") as ei:
                get_attention_backend(name, device=dev)
            assert ei.value.__cause__ is not None
            assert isinstance(ei.value.__cause__, RuntimeError)
            assert "CUDA" in str(ei.value.__cause__)


def test_fa4_loading_follows_k5_contract_only(monkeypatch):
    """Loading paths (device gate stubbed to isolate the loader on this CPU
    host): in-repo glue importable but pinned FA4 DSL missing -> strict chained
    error; glue not importable -> strict chained error; CORE_EVAL_LOCAL_KERNELS
    -> official kernels loader only, any failure strict + chained; an artifact
    that loads but does not export the fa4 entry -> strict + chained."""
    import sys

    from flash_core_eval import attention as attn_mod

    monkeypatch.setattr(attn_mod, "_fa4_device_gate", lambda dev: None)  # isolate the loader
    monkeypatch.delenv("CORE_EVAL_LOCAL_KERNELS", raising=False)

    def missing_dsl():
        raise ImportError("pinned DSL unavailable")

    branch, sparse = attn_mod._import_fa4_glue()
    monkeypatch.setattr(branch, "fa4_available", lambda: False)
    monkeypatch.setattr(branch, "_load_fa4_flash_attn_func", missing_dsl)
    # (a) explicitly unavailable DSL raises regardless of installed packages.
    with pytest.raises(UnsupportedBackendError, match="pinned FA4 DSL") as ei:
        attn_mod.FA4AttentionBackend("fa4-mask", device="cpu")
    assert ei.value.__cause__ is not None  # original flash_attn import error chained

    # (b) glue not importable -> strict, original ImportError chained
    def _no_glue():
        raise ImportError("no fa4 glue in this checkout")

    monkeypatch.setattr(attn_mod, "_import_fa4_glue", _no_glue)
    with pytest.raises(UnsupportedBackendError, match="not importable") as ei2:
        attn_mod.FA4AttentionBackend("fa4-sparse", device="cpu")
    assert isinstance(ei2.value.__cause__, ImportError)

    # (c) CORE_EVAL_LOCAL_KERNELS set -> ONLY the official kernels loader is
    # used; a bogus path fails strict + chained (kernels pkg missing the loader
    # OR get_local_kernel failing — both surface the original error)
    monkeypatch.setenv("CORE_EVAL_LOCAL_KERNELS", "/nonexistent/built-fa4-noarch-artifact")
    with pytest.raises(UnsupportedBackendError, match="CORE_EVAL_LOCAL_KERNELS") as ei3:
        attn_mod.FA4AttentionBackend("fa4-mask", device="cpu")
    assert ei3.value.__cause__ is not None

    # (d) artifact loads via a stubbed official loader but does not export the
    # merged fa4 glue entry -> strict + chained AttributeError
    fake_kernels = types.ModuleType("kernels")
    fake_kernels.get_local_kernel = lambda path: types.SimpleNamespace()  # no fa4 entry exported
    monkeypatch.setitem(sys.modules, "kernels", fake_kernels)
    with pytest.raises(UnsupportedBackendError, match="does not export") as ei4:
        attn_mod.FA4AttentionBackend("fa4-sparse", device="cpu")
    assert isinstance(ei4.value.__cause__, AttributeError)

    # (e) dtype gate (FA4 CuTe is bf16/fp16 only), device gate still stubbed
    monkeypatch.delenv("CORE_EVAL_LOCAL_KERNELS", raising=False)
    monkeypatch.setattr(
        attn_mod, "_import_fa4_glue",
        lambda: (
            types.SimpleNamespace(fa4_available=lambda: True, build_metadata=lambda *a, **k: None,
                                  shared_prefix_attn_fa4=lambda *a, **k: None),
            types.SimpleNamespace(shared_prefix_attn_fa4_sparse=lambda *a, **k: None),
        ),
    )
    with pytest.raises(UnsupportedBackendError, match="dtype"):
        attn_mod.FA4AttentionBackend("fa4-mask", device="cpu", dtype=torch.float32)


def test_fa4_backends_select_glue_and_wire_the_c5_op(monkeypatch):
    """Dispatch selects the in-repo fa4 glue only when importable (+CUDA gate);
    here the device gate/DSL check are stubbed and the ENTRY is a *capturing
    fake* (it only records the call — NOT a kernel-execution claim; no CUDA on
    this host).  Verifies the MetalAttentionBackend structure reused by the
    FA4 arms: compact metadata built+transferred ONCE per batch, native
    scale/softcap/window passed through to the entry, original contiguous Q/K/V
    forwarded."""
    from flash_core_eval import attention as attn_mod

    calls = []
    sparse_builds = {"n": 0}

    class FakeMaskMD:
        def __init__(self, segments, positions, device=None):
            self.segments, self.positions, self.device = segments, positions, device

    class FakeSparseMD:
        def __init__(self, head_dim, window):
            self.head_dim, self.window = head_dim, window

        def to(self, device):
            self.device = device
            return self

    def fake_build_metadata(segments, positions, *, device=None):
        return FakeMaskMD(segments, positions, device)

    def fake_get_sparse(segments, positions, *, head_dim, window=None):
        sparse_builds["n"] += 1
        return FakeSparseMD(head_dim, window)

    def make_entry(tag):
        def entry(q, k, v, *, segments, positions, scale=None, softcap=None, window=None, **kw):
            calls.append({
                "tag": tag, "q": q, "k": k, "v": v, "segments": segments, "positions": positions,
                "scale": scale, "softcap": softcap, "window": window, **kw,
            })
            return q.clone()  # stand-in output; shape/order contract only
        return entry

    fake_branch = types.SimpleNamespace(
        fa4_available=lambda: True,
        build_metadata=fake_build_metadata,
        FA4_VERSION="v",
        shared_prefix_attn_fa4=make_entry("fa4-mask"),
    )
    fake_sparse = types.SimpleNamespace(
        get_sparse_metadata=fake_get_sparse,
        shared_prefix_attn_fa4_sparse=make_entry("fa4-sparse"),
    )
    monkeypatch.setattr(attn_mod, "_fa4_device_gate", lambda dev: None)
    monkeypatch.setattr(attn_mod, "_import_fa4_glue", lambda: (fake_branch, fake_sparse))
    monkeypatch.delenv("CORE_EVAL_LOCAL_KERNELS", raising=False)

    for name in ("fa4-mask", "fa4-sparse"):
        backend = get_attention_backend(name, device="cpu", dtype=torch.bfloat16)
        assert backend.name == name
        assert backend.impl.startswith("in-repo-fa4-glue")
        prefix, b1, b2, packed, segments, positions = _packed_case_c3(32)
        T = packed.numel()
        op = backend.op_for_batch(
            segments=segments, positions=positions.reshape(-1), n_rows=1, row_width=T, device="cpu"
        )
        g = torch.Generator().manual_seed(7)
        q = torch.randn(T, 2, 16, generator=g, dtype=torch.bfloat16)
        k = torch.randn(T, 2, 16, generator=g, dtype=torch.bfloat16)
        v = torch.randn(T, 2, 16, generator=g, dtype=torch.bfloat16)
        # two "layer" calls on the SAME batch op (metadata reused, not rebuilt)
        out1 = op(q, k, v, segments=segments, positions=positions.reshape(-1),
                  scale=0.25, softcap=30.0, window=8)
        out2 = op(q, k, v, segments=segments, positions=positions.reshape(-1), scale=0.25, window=8)
        assert out1.shape == q.shape and out2.shape == q.shape

        c = calls[-2]  # first layer call: native params passed through untouched
        assert c["tag"] == name
        assert c["q"] is q and c["k"] is k and c["v"] is v  # original contiguous Q/K/V
        assert torch.equal(c["segments"].to(torch.long), segments.to(torch.long))
        assert torch.equal(c["positions"].reshape(-1).to(torch.long), positions.reshape(-1).to(torch.long))
        assert c["scale"] == 0.25 and c["softcap"] == 30.0 and c["window"] == 8
        if name == "fa4-mask":
            assert isinstance(c["metadata"], FakeMaskMD) and "sparse_metadata" not in c
        else:
            assert isinstance(c["mask_metadata"], FakeMaskMD)
            assert isinstance(c["sparse_metadata"], FakeSparseMD)
            assert c["sparse_metadata"].head_dim == 16 and c["sparse_metadata"].window == 8
    # sparse tile metadata built once per (head_dim, window) across layer calls:
    # 2 layer calls for fa4-sparse -> exactly 1 build
    assert sparse_builds["n"] == 1

    # per-call metadata consistency guard (host-side), like the metal op
    backend = get_attention_backend("fa4-mask", device="cpu", dtype=torch.bfloat16)
    _, _, _, _, segments, positions = _packed_case_c3(32)
    T = int(segments[-1, 1])
    op = backend.op_for_batch(segments=segments, positions=positions.reshape(-1),
                              n_rows=1, row_width=T, device="cpu")
    bad_seg = segments.clone(); bad_seg[0, 1] = 4
    with pytest.raises(ValueError, match="segments differ"):
        op(torch.randn(T, 2, 16, dtype=torch.bfloat16), torch.randn(T, 2, 16, dtype=torch.bfloat16),
           torch.randn(T, 2, 16, dtype=torch.bfloat16),
           segments=bad_seg, positions=positions.reshape(-1), scale=0.25)


def test_fa4_nested_artifact_dispatch(monkeypatch):
    import sys
    import flash_core_eval.attention as attention

    calls = []
    def entry(q, k, v, **kwargs):
        calls.append(kwargs)
        return q

    artifact = types.SimpleNamespace(shared_prefix_attn_fa4=None,
                                     fa4=types.SimpleNamespace(shared_prefix_attn_fa4=entry))
    monkeypatch.setattr(attention, "_fa4_device_gate", lambda device: None)
    fake_kernels = types.ModuleType("kernels")
    def load(path):
        assert path == Path("/artifact")
        return artifact
    fake_kernels.get_local_kernel = load
    monkeypatch.setitem(sys.modules, "kernels", fake_kernels)
    monkeypatch.setenv("CORE_EVAL_LOCAL_KERNELS", "/artifact")
    backend = attention.FA4AttentionBackend("fa4-mask", device="cpu", dtype=torch.bfloat16)
    op = backend.op_for_batch(segments=None, positions=None, n_rows=1, row_width=2)
    q = torch.zeros(2, 1, 8, dtype=torch.bfloat16)
    assert op(q, q, q, segments=None, positions=None, scale=1.0) is q
    assert len(calls) == 1


def test_hf_native_eager_bypass_rejected_and_restored():
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as attention

    if hasattr(attention, "get_interface"):
        pytest.skip("registry-dispatched eager is covered by parity tests")
    model, tok = make_hf_model()
    model.config._attn_implementation = "eager"
    adapter = ModelAdapter(model, tok, attention="standard", project="head")
    ids = torch.tensor([[1, 2, 3, 4]])
    native = adapter.forward_hidden(ids).hidden
    mapping = dict(attention._local_mapping)
    hooks = dict(model.model._forward_hooks)
    with pytest.raises(UnsupportedModelError, match="intercept"):
        adapter.forward_hidden(ids, attention_op=torch_shared_prefix_attn)
    assert dict(attention._local_mapping) == mapping
    assert dict(model.model._forward_hooks) == hooks
    assert model.config._attn_implementation == "eager"
    assert torch.equal(adapter.forward_hidden(ids).hidden, native)
