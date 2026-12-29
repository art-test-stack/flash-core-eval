"""CPU checks against TorchTitan's native dense decoders, with no downloaded weights."""
from dataclasses import replace

import pytest
import torch

from flash_core_eval import FlashCoreEval, load_prepared
from flash_core_eval.attention import shared_prefix_attn
from flash_core_eval.data import _encode_batch, get_bos_token_id, get_eos_token_id
from flash_core_eval.integrations import torchtitan
from flash_core_eval.model import ModelGeometry, UnsupportedModelError
from scoring_reference import forward_selected
from test_data import TINY_TASKS, TinyTokenizer, make_artifact, tiny_rows

pytest.importorskip("torchtitan", minversion="0.5.0")
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.llama3 import flavors as llama3
from torchtitan.models.qwen3 import flavors as qwen3


def tiny(family, backend):
    cfg = family.MODEL_FLAVORS["debugmodel"][0](
        attn_backend=backend, seq_len=64, parallelism=ParallelismConfig())
    build = llama3._build_llama3_layers if family is llama3 else qwen3._build_qwen3_layers
    layers = build(n_layers=2, dim=32, n_heads=2, n_kv_heads=1, hidden_dim=64, attn_backend=backend,
                   enable_sp=False, rope=replace(cfg.layers[0].attention.rope, dim=16),
                   **({} if family is llama3 else {"head_dim": 16}))
    cfg = replace(cfg, dim=32, vocab_size=128, layers=layers, norm=replace(cfg.norm, normalized_shape=32),
                  tok_embeddings=replace(cfg.tok_embeddings, embedding_dim=32, num_embeddings=128),
                  lm_head=replace(cfg.lm_head, in_features=32, out_features=128))
    model = cfg.build()
    model.init_states()
    return model


@pytest.mark.parametrize("family", [llama3, qwen3], ids=["llama3", "qwen3"])
@torch.no_grad()
def test_native_and_packed(family, tmp_path):
    torch.manual_seed(7)
    model = tiny(family, "flex")
    tok = TinyTokenizer()
    adapter = torchtitan(model, tok)
    assert adapter.geometry() == ModelGeometry(32, 2, 1, 16, 64)
    assert adapter.capabilities.qk_norm == (family is qwen3)
    assert adapter.supports_linear_projection()
    ids = torch.tensor([[1, 2, 3, 4], [1, 2, 5, 6]])
    pos = torch.arange(4)
    mask = model._get_attention_metadata(pos)
    expected = torch.stack([model(row, positions=pos, attention_metadata=mask)[-1] for row in ids])
    ordinary = forward_selected(adapter, ids, select=torch.tensor([[0, 3], [1, 3]]))
    packed = forward_selected(
        adapter, torch.tensor([[1, 2, 3, 4, 5, 6]]), positions=torch.tensor([[0, 1, 2, 3, 2, 3]]),
        segments=torch.tensor([[0, 2, 0], [2, 4, 2], [4, 6, 2]]), attention_op=shared_prefix_attn,
        select=torch.tensor([[0, 3], [0, 5]]))
    torch.testing.assert_close(ordinary.logits, expected)
    torch.testing.assert_close(packed.logits, expected)
    assert model.training and not model._skip_lm_head

    artifact = make_artifact(tmp_path / "data", "cap16", 16, tiny_rows(), TINY_TASKS)
    ds = load_prepared(artifact, "cap16", tokenizer=tok, cache_dir=tmp_path / "cache")
    ev = FlashCoreEval(adapter, batch_size=4)
    default = ev.prepare_eval(ds).evaluate(return_details=True)
    assert ev.prepare_eval(ds, strategy="packed").evaluate(return_details=True) == default


def test_varlen_restoration_and_tokenizer(tmp_path):
    from tokenizers import Tokenizer, models
    from torchtitan.components.tokenizer import HuggingFaceTokenizer

    Tokenizer(models.WordLevel({"<s>": 0, "</s>": 1, "abc": 2})).save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text('{"bos_token":"<s>","eos_token":"</s>","add_eos_token":true}')
    tok = HuggingFaceTokenizer(tokenizer_path=str(tmp_path))
    model = tiny(qwen3, "varlen")
    model.layers["0"].eval()
    adapter = torchtitan(model, tok)
    assert get_eos_token_id(adapter.tokenizer) == 1
    assert _encode_batch(adapter.tokenizer, ["abc"], get_bos_token_id(adapter.tokenizer)) == [[0, 2]]

    ids = torch.tensor([[1, 2]])
    model._skip_lm_head = True
    assert adapter.forward_hidden(ids, attention_op=shared_prefix_attn).hidden.dtype == torch.float32
    assert model._skip_lm_head
    model._skip_lm_head = False

    def fail(q, k, v, **kwargs):
        assert q.dtype == k.dtype == v.dtype == torch.bfloat16
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        adapter.forward_hidden(ids, attention_op=fail)
    assert model.training and not model.layers["0"].training and not model._skip_lm_head
    assert all("forward" not in vars(layer.attention.inner_attention) for layer in model.layers.values())
    model.layers["0"].attention.inner_attention = torch.nn.Identity()
    with pytest.raises(UnsupportedModelError, match="full causal"):
        torchtitan(model, tok)
