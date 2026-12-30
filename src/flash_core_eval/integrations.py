"""Optional bindings for live training models. Dependencies load at binding time."""
from contextlib import ExitStack
from dataclasses import dataclass, replace

from ._custom import CustomBackend, _replace
from .layout import _default_positions
from .model import ModelAdapter, ModelGeometry, UnsupportedModelError


class _TitanTokenizer:
    def __init__(self, tokenizer):
        self.encode = tokenizer.encode
        self.backend_tokenizer = tokenizer.tokenizer
        self.bos_token_id = tokenizer.bos_id
        self.eos_token_id = tokenizer.eos_id

    def encode_batch(self, texts, *, prepend_bos):
        return [self.encode(text, add_bos=prepend_bos, add_eos=False) for text in texts]


@dataclass(kw_only=True)
class _TitanBackend(CustomBackend):
    varlen: bool

    def _is_linear(self, head):
        from torchtitan.models.common import Linear

        return type(head) is Linear and "_linear" not in vars(head)

    def capabilities(self, model):
        attn = next(iter(model.layers.values())).attention
        return replace(super().capabilities(model), qk_norm=attn.q_norm is not None,
                       native_scale=attn.scaling, tied_embeddings=model.enable_weight_tying,
                       attn_impl="varlen" if self.varlen else "flex")

    def trunk(self, model, input_ids, positions):
        # Native masks separate rows. During interception CORE segments own visibility,
        # while RoPE still receives the logical positions of each branch.
        native = getattr(self, "calls", None) is None
        if native or positions is None:
            rows = _default_positions(*input_ids.shape, device=input_ids.device)
        metadata = model._get_attention_metadata(rows) if native else None
        positions = rows if positions is None else positions.flatten()
        with ExitStack() as stack:
            _replace(stack, model, "_skip_lm_head", True)
            hidden = model(input_ids.flatten(), positions=positions, attention_metadata=metadata)
        return self._check_hidden(input_ids, hidden.unflatten(0, input_ids.shape))

    def _attention_kernel(self, sdpa, flash):
        if self.varlen:
            from torchtitan.models.common.attention.attention import _varlen_attn_dtype

        def inner(index, q, k, v, *, attention_metadata, scale, enable_gqa):
            if attention_metadata is not None:
                raise UnsupportedModelError("cannot combine TorchTitan masks with CORE segments")
            dtype = q.dtype
            if self.varlen:
                compute = _varlen_attn_dtype(v.dtype)
                q, k, v = (t.to(compute) for t in (q, k, v))
            return sdpa(index, q, k, v, is_causal=True, scale=scale, enable_gqa=enable_gqa).to(dtype)

        return inner


def torchtitan(model, tokenizer) -> ModelAdapter:
    """Bind a single-device, eager TorchTitan 0.5 dense decoder with full causal attention."""
    from torchtitan.components.tokenizer import HuggingFaceTokenizer
    from torchtitan.models.common import (
        Decoder, DenseFeedForward, FlexInnerAttention, GQAttention, VarlenInnerAttention,
    )

    if (not isinstance(model, Decoder) or type(model).forward is not Decoder.forward
            or type(model).forward_embeddings is not Decoder.forward_embeddings
            or "forward" in vars(model) or "forward_embeddings" in vars(model)
            or not model.layers or model.tok_embeddings is None or model.norm is None or model.lm_head is None
            or len(model.layers) != len(model.config.layers)):
        raise UnsupportedModelError("expected a complete TorchTitan decoder")
    if any(getattr(m, "_compiled_call_impl", None) is not None for m in model.modules()):
        raise UnsupportedModelError("bind the eager TorchTitan decoder before compilation")
    device = next(model.parameters()).device
    if device.type == "meta" or any(p.device != device or hasattr(p, "to_local") for p in model.parameters()):
        raise UnsupportedModelError("TorchTitan requires materialized, unsharded weights on one device")

    specs = set()
    for layer in model.layers.values():
        attn = layer.attention
        if (type(attn) is not GQAttention or attn.rope is None
                or type(attn.inner_attention) not in (FlexInnerAttention, VarlenInnerAttention)
                or not isinstance(layer.feed_forward, DenseFeedForward)):
            raise UnsupportedModelError("expected dense TorchTitan layers with full causal RoPE attention")
        geometry = ModelGeometry(model.config.dim, attn.n_heads, attn.n_kv_heads, attn.head_dim,
                                 layer.feed_forward.w2.in_features)
        specs.add((geometry, type(attn.inner_attention), attn.q_norm is not None, attn.scaling))
    if len(specs) != 1:
        raise UnsupportedModelError("expected uniform TorchTitan decoder layers")
    (geometry, kernel, _, _), = specs
    backend = _TitanBackend(attention="layers.*.attention.inner_attention", attention_layout="THD",
                            geometry=geometry, max_context=model.config.max_context_length,
                            varlen=kernel is VarlenInnerAttention)
    if isinstance(tokenizer, HuggingFaceTokenizer):
        tokenizer = _TitanTokenizer(tokenizer)
    return ModelAdapter(model, tokenizer, backend=backend)
