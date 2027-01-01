"""Optional bindings for live training models. Dependencies load at binding time."""
from contextlib import ExitStack
from dataclasses import dataclass, replace
from functools import partial
from types import FunctionType, SimpleNamespace

import torch

from ._custom import CustomBackend, _replace
from .layout import _default_positions
from .model import ModelAdapter, ModelGeometry, UnsupportedModelError


def _check_eager(model, name):
    if any(getattr(m, "_compiled_call_impl", None) is not None for m in model.modules()):
        raise UnsupportedModelError(f"bind the eager {name} decoder before compilation")
    device = next(model.parameters()).device
    if device.type == "meta" or any(p.device != device or hasattr(p, "to_local") for p in model.parameters()):
        raise UnsupportedModelError(f"{name} requires materialized, unsharded weights on one device")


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
    _flat_head = True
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
    _check_eager(model, "TorchTitan")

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


class _SmearPredecessors(torch.overrides.TorchFunctionMode):
    """Correct nanochat's x[:, :-1] read only between the smear gate and block zero."""

    def __init__(self, segments):
        super().__init__()
        self.segments = segments
        self.reads = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if (func is torch.Tensor.__getitem__ and args[0].ndim == 3
                and args[1] == (slice(None), slice(None, -1))):
            self.reads += 1
            s = self.segments
            live = s[(s[:, 0] > 0) & (s[:, 1] > s[:, 0])]
            # Independent roots have no predecessor. Siblings all follow their own root.
            prev = live[:, 2] - 1
            if s.size(1) == 4:
                prev = prev + s[live[:, 3].clamp_min(0), 0]
            dst, src = torch.stack((live[:, 0] - 1, prev)).to(out.device, non_blocking=True)
            values = args[0].index_select(1, src.clamp_min(0))
            return out.index_copy(1, dst, values.masked_fill((src < 0)[None, :, None], 0))
        return out


_NANO_SOFTCAP = 15.0


class _NanoBackend(CustomBackend):
    _single = False

    def compute_dtype(self, model):
        return model.cos.dtype

    def capabilities(self, model):
        from nanochat.flash_attention import USE_FA3

        return replace(super().capabilities(model), qk_norm=True, logits_softcap=_NANO_SOFTCAP,
                       sliding_window=any(0 <= left < self.max_context for left, _ in model.window_sizes),
                       attn_impl="fa3" if USE_FA3 else "sdpa")

    def trunk(self, model, input_ids, positions):
        if input_ids.size(1) != 1:
            return super().trunk(model, input_ids, positions)
        # nanochat requires T > 1 even when only the BOS predictor remains.
        with ExitStack() as stack:
            _replace(stack, self, "_single", True)
            pos = None if positions is None else positions.expand(-1, 2)
            return super().trunk(model, input_ids.expand(-1, 2), pos)[:, :1]

    def _attention_kernel(self, sdpa, flash):
        def apply(index, q, k, v, *, causal, window_size):
            if window_size == (self.max_context, 0):
                window_size = (-1, 0)
            if self._single:
                q, k, v = q[:, :1], k[:, :1], v[:, :1]
            out = flash(index, q, k, v, causal=causal, window_size=window_size)
            return out.expand(-1, 2, -1, -1) if self._single else out

        def attention(index, *args, **kwargs):
            layer, _ = self.layers[index]
            self._flash.flash_attn_func = partial(apply, index)
            try:
                return self._forward(layer, *args, **kwargs)
            finally:
                del self._flash.flash_attn_func

        return attention

    def install_attention(self, model, op, segments, positions):
        with ExitStack() as stack:
            if segments is not None and len(segments) > 1:
                mode = _SmearPredecessors(segments.cpu().long())
                scope = stack.enter_context(ExitStack())

                def start(*_):
                    scope.enter_context(mode)

                def finish(*_):
                    scope.close()
                    if mode.reads != 1:
                        raise UnsupportedModelError("unexpected nanochat smear operation")

                stack.enter_context(model.smear_gate.register_forward_hook(start))
                stack.enter_context(model.transformer.h[0].register_forward_pre_hook(finish, prepend=True))
            stack.enter_context(super().install_attention(model, op, segments, positions))
            return stack.pop_all()


def nanochat(model, tokenizer) -> ModelAdapter:
    """Bind the unmodified eager nanochat GPT on one device."""
    from nanochat.gpt import CausalSelfAttention, GPT

    if (type(model) is not GPT or "forward" in vars(model) or not hasattr(model, "smear_gate")
            or any(type(block.attn) is not CausalSelfAttention or "forward" in vars(block.attn)
                   for block in model.transformer.h)):
        raise UnsupportedModelError("expected the native nanochat GPT and attention forwards")
    _check_eager(model, "nanochat")
    cfg = model.config
    geometry = ModelGeometry(cfg.n_embd, cfg.n_head, cfg.n_kv_head, cfg.n_embd // cfg.n_head,
                             model.transformer.h[0].mlp.c_fc.out_features)

    def project(head, hidden):
        return _NANO_SOFTCAP * torch.tanh(head(hidden)[..., :cfg.vocab_size].float() / _NANO_SOFTCAP)

    backend = _NanoBackend(attention="transformer.h.*.attn", rope=("cos", "sin"), rope_axis=1,
                           geometry=geometry, max_context=cfg.sequence_len, project=project)
    # All layers share the native forward. Keep its flash_attn binding private.
    fn = CausalSelfAttention.forward
    backend._flash = SimpleNamespace()
    backend._forward = FunctionType(fn.__code__, {**fn.__globals__, "flash_attn": backend._flash},
                                    fn.__name__, fn.__defaults__, fn.__closure__)
    backend._forward.__kwdefaults__ = fn.__kwdefaults__
    return ModelAdapter(model, tokenizer, backend=backend)
