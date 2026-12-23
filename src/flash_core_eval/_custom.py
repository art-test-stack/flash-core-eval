"""Eager PyTorch models with instance-local attention functions and static rotary tables."""
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from math import sqrt
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from .layout import _default_positions, _default_segments
from .model import Capabilities, UnsupportedModelError, normalize_window, validate_rope


def _targets(model, path):
    """Expand a layer sequence once. Never write to a class or imported namespace."""
    *parts, name = path.split(".")
    owners = [model]
    try:
        for part in parts:
            if part == "*":
                if not all(isinstance(obj, (nn.ModuleList, nn.Sequential, list, tuple)) for obj in owners):
                    raise UnsupportedModelError(f"expected a layer sequence in {path}")
                owners = [layer for obj in owners for layer in obj]
            else:
                owners = [getattr(obj, part) for obj in owners]
        if not owners or len(set(map(id, owners))) != len(owners):
            raise UnsupportedModelError(f"empty or shared targets for {path}")
        for obj in owners:
            if not isinstance(obj, (nn.Module, SimpleNamespace)) or not hasattr(obj, name):
                raise UnsupportedModelError(f"expected an instance attribute at {path}")
    except AttributeError as exc:
        raise UnsupportedModelError(f"cannot resolve {path}") from exc
    return [(obj, name) for obj in owners]


def _replace(stack, owner, name, value):
    old = getattr(owner, name)
    local = name in vars(owner) or (isinstance(owner, nn.Module) and
                                   (name in owner._buffers or name in owner._modules))
    setattr(owner, name, value)
    if local:
        stack.callback(setattr, owner, name, old)
    else:
        stack.callback(delattr, owner, name)


@dataclass
class CustomBackend:
    shared_rope_table = True

    attention: str
    rope: str | tuple[str, str]
    lm_head: str = "lm_head"
    attention_layout: str | None = None
    max_context: int | None = None
    vocab_size: int | None = None

    def validate(self, model):
        cfg = getattr(model, "config", None)
        validate_rope(cfg)
        self.layers = _targets(model, self.attention)
        depth = getattr(cfg, "num_hidden_layers", getattr(cfg, "n_layers", None))
        if depth is not None and depth != len(self.layers):
            raise UnsupportedModelError("attention path must cover every layer")
        if next(model.parameters()).is_cuda and not getattr(cfg, "num_attention_heads", getattr(cfg, "n_heads", None)):
            raise UnsupportedModelError("CUDA batch sizing needs config.num_attention_heads or config.n_heads")
        functions = [getattr(obj, name) for obj, name in self.layers]
        if any(not callable(fn) or isinstance(fn, (nn.Module, partial)) for fn in functions):
            raise UnsupportedModelError("attention must target a kernel function without pre-bound arguments")
        sdpa = [fn is F.scaled_dot_product_attention for fn in functions]
        if any(sdpa) and not all(sdpa):
            raise UnsupportedModelError("all layers must use the same attention signature")
        self.attn_layout = self.attention_layout or ("BHTD" if all(sdpa) else "BTHD")
        if self.attn_layout not in ("BHTD", "BTHD") or (all(sdpa) and self.attn_layout != "BHTD"):
            raise UnsupportedModelError("expected BHTD for SDPA or BTHD for FlashAttention")
        self.output, = _targets(model, self.lm_head)
        head = self.output_head()
        if type(head) is not nn.Linear:
            raise UnsupportedModelError("custom models require a linear vocabulary head")
        if self.vocab_size is None:
            self.vocab_size = getattr(cfg, "vocab_size", head.out_features)
        if getattr(cfg, "logits_softcap", None) is not None:
            raise UnsupportedModelError("custom paths require an unmodified linear output")
        paths = (self.rope,) if isinstance(self.rope, str) else self.rope
        self.tables = []
        for path in paths:
            (obj, name), = _targets(model, path)
            table = getattr(obj, name)
            if not isinstance(table, torch.Tensor) or table.ndim < 2 or isinstance(table, nn.Parameter):
                raise UnsupportedModelError(f"{path} must be a static, sequence-first RoPE table")
            self.tables.append((obj, name))
        unique = {(id(obj), name) for obj, name in self.tables}
        if len(unique) != len(self.tables) or len(self.tables) not in (1, 2):
            raise UnsupportedModelError("expected a RoPE cache or separate cosine and sine caches")
        capacity = min(len(getattr(obj, name)) for obj, name in self.tables)
        if self.max_context is None:
            self.max_context = getattr(cfg, "max_position_embeddings", getattr(cfg, "max_context", capacity))
        if not 0 < self.max_context <= capacity:
            raise UnsupportedModelError("RoPE cache does not cover max_context")

    def output_head(self):
        return getattr(*self.output)

    def capabilities(self, model):
        head = self.output_head()
        cfg = getattr(model, "config", None)
        heads = getattr(cfg, "num_attention_heads", getattr(cfg, "n_heads", None))
        kv_heads = getattr(cfg, "num_key_value_heads", getattr(cfg, "n_kv_heads", heads))
        return Capabilities(
            positional="rope", rope_type="default", native_scale=None, logits_softcap=None,
            attention_softcap=getattr(cfg, "attn_softcap", None),
            sliding_window=getattr(cfg, "sliding_window", None) is not None,
            gqa=kv_heads != heads, qk_norm=bool(getattr(cfg, "qk_norm", False)),
            head_bias=head.bias is not None, head_dtype=head.weight.dtype,
            tied_embeddings=bool(getattr(cfg, "tie_word_embeddings", False)),
            max_context=self.max_context, attn_layout=self.attn_layout,
            attn_impl="sdpa" if self.attn_layout == "BHTD" else "flash",
        )

    def compute_dtype(self, model):
        return self.output_head().weight.dtype

    def head(self, model, hidden_sel, *, upcast=False):
        logits = self.output_head()(hidden_sel)[..., :self.vocab_size]
        return logits.float() if upcast else logits

    def trunk(self, model, input_ids, positions):
        with ExitStack() as stack:
            if positions is not None and len(positions) == 1:
                for obj, name in self.tables:
                    cache = getattr(obj, name)
                    _replace(stack, obj, name, cache[positions[0].to(cache.device)])
            # A plain forward ending in return self.lm_head(x) can skip projection.
            bypass = nn.Identity()
            seen = []
            bypass.register_forward_hook(lambda _, args, out: seen.append(out))
            _replace(stack, *self.output, bypass)
            hidden = model(input_ids)
            if len(seen) != 1 or hidden is not seen[0]:
                raise UnsupportedModelError("forward must return the head output directly")
        if getattr(self, "calls", None) is not None and self.calls != [1] * len(self.layers):
            raise UnsupportedModelError("custom attention must call each selected kernel exactly once")
        if not isinstance(hidden, torch.Tensor) or hidden.shape != (*input_ids.shape, self.output_head().in_features):
            raise UnsupportedModelError("expected final hidden states shaped (batch, sequence, width)")
        return hidden

    def install_attention(self, model, op, segments, positions):
        calls = [0] * len(self.layers)
        segments = segments.cpu() if segments is not None else None
        positions = positions.cpu() if positions is not None else None

        head_first = self.attn_layout == "BHTD"

        def run(index, q, k, v, scale, dropout, causal, window=None, softcap=None):
            if dropout or not causal:
                raise UnsupportedModelError("expected causal attention with zero dropout")
            if head_first:
                q, k, v = (t.transpose(1, 2) for t in (q, k, v))
            b, length, _, dim = q.shape
            if k.shape != v.shape or k.shape[:2] != (b, length) or k.shape[-1] != dim:
                raise UnsupportedModelError("expected self-attention without cached keys")
            if positions is not None and positions.shape != (b, length):
                raise UnsupportedModelError("attention shape differs from logical positions")
            calls[index] += 1
            flat = (t.flatten(0, 1).contiguous() for t in (q, k, v))
            out = op(*flat, scale=1 / sqrt(dim) if scale is None else scale,
                     segments=segments if segments is not None else _default_segments(b, length),
                     positions=positions.flatten() if positions is not None else _default_positions(b, length),
                     softcap=softcap, window=window).reshape(q.shape)
            return out.transpose(1, 2) if head_first else out

        def sdpa(index, query, key, value, attn_mask=None, dropout_p=0., is_causal=False,
                 *, scale=None, enable_gqa=False):
            if attn_mask is not None:
                raise UnsupportedModelError("custom SDPA masks cannot be replaced safely")
            if not enable_gqa and key.size(1) not in (1, query.size(1)):
                raise UnsupportedModelError("unequal SDPA head counts require enable_gqa")
            return run(index, query, key, value, scale, dropout_p, is_causal)

        def flash(index, q, k, v, dropout_p=0., softmax_scale=None, causal=False, window_size=(-1, -1),
                  softcap=0., alibi_slopes=None, deterministic=False, return_attn_probs=False):
            if alibi_slopes is not None or return_attn_probs or deterministic:
                raise UnsupportedModelError("unsupported FlashAttention options")
            if window_size is not None and not isinstance(window_size, (tuple, list)):
                raise UnsupportedModelError("expected FlashAttention window_size=(left, right)")
            left = normalize_window(window_size)
            return run(index, q, k, v, softmax_scale, dropout_p, causal,
                       None if left is None else left + 1, softcap or None)

        with ExitStack() as stack:
            for index, (obj, name) in enumerate(self.layers):
                _replace(stack, obj, name, partial(sdpa if head_first else flash, index))
            self.calls = calls
            return stack.pop_all()

    def restore_attention(self, model, handle):
        self.calls = None
        handle.close()
