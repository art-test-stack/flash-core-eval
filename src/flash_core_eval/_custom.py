"""Eager PyTorch models with instance-local attention and logical positions."""
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from math import sqrt
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from .layout import _default_positions, _default_segments
from .model import Capabilities, ModelGeometry, UnsupportedModelError, _project_logits, normalize_window, validate_rope


def _targets(model, path):
    """Expand a layer sequence once. Never write to a class or imported namespace."""
    *parts, name = path.split(".")
    owners = [model]
    try:
        for part in parts:
            if part == "*":
                owners = [list(obj.values()) if isinstance(obj, nn.ModuleDict) else obj for obj in owners]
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


class _Hidden(Exception):
    """Stop the native forward at its output head when projection is explicit."""


@dataclass
class CustomBackend:
    _flat_head = False

    attention: str
    rope: str | tuple[str, str] | None = None
    lm_head: str = "lm_head"
    attention_layout: str | None = None
    max_context: int | None = None
    vocab_size: int | None = None
    positions: str | None = None
    rope_axis: int = 0
    geometry: ModelGeometry | None = None
    project: Callable[[nn.Module, torch.Tensor], torch.Tensor] | None = None

    def validate(self, model):
        cfg = getattr(model, "config", None)
        validate_rope(cfg)
        # Override the callable on the instance, retaining registered modules and hooks.
        self.layers = []
        for obj, name in _targets(model, self.attention):
            fn = getattr(obj, name)
            self.layers.append((fn, "forward") if isinstance(fn, nn.Module) else (obj, name))
        if len({(id(obj), name) for obj, name in self.layers}) != len(self.layers):
            raise UnsupportedModelError("shared attention targets are unsupported")
        depth = getattr(cfg, "num_hidden_layers", getattr(cfg, "n_layers", None))
        if depth is not None and depth != len(self.layers):
            raise UnsupportedModelError("attention path must cover every layer")
        functions = [getattr(obj, name) for obj, name in self.layers]
        if any(not callable(fn) or isinstance(fn, partial) for fn in functions):
            raise UnsupportedModelError("attention must target a kernel function without pre-bound arguments")
        sdpa = [fn is F.scaled_dot_product_attention for fn in functions]
        if any(sdpa) and not all(sdpa):
            raise UnsupportedModelError("all layers must use the same attention signature")
        self.attn_layout = self.attention_layout or ("BHTD" if all(sdpa) else "BTHD")
        if self.attn_layout not in ("BHTD", "BTHD", "THD", "TBHD") or (all(sdpa) and self.attn_layout != "BHTD"):
            raise UnsupportedModelError("expected BHTD for direct SDPA or a supported attention layout")
        self.output, = _targets(model, self.lm_head)
        head = self.output_head()
        if self.project is None:
            if not self._is_linear(head) or getattr(cfg, "logits_softcap", None) is not None:
                raise UnsupportedModelError("custom paths require an unmodified linear output or project")
        elif not callable(self.project) or not isinstance(head, nn.Module):
            raise UnsupportedModelError("project requires a callable and a head module")
        if not isinstance(getattr(head, "weight", None), torch.Tensor) or head.weight.ndim != 2:
            raise UnsupportedModelError("expected a vocabulary weight matrix")
        if self.geometry is None:
            self.geometry = ModelGeometry.from_config(
                cfg, head.weight.shape[1], require_heads=next(model.parameters()).is_cuda)
        else:
            g = self.geometry
            if (not isinstance(g, ModelGeometry) or g.width != head.weight.shape[1] or
                    min(g.heads, g.kv_heads, g.intermediate) <= 0 or g.heads % g.kv_heads or
                    (g.width % g.heads if g.head_dim is None else g.head_dim <= 0)):
                raise UnsupportedModelError("invalid model geometry or output width")
        if self.vocab_size is None:
            self.vocab_size = getattr(cfg, "vocab_size", head.weight.shape[0])
        self.shared_rope_table = self.rope is not None
        if self.positions is not None and (not isinstance(self.positions, str) or
                                           not self.positions.isidentifier() or self.rope_axis != 0):
            raise UnsupportedModelError("positions requires a forward keyword and no rope_axis")
        paths = (self.rope,) if isinstance(self.rope, str) else self.rope or ()
        self.tables = []
        for path in paths:
            (obj, name), = _targets(model, path)
            table = getattr(obj, name)
            if (not isinstance(table, torch.Tensor) or table.ndim < 2 or isinstance(table, nn.Parameter)
                    or not 0 <= self.rope_axis < table.ndim):
                raise UnsupportedModelError(f"{path} must be a static RoPE table with a valid rope_axis")
            self.tables.append((obj, name))
        unique = {(id(obj), name) for obj, name in self.tables}
        if self.shared_rope_table and (len(unique) != len(self.tables) or len(self.tables) not in (1, 2)):
            raise UnsupportedModelError("expected a RoPE cache or separate cosine and sine caches")
        capacity = min((getattr(obj, name).size(self.rope_axis) for obj, name in self.tables), default=None)
        if self.max_context is None:
            self.max_context = getattr(cfg, "max_position_embeddings", getattr(cfg, "max_context", capacity))
        if not self.max_context or self.max_context < 1:
            raise UnsupportedModelError("provide max_context or declare the model context length")
        if capacity is not None and self.max_context > capacity:
            raise UnsupportedModelError("RoPE cache does not cover max_context")

    def output_head(self):
        return getattr(*self.output)

    def _is_linear(self, head):
        return type(head) is nn.Linear

    def supports_linear_projection(self, model):
        return self.project is None and self._is_linear(self.output_head())

    def capabilities(self, model):
        head = self.output_head()
        cfg = getattr(model, "config", None)
        return Capabilities(
            positional="rope", rope_type="default", native_scale=None, logits_softcap=None,
            attention_softcap=getattr(cfg, "attn_softcap", None),
            sliding_window=getattr(cfg, "sliding_window", None) is not None,
            gqa=self.geometry.kv_heads != self.geometry.heads,
            qk_norm=bool(getattr(cfg, "qk_norm", False)),
            head_bias=getattr(head, "bias", None) is not None, head_dtype=head.weight.dtype,
            tied_embeddings=bool(getattr(cfg, "tie_word_embeddings", False)),
            max_context=self.max_context, attn_layout=self.attn_layout,
            attn_impl={"BHTD": "sdpa", "BTHD": "flash"}.get(self.attn_layout, "custom"),
        )

    def compute_dtype(self, model):
        return self.output_head().weight.dtype

    def head(self, model, hidden_sel, *, upcast=False):
        return _project_logits(self.output_head(), hidden_sel, self.project, self.vocab_size, upcast,
                               flat=self._flat_head)

    def trunk(self, model, input_ids, positions):
        with ExitStack() as stack:
            if self.positions and positions is None:
                positions = torch.arange(input_ids.size(1), device=input_ids.device).expand_as(input_ids)
            if positions is not None and len(positions) == 1:
                for obj, name in self.tables:
                    cache = getattr(obj, name)
                    _replace(stack, obj, name, cache.index_select(self.rope_axis, positions[0].to(cache.device)))
            kwargs = {self.positions: positions} if self.positions else {}
            if self.project is None:
                # Keep the actual hidden tensor out of reach of in-place logit transforms.
                marker = object()
                seen = []
                message = "forward must return the head output directly or supply project(head, hidden)"

                def capture(_, args, hidden):
                    if seen:
                        raise UnsupportedModelError(message)
                    seen.append(hidden)
                    return marker

                bypass = nn.Identity()
                bypass.register_forward_hook(capture)
                _replace(stack, *self.output, bypass)
                try:
                    output = model(input_ids, **kwargs)
                except AttributeError as exc:
                    if exc.obj is marker:
                        raise UnsupportedModelError(message) from exc
                    raise
                except TypeError as exc:
                    if seen:
                        exc.add_note(message)
                    raise
                if not seen or output is not marker:
                    raise UnsupportedModelError(message)
                hidden = seen[0]
            else:
                def stop(head, args, kwargs):
                    inputs = (*args, *kwargs.values())
                    if len(inputs) != 1:
                        raise UnsupportedModelError("project requires one hidden tensor at the head")
                    raise _Hidden(inputs[0])

                stack.enter_context(self.output_head().register_forward_pre_hook(stop, prepend=True, with_kwargs=True))
                try:
                    model(input_ids, **kwargs)
                except _Hidden as capture:
                    hidden = capture.args[0]
                else:
                    raise UnsupportedModelError("forward did not call the output head")
        return self._check_hidden(input_ids, hidden)

    def _check_hidden(self, input_ids, hidden):
        if getattr(self, "calls", None) is not None and self.calls != [1] * len(self.layers):
            raise UnsupportedModelError("custom attention must call each selected kernel exactly once")
        if not isinstance(hidden, torch.Tensor) or hidden.shape != (*input_ids.shape, self.output_head().weight.shape[1]):
            raise UnsupportedModelError("expected final hidden states shaped (batch, sequence, width)")
        return hidden

    def _attention_kernel(self, sdpa, flash):
        return flash if self.attn_layout == "BTHD" else sdpa

    def install_attention(self, model, op, segments, positions):
        calls = [0] * len(self.layers)
        segments = segments.cpu() if segments is not None else None
        positions = positions.cpu() if positions is not None else None

        layout = self.attn_layout
        swap = {"BHTD": (1, 2), "TBHD": (0, 1)}.get(layout)

        def run(index, q, k, v, scale, dropout, causal, window=None, softcap=None):
            if dropout or not causal:
                raise UnsupportedModelError("expected causal attention with zero dropout")
            if swap:
                q, k, v = (t.transpose(*swap) for t in (q, k, v))
            elif layout == "THD":
                if positions is None or any(t.ndim != 3 or len(t) != positions.numel() for t in (q, k, v)):
                    raise UnsupportedModelError("THD requires one token per logical position")
                q, k, v = (t.unflatten(0, positions.shape) for t in (q, k, v))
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
            if layout == "THD":
                return out.flatten(0, 1)
            return out.transpose(*swap) if swap else out

        def sdpa(index, query, key, value, attn_mask=None, dropout_p=0., is_causal=False,
                 *, scale=None, enable_gqa=False):
            if attn_mask is not None:
                raise UnsupportedModelError("custom SDPA masks cannot be replaced safely")
            heads = 1 if layout == "BHTD" else -2
            if not enable_gqa and key.size(heads) not in (1, query.size(heads)):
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

        kernel = self._attention_kernel(sdpa, flash)
        with ExitStack() as stack:
            for index, (obj, name) in enumerate(self.layers):
                _replace(stack, obj, name, partial(kernel, index))
            self.calls = calls
            return stack.pop_all()

    def restore_attention(self, model, handle):
        self.calls = None
        handle.close()
