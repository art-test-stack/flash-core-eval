"""Adapter for an already-in-memory causal LM and tokenizer.

One native trunk forward omits the full vocabulary head. Selected projection
preserves native norm, embeddings, residuals, bias, tied weights, softcap and
compute/output dtype semantics. Model backends declare capabilities.
Attention substitution and eval/train state restore on
normal and exceptional exit.

HF detection is duck-typed, with lazy Transformers imports. Other models use
instance paths or an explicit backend.
Native HF attention takes (B,H,T,D) and returns (B,T,H,D). The branch operation
uses contiguous q=(T,Hq,D), k/v=(T,Hkv,D), compact segments and logical positions.
Native windows normalize through normalize_window before dispatch. Unsupported
right extents fail before forward.
"""

from __future__ import annotations

import contextlib
import math
import threading
from dataclasses import dataclass, replace
from typing import Callable, Literal, Optional, Protocol

import torch

from .layout import _default_positions, _default_segments


class UnsupportedModelError(ValueError):
    """The wrapped model cannot be evaluated with the declared semantics."""


_PROJECT_REQUIRED = (
    'For direct HF logits and compatible causal attention use '
    'FlashCoreEval(ModelAdapter(model, tokenizer, project="head", attention="standard"), batch_size=128). '
    'For transformed logits supply a project(head, hidden) callable.'
)


def normalize_window(window) -> Optional[int]:
    """Normalize a native ``(left, right)`` attention window to the C5 contract.

    C5 ``window`` is the LEFT-only logical window (``pos_q - pos_k < window``);
    under bottom-right causality the right extent is always 0.  Native
    ``(left, right)`` tuples are normalized here (external review finding,
    TODO §14): ``right != 0`` is rejected with :class:`UnsupportedModelError`
    before any forward, ``left < 0`` means no window (``None``), otherwise the
    plain ``int(left)`` is returned.
    """
    if window is None:
        return None
    if isinstance(window, bool):
        raise UnsupportedModelError(f"unsupported native window {window!r}")
    if isinstance(window, int):
        left, right = window, 0
    elif isinstance(window, (tuple, list)) and len(window) == 2:
        left, right = int(window[0]), int(window[1])
    else:
        raise UnsupportedModelError(
            f"unsupported native window {window!r}; expected an int or a (left, right) pair"
        )
    if left < 0 and right < 0:
        return None  # native "unset" sentinel (flash_attn default (-1, -1)): no window
    if right != 0:
        raise UnsupportedModelError(
            f"native attention window right={right} != 0 rejected: the C5 window is the "
            "LEFT-only logical window (bottom-right causality implies right == 0)"
        )
    if left < 0:
        return None
    return left


# C5 attention op: op(q, k, v, *, segments, positions, scale, softcap=None, window=None)
AttentionOp = Callable[..., torch.Tensor]


@dataclass(frozen=True)
class ModelGeometry:
    width: int
    heads: int
    kv_heads: int
    head_dim: int | None
    intermediate: int

    @classmethod
    def from_config(cls, config, width, *, require_heads=False):
        heads = getattr(config, "num_attention_heads", None) or getattr(config, "n_heads", None)
        if require_heads and not heads:
            raise UnsupportedModelError("CUDA batch sizing needs an attention head count or explicit geometry")
        kv_heads = getattr(config, "num_key_value_heads", None) or getattr(config, "n_kv_heads", None)
        dim = getattr(config, "head_dim", None) or getattr(config, "d_head", None)
        if dim is None and heads and width % heads == 0:
            dim = width // heads
        intermediate = getattr(config, "intermediate_size", None) or getattr(config, "d_ffn", None)
        return cls(width, heads or 1, kv_heads or heads or 1, dim, intermediate or 4 * width)


@dataclass(frozen=True)
class Capabilities:
    """Declared native features of the wrapped model (C4 capability flags)."""

    positional: str               # "rope" (the only supported positional mode)
    rope_type: str                # "default" (the only supported rope variant)
    native_scale: Optional[float]  # attention scale explicitly supplied by the model; None -> native kernel default 1/sqrt(d_head)
    logits_softcap: Optional[float]    # final-logit softcap applied by native head postprocessing
    attention_softcap: Optional[float]  # optional metadata, actual attention arguments govern dispatch
    sliding_window: bool          # model uses per-layer sliding windows
    gqa: bool                     # grouped-query attention (n_kv_heads < n_heads)
    qk_norm: bool                 # Q/K normalization applied before attention kernel entry
    head_bias: bool               # lm_head has a bias
    head_dtype: torch.dtype       # lm_head weight storage dtype; projection compute dtype follows the trunk compute/autocast dtype, as native
    tied_embeddings: bool         # lm_head.weight is the input embedding
    max_context: int              # model capacity: physical width must fit this
    attn_layout: str              # native query, key and value layout
    attn_impl: str                # native attention implementation name


@dataclass
class TrunkOutput:
    hidden: torch.Tensor   # (B, T, D) after the native final norm; full head NOT executed


def _project_logits(head, hidden, project, vocab_size, upcast, *, flat=False):
    if project is not None:
        logits = project(head, hidden)
    elif flat:
        logits = head(hidden)
    else:
        # Keep the native decoder rank for module overrides and hooks.
        logits = head(hidden[:, None, :]).squeeze(1)
    logits = logits[..., :vocab_size]
    return logits.float() if upcast else logits


class ModelBackend(Protocol):
    """Native forward, attention substitution and selected output projection."""

    attn_layout: str

    def validate(self, model) -> None:
        """Raise UnsupportedModelError for anything unsupported, BEFORE forward."""
        ...

    def capabilities(self, model) -> Capabilities: ...

    def compute_dtype(self, model) -> torch.dtype:
        """Native trunk/projection dtype outside autocast."""
        ...

    def trunk(self, model, input_ids: torch.Tensor, positions: Optional[torch.Tensor]) -> torch.Tensor:
        """One native trunk forward -> (B, T, D) hidden states; never calls the LM head."""
        ...

    def head(self, model, hidden_sel: torch.Tensor, *, upcast: bool = False) -> torch.Tensor:
        """Native selected-head projection on (S, D) -> (S, V) with native postprocessing."""
        ...

    def install_attention(self, model, op: AttentionOp, segments, positions) -> object:
        """Substitute every native attention call with `op`; return a restoration handle."""
        ...

    def restore_attention(self, model, handle) -> None: ...


# HF attention overrides temporarily modify shared registries.
_inference_lock = threading.RLock()
_active_override = None


class ModelAdapter:
    """Wrap a live causal LM, or specify attention, positions and output by name.

    Pass an unbound path specification to FlashCoreEval(model, tokenizer, batch_size=4, adapter=...).
    For HF, attention="standard" permits causal substitution and attention="native"
    requires independent paths through the original decoder attention.
    Declare project="head" only if the live head returns the native logits directly.
    Otherwise project(head, hidden) must reproduce all output operations independently
    for each selected row of (N, width), returning (N, vocab) logits.
    """

    def __init__(self, model=None, tokenizer=None, *, backend: Optional[ModelBackend] = None,
                 max_rows: Optional[int] = None, trunk=None, vocab_range: tuple[int, int] | None = None,
                 attention: str | None = None, rope: str | tuple[str, str] | None = None,
                 positions: str | None = None,
                 project: Literal["head"] | Callable[[torch.nn.Module, torch.Tensor], torch.Tensor] | None = None,
                 **options):
        if (model is None and attention is not None) or rope is not None or positions is not None or options:
            from ._custom import CustomBackend
            if model is not None or tokenizer is not None or backend is not None or trunk is not None:
                raise TypeError("pass custom paths alone via FlashCoreEval(..., adapter=ModelAdapter(...))")
            if not attention or (rope is None) == (positions is None):
                raise TypeError("custom models require attention and exactly one of rope or positions")
            backend = CustomBackend(attention, rope, positions=positions, project=project, **options)
        elif model is None:
            raise TypeError("an unbound ModelAdapter requires custom model paths only")
        elif backend is None:
            if isinstance(model, torch.nn.parallel.DistributedDataParallel):
                model = model.module
            backend = hf_backend(model, project=project, attention=attention)
        elif project is not None or attention is not None:
            raise TypeError("an explicit backend owns its projection and attention")
        self.model = model
        self.tokenizer = tokenizer
        self.backend = backend
        self._trunk = trunk
        self._packed_rope_checked = False
        self.vocab_range = vocab_range
        self.max_rows = max_rows
        self._evaluating = False
        if model is not None:
            backend.validate(model)
            self.capabilities = backend.capabilities(model)

    def bind(self, model, tokenizer):
        """Resolve a path specification against one live model."""
        if self.model is not None:
            raise TypeError("pass a bound adapter directly to FlashCoreEval(adapter, batch_size=...)")
        return ModelAdapter(model, tokenizer, backend=replace(self.backend), max_rows=self.max_rows,
                            vocab_range=self.vocab_range)

    @property
    def lm_head(self):
        if hasattr(self.backend, "output_head"):
            return self.backend.output_head()
        return getattr(self.model, "lm_head", None)

    # ------------------------------------------------------------------ #
    # validation                                                          #
    # ------------------------------------------------------------------ #

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @property
    def compute_dtype(self) -> torch.dtype:
        device_type = self.device.type
        if torch.is_autocast_enabled(device_type):
            return torch.get_autocast_dtype(device_type)
        return self.backend.compute_dtype(self.model)

    @property
    def vocab_size(self) -> int:
        if hasattr(self.backend, "vocab_size"):
            return self.backend.vocab_size
        return int(self.model.config.vocab_size)

    def geometry(self) -> ModelGeometry:
        resolve = getattr(self.backend, "geometry", None)
        if resolve is None:
            return ModelGeometry.from_config(getattr(self.model, "config", None), self.lm_head.weight.shape[1])
        return resolve(self.model) if callable(resolve) else resolve

    def supports_linear_projection(self) -> bool:
        """Check the live head before bypassing its forward for selective projection."""
        # Global pre-hooks would also run on an intercepted head before replay.
        hooks = torch.nn.modules.module
        if hooks._global_forward_hooks or hooks._global_forward_pre_hooks:
            raise UnsupportedModelError("remove global PyTorch forward hooks and pre-hooks before evaluation")
        head = self.lm_head
        if ("forward" in vars(head) or head._forward_hooks or head._forward_pre_hooks
                or getattr(head, "_compiled_call_impl", None) is not None):
            return False
        check = getattr(self.backend, "supports_linear_projection", None)
        return check is not None and check(self.model)

    def _local_geometry(self, heads, kv_heads, dim, intermediate):
        """Bound local Q heads, KV heads and MLP width at preparation time."""
        def width(module, name, axis=0):
            weight = getattr(getattr(module, name, None), "weight", None)
            if hasattr(weight, "to_local"):  # DTensor.shape is global.
                weight = weight.to_local()
            return weight.shape[axis] if getattr(weight, "ndim", 0) == 2 else None

        trunk = getattr(self.model, "model", self.model)
        layers = getattr(trunk, "layers", None) or getattr(trunk, "blocks", ())
        max_q = max_kv = max_mlp = 0
        for layer in layers:
            attn = getattr(layer, "self_attn", None) or getattr(layer, "attention", None)
            mlp = getattr(layer, "mlp", None) or getattr(layer, "ffn", None)
            q, k, v = (width(attn, name) for name in ("q_proj", "k_proj", "v_proj"))
            if q is None:
                fused, out = width(attn, "qkv_proj"), width(attn, "o_proj", 1)
                if fused and out and out % dim == 0 and fused > out and (fused - out) % (2 * dim) == 0:
                    q = out
                    k = v = (fused - out) // 2

            # Unknown widths keep their global bounds. Never assume a uniform shard.
            max_q = max(max_q, q // dim if q and q % dim == 0 else heads)
            max_kv = max(max_kv, k // dim if k and k == v and k % dim == 0 else kv_heads)
            up = width(mlp, "up_proj") or width(mlp, "gate_proj")
            max_mlp = max(max_mlp, up or width(mlp, "down_proj", 1) or width(mlp, "w_2", 1) or intermediate)
        return max_q or heads, max_kv or kv_heads, max_mlp or intermediate

    def check_batch(self, input_ids: torch.Tensor, positions: Optional[torch.Tensor] = None,
                    segments: Optional[torch.Tensor] = None) -> tuple[int, int]:
        if not isinstance(input_ids, torch.Tensor) or input_ids.dim() != 2:
            raise ValueError(f"input_ids must be a 2D tensor (B, T), got {type(input_ids)}")
        B, T = input_ids.shape
        if B < 1 or T < 1:
            raise ValueError(f"empty batch: B={B}, T={T}")
        cap = self.capabilities.max_context
        if T > cap and not (B == 1 and positions is not None and segments is not None
                            and segments.ndim == 2 and segments.shape[1] == 4):
            raise UnsupportedModelError(
                f"physical width T={T} exceeds model capacity max_context={cap}; "
                "packed width must fit actual model capacity (logical position reuse is not enough)")
        if self.max_rows is not None and B > self.max_rows:
            raise ValueError(f"batch has {B} rows > max_rows={self.max_rows}")
        if positions is not None:
            if positions.shape != (B, T):
                raise ValueError(f"positions must have shape {(B, T)}, got {tuple(positions.shape)}")
            if not positions.dtype in (torch.int32, torch.int64):
                raise ValueError(f"positions must be an integer tensor, got {positions.dtype}")
            if B > 1 and getattr(self.backend, "shared_rope_table", False):
                expected = torch.arange(T, device=positions.device).expand(B, -1)
                if not torch.equal(positions, expected):
                    raise UnsupportedModelError("custom RoPE needs one packed row or ordinary arange rows")
            pmin, pmax = int(positions.min()), int(positions.max())
            if pmin < 0 or pmax >= cap:
                raise UnsupportedModelError(
                    f"logical positions [{pmin}, {pmax}] outside model rope range [0, {cap})")
        if segments is not None:
            if segments.dim() != 2 or segments.shape[1] not in (3, 4):
                raise ValueError(f"segments must have shape (R, 3 or 4), got {tuple(segments.shape)}")
            if not segments.dtype in (torch.int32, torch.int64):
                raise ValueError(f"segments must be an integer tensor, got {segments.dtype}")
            s, e, p = segments[:, 0], segments[:, 1], segments[:, 2]
            if int(s.min()) < 0 or int(e.max()) > T or bool((s > e).any()):
                raise ValueError(f"segments [start, end) must satisfy 0 <= start <= end <= T={T}, got {segments.tolist()}")
            if int(p.min()) < 0 or int(p.max()) > T:
                raise ValueError(f"segment prefix_len must be within [0, T={T}], got {segments.tolist()}")
        return B, T

    # ------------------------------------------------------------------ #
    # attention substitution (C4/C5)                                      #
    # ------------------------------------------------------------------ #

    @contextlib.contextmanager
    def eval_mode(self):
        """Temporarily evaluate while preserving every module's training flag."""
        with _inference_lock:
            if _active_override is not None and _active_override is not self:
                raise UnsupportedModelError("attention substitution requires exclusive execution")
            if self._evaluating:
                yield
                return
            states = [(module, module.training) for module in self.model.modules()]
            try:
                self._evaluating = True
                self.model.eval()
                yield
            finally:
                self._evaluating = False
                for module, training in states:
                    module.training = training

    @contextlib.contextmanager
    def attention_override(self, op: AttentionOp, *, segments: Optional[torch.Tensor] = None,
                           positions: Optional[torch.Tensor] = None):
        """Substitute every native attention call with `op` (C5 signature).

        The native attention callables (and eval/train state) are restored on
        normal AND exceptional exit.
        """
        if not callable(op):
            raise TypeError("attention op must be callable with the C5 signature")
        global _active_override
        with self.eval_mode():
            if _active_override is not None:
                raise UnsupportedModelError("nested attention overrides are unsupported")
            _active_override = self
            try:
                handle = self.backend.install_attention(self.model, op, segments, positions)
                try:
                    yield self
                finally:
                    self.backend.restore_attention(self.model, handle)
            finally:
                _active_override = None

    # ------------------------------------------------------------------ #
    # forwards                                                            #
    # ------------------------------------------------------------------ #

    def forward_hidden(self, input_ids: torch.Tensor, *, positions: Optional[torch.Tensor] = None,
                       segments: Optional[torch.Tensor] = None,
                       attention_op: Optional[AttentionOp] = None) -> TrunkOutput:
        """ONE native trunk forward per batch -> (B, T, D) hidden states.

        The full vocabulary projection is never executed.  `positions`
        (B, T) are logical (branch-local) positions passed through to the
        native trunk; `segments`/`attention_op` feed the C5 attention override.
        """
        if input_ids.dtype != torch.long:
            input_ids = input_ids.long()
        self.check_batch(input_ids, positions, segments)
        if segments is not None and (positions is None or attention_op is None):
            raise ValueError("packed segments require logical positions and a compatible attention override")
        return self._forward(input_ids, positions, segments, attention_op, positions)

    def _forward(self, input_ids, positions, segments, attention_op, logical_positions):
        """Forward inputs checked by preparation or the standalone public call."""
        input_ids = input_ids.to(self.device)
        if positions is not None:
            positions = positions.to(self.device)
        trunk = self._trunk or self.backend.trunk
        if attention_op is not None:
            if logical_positions is None and self.capabilities.attn_layout == "THD":
                logical_positions = _default_positions(*input_ids.shape).view(input_ids.shape)
            with self.attention_override(attention_op, segments=segments, positions=logical_positions):
                if segments is not None and not self._packed_rope_checked and isinstance(self.backend, HFBackend):
                    with self.backend.check_rope(self.model, positions):
                        hidden = trunk(self.model, input_ids, positions)
                    self._packed_rope_checked = True
                else:
                    hidden = trunk(self.model, input_ids, positions)
        else:
            with self.eval_mode():
                hidden = trunk(self.model, input_ids, positions)
        return TrunkOutput(hidden=hidden)

    def head(self, hidden_sel: torch.Tensor, *, upcast: bool = False) -> torch.Tensor:
        """Native selected-head projection on selected (S, D) states -> (S, V) logits."""
        if hidden_sel.dim() != 2:
            raise ValueError(f"hidden_sel must be (S, D), got {tuple(hidden_sel.shape)}")
        return self.backend.head(self.model, hidden_sel, upcast=upcast)


# ---------------------------------------------------------------------- #
# HF-style backend (transformers, lazily imported; duck-typed detection)  #
# ---------------------------------------------------------------------- #


def hf_backend(model, *, project, attention) -> ModelBackend:
    """Return the built-in HF backend if `model` looks like a HF ForCausalLM."""
    cfg = getattr(model, "config", None)
    if (hasattr(model, "model") and hasattr(model, "lm_head")
            and cfg is not None and hasattr(cfg, "_attn_implementation")
            and hasattr(model.model, "layers")):
        return HFBackend(project=project, attention=attention)
    raise UnsupportedModelError(
        "model is not HF-style (needs .model/.lm_head/.config._attn_implementation); "
        "supply a ModelAdapter with custom paths or an explicit backend")


def _rope_type(cfg) -> str:
    for key in ("rope_parameters", "rope_scaling"):
        params = getattr(cfg, key, None) or {}
        kind = params.get("rope_type", params.get("type", "default"))
        if kind != "default":
            return str(kind)
    return str(getattr(cfg, "rope_type", "default"))


def validate_rope(cfg):
    pet = getattr(cfg, "position_embedding_type", "rope")
    if pet not in (None, "rope"):
        raise UnsupportedModelError(f"absolute-position mode position_embedding_type={pet!r} rejected; only rope")
    rp = dict(getattr(cfg, "rope_parameters", None) or {})
    rope_type = _rope_type(cfg)
    if rope_type != "default" or "dynamic" in rope_type:
        raise UnsupportedModelError(
            f"rope_type {rope_type!r} rejected (dynamic/length-dependent positions unsupported); only 'default'")
    if rp.get("partial_rotary_factor", getattr(cfg, "partial_rotary_factor", 1.0)) != 1.0:
        raise UnsupportedModelError("partial_rotary_factor != 1 rejected")
    if rp and rp.get("attention_factor") is not None:
        raise UnsupportedModelError("rope attention_factor rejected")


class HFBackend:
    """Backend for declared causal HF decoders.

    Requirements for attention substitution:
    - native SDPA, eager or an already configured BF16 CUDA FlashAttention 3/4.
      Substituted eager requires registry dispatch (verified with Transformers 5.6.2).
      Older Llama eager implementations that bypass the registry are rejected
      by the per-layer interception guard; native eager forwards remain usable;
    - rope positional encoding with rope_type "default" only (checked in both
      config.rope_parameters["rope_type"] and the legacy config.rope_type);
      dynamic/length-dependent and absolute-position modes are rejected;
    - optional GQA, per-layer sliding windows (window=(left, 0)), Q/K norm
      modules when present (applied natively before the registry call);
    - declared output projection;
    - a live attention softcap is incompatible with SDPA substitution;
    - the attention scale actually supplied by each module (`scaling` kwarg,
      e.g. head_dim**-0.5) is forwarded to the injected op, never overridden.
    """

    attn_layout = "BHTD"  # HF registry: inputs (B,H,T,D), outputs (B,T,H,D)

    def __init__(self, *, project, attention):
        if not callable(project) and project != "head":
            raise UnsupportedModelError(_PROJECT_REQUIRED)
        if attention not in ("standard", "native"):
            raise UnsupportedModelError(
                'declare attention="standard" for compatible causal substitution or attention="native" '
                'to keep the decoder’s own causal attention')
        self.attention_mode = attention
        self.project = project if callable(project) else None

    def supports_linear_projection(self, model):
        return (type(self) is HFBackend and "head" not in vars(self) and self.project is None
                and type(model.lm_head) is torch.nn.Linear)

    # -- validation / capabilities ------------------------------------ #

    def _impl(self, model) -> str:
        return getattr(model.config, "_attn_implementation", None) or "sdpa"

    def validate(self, model) -> None:
        cfg = model.config
        impl = self._impl(model)
        if impl in ("flash_attention_3", "flash_attention_4"):
            # Native right-padded forwards stay entirely with the live HF model.
            if next(model.parameters()).device.type != "cuda" or self.compute_dtype(model) != torch.bfloat16:
                raise UnsupportedModelError(f"native {impl} requires BF16 CUDA")
        elif impl not in ("sdpa", "eager"):
            raise UnsupportedModelError(f"HF attn implementation {impl!r} unsupported by the adapter")
        validate_rope(cfg)
        if self.project is None and (getattr(cfg, "final_logit_softcapping", None) is not None or
                                     getattr(cfg, "logits_softcap", None) is not None):
            raise UnsupportedModelError("output softcap metadata requires an explicit project(head, hidden)")
        if getattr(cfg, "is_causal", True) is False or getattr(cfg, "use_bidirectional_attention", False):
            raise UnsupportedModelError("CORE requires causal, prefix-stable model outputs")
        if not hasattr(model.lm_head, "weight"):
            raise UnsupportedModelError("lm_head without weight rejected")
        if int(cfg.max_position_embeddings) < 1:
            raise UnsupportedModelError("max_position_embeddings must be positive")
        # normalize every per-layer native window BEFORE any forward: right != 0
        # is rejected here, left < 0 -> None, else the C5 left-only int
        for layer in model.model.layers:
            normalize_window(self._window_for_raw(layer.self_attn))

    def capabilities(self, model) -> Capabilities:
        cfg = model.config
        attn0 = model.model.layers[0].self_attn
        geometry = ModelGeometry.from_config(cfg, model.lm_head.weight.shape[1])
        layer_types = getattr(cfg, "layer_types", None)
        sliding = getattr(cfg, "sliding_window", None) is not None or (
            layer_types is not None and any(lt == "sliding_attention" for lt in layer_types))
        return Capabilities(
            positional="rope",
            rope_type=_rope_type(cfg),
            native_scale=getattr(attn0, "scaling", None),
            logits_softcap=None,
            attention_softcap=getattr(cfg, "attn_softcap", None),
            sliding_window=bool(sliding),
            gqa=geometry.kv_heads != geometry.heads,
            qk_norm=hasattr(attn0, "q_norm") and hasattr(attn0, "k_norm"),
            head_bias=getattr(model.lm_head, "bias", None) is not None,
            head_dtype=model.lm_head.weight.dtype,
            tied_embeddings=bool(getattr(cfg, "tie_word_embeddings", False)),
            max_context=int(cfg.max_position_embeddings),
            attn_layout=self.attn_layout,
            attn_impl=self._impl(model),
        )

    # -- trunk / head / loss ------------------------------------------- #

    def compute_dtype(self, model) -> torch.dtype:
        return model.lm_head.weight.dtype

    def trunk(self, model, input_ids: torch.Tensor, positions: Optional[torch.Tensor]) -> torch.Tensor:
        kwargs = dict(input_ids=input_ids, attention_mask=None, use_cache=False)
        if positions is not None:
            kwargs["position_ids"] = positions
        out = model.model(**kwargs)  # native trunk: embeddings..final norm, no lm_head
        return out.last_hidden_state

    def head(self, model, hidden_sel: torch.Tensor, *, upcast: bool = False) -> torch.Tensor:
        return _project_logits(model.lm_head, hidden_sel, self.project, model.config.vocab_size, upcast)

    # -- attention substitution ---------------------------------------- #

    def _window_for_raw(self, module) -> Optional[tuple[int, int]]:
        """The native ``(left, right)`` window of one attention module (or None)."""
        cfg = module.config
        layer_types = getattr(cfg, "layer_types", None)
        if layer_types is not None:
            idx = getattr(module, "layer_idx", None)
            lt = layer_types[idx] if idx is not None and idx < len(layer_types) else "full_attention"
            if lt != "sliding_attention":
                return None
        w = getattr(module, "sliding_window", None)
        if w is None:
            w = getattr(cfg, "sliding_window", None)
        return (int(w), 0) if w else None

    def _window_for(self, module) -> Optional[int]:
        """C5 left-only logical window: native (left, right) normalized.

        ``right != 0`` -> :class:`UnsupportedModelError` (rejected in validate(),
        before any forward); ``left < 0`` -> None; else ``int(left)``.
        """
        return normalize_window(self._window_for_raw(module))

    @staticmethod
    def validate_packed(model):
        if not isinstance(getattr(model.model, "rotary_emb", None), torch.nn.Module):
            raise UnsupportedModelError("packed HF attention requires an observable rotary_emb module")

    @contextlib.contextmanager
    def check_rope(self, model, positions):
        """Check the first packed forward without copying positions or running a probe."""
        self.validate_packed(model)
        embeddings = None
        seen = []

        def rotary(module, args, kwargs, output):
            nonlocal embeddings
            ids = kwargs.get("position_ids", args[1] if len(args) > 1 else None)
            if positions is None or ids is not positions:
                raise UnsupportedModelError("HF RoPE did not receive packed logical positions")
            embeddings = output

        def attention(module, args, kwargs):
            if embeddings is None or kwargs.get("position_embeddings") is not embeddings:
                raise UnsupportedModelError("HF attention bypassed packed RoPE embeddings")
            seen.append(module)

        layers = [layer.self_attn for layer in model.model.layers]
        with contextlib.ExitStack() as stack:
            stack.enter_context(model.model.rotary_emb.register_forward_hook(rotary, with_kwargs=True))
            for layer in layers:
                stack.enter_context(layer.register_forward_pre_hook(attention, with_kwargs=True))
            yield
        if seen != layers:
            raise UnsupportedModelError("HF packed RoPE did not reach every attention layer")

    def install_attention(self, model, op: AttentionOp, segments, positions):
        if self.attention_mode == "native":
            raise UnsupportedModelError('attention="native" does not allow attention overrides')
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        try:
            from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
        except ImportError:
            ALL_MASK_ATTENTION_FUNCTIONS = None  # older HF keeps its native mask allocation

        reg = ALL_ATTENTION_FUNCTIONS
        key = self._impl(model)
        registries = [reg]
        if ALL_MASK_ATTENTION_FUNCTIONS is not None:
            registries.append(ALL_MASK_ATTENTION_FUNCTIONS)
        saved = [(r, key in r._local_mapping, r._local_mapping.get(key)) for r in registries]
        expected = [layer.self_attn for layer in model.model.layers]
        intercepted = []
        # C5 metadata is compact integer branch/position data; the op receives
        # it on CPU.  Hoist the host copy OUT of the per-layer wrapper: one
        # install == one batch, so the metadata is copied to host exactly once
        # per batch, never per layer/forward (I1: no repeated per-layer
        # transfers/probes; a device backend transfers it to its device once
        # per batch in its own op factory).
        seg_cpu = segments.cpu() if segments is not None else None
        pos_cpu = positions.reshape(-1).cpu() if positions is not None else None
        default_cache: dict = {}

        def skip_mask(attention_mask=None, config=None, use_vmap=False, **kwargs):
            # HF may also compose private restrictions before this boundary.
            if config is not None and config is not model.config:
                raise UnsupportedModelError("HF attention substitution requires exclusive execution")
            if (attention_mask is not None or use_vmap or kwargs.get("is_causal") is False
                    or any(kwargs.get(k) is not None for k in ("or_mask_function", "and_mask_function", "block_sequence_ids"))):
                raise UnsupportedModelError('custom HF masks require compatible causal attention="native"')

        def wrapper(module, q, k, v, attention_mask=None, dropout=0.0, scaling=None, is_causal=None,
                    softcap=None, position_ids=None, use_cache=False, output_attentions=False, **kwargs):
            # Native HF registry layout: q (B,Hq,T,D), k/v (B,Hkv,T,D); return (B,T,Hq,D).
            if len(intercepted) >= len(expected) or module is not expected[len(intercepted)]:
                raise UnsupportedModelError("HF attention override must intercept every layer exactly once in order")
            if attention_mask is not None or dropout or use_cache or output_attentions:
                raise UnsupportedModelError("unsupported residual HF mask, dropout, cache or attention output")
            if is_causal is False or (is_causal is None and getattr(module, "is_causal", True) is False):
                raise UnsupportedModelError("cannot replace noncausal attention")
            if key == "sdpa" and softcap is not None:
                raise UnsupportedModelError('SDPA softcap substitution is unsafe. Use attention="native"')
            window = self._window_for(module)
            if kwargs.pop("sliding_window", window) != window or kwargs:
                raise UnsupportedModelError(f"unsupported HF attention arguments or window: {tuple(kwargs)}")
            B, Hq, T, D = q.shape
            Hkv = k.shape[1]
            qf = q.transpose(1, 2).reshape(B * T, Hq, D)
            kf = k.transpose(1, 2).reshape(B * T, Hkv, D)
            vf = v.transpose(1, 2).reshape(B * T, Hkv, D)
            # CPU metadata keeps the op device-portable (the Torch oracle builds
            # its dense mask on CPU and moves it to q.device itself).
            if (B, T) not in default_cache:
                default_cache[B, T] = (
                    seg_cpu if seg_cpu is not None else _default_segments(B, T, "cpu"),
                    pos_cpu if pos_cpu is not None else _default_positions(B, T, "cpu"),
                )
            seg, pos = default_cache[B, T]
            # actual supplied scale; None -> native kernel default 1/sqrt(d_head). Never overridden.
            scale = scaling if scaling is not None else 1.0 / math.sqrt(D)
            out = op(qf, kf, vf, segments=seg, positions=pos, scale=scale, softcap=softcap, window=window)
            intercepted.append(module)
            return out.reshape(B, T, Hq, D), None  # registry returns (B,T,H,D)

        def verify_interception(module, args, output):
            complete = intercepted == expected
            intercepted.clear()
            if output is not None and not complete:
                raise UnsupportedModelError("HF attention override did not intercept every layer exactly once")

        hook = model.model.register_forward_hook(verify_interception, always_call=True)
        handle = saved, key, hook
        try:
            reg[key] = wrapper
            if ALL_MASK_ATTENTION_FUNCTIONS is not None:
                ALL_MASK_ATTENTION_FUNCTIONS[key] = skip_mask
            return handle
        except BaseException:
            self.restore_attention(model, handle)
            raise

    def restore_attention(self, model, handle) -> None:
        saved, key, hook = handle
        hook.remove()
        for reg, had_local, old_local in saved:
            if had_local:
                reg._local_mapping[key] = old_local
            else:
                reg._local_mapping.pop(key, None)
