"""GPT-Lab-specific glue for the C4 model adapter (benchmarks-only file).

Reference: art-test-stack/gpt-lab @ 3a2b132a442c0896edd6c2f976c3ca43e885bf5c
(inspected read-only; see src/gpt_lab/model/{gpt,layers,flash_attn,utils}.py).

Verified native facts this glue relies on (confirmed in the actual source, not
guessed from tensor rank):

- Attention tensors are ``(B, T, H, D)`` -- NOT the HF registry's
  ``(B, H, T, D)``.  ``CausalSelfAttention.forward`` builds
  ``qkv.view(B, Tq, Hq + 2*Hk, D)`` and ``flash_attn_func`` takes/returns
  ``(B, Tq, H, D)``.
- RoPE (``apply_rope``, pairwise/interleaved) and Q/K normalization
  (``self.norm(q/k)`` when ``config.norm_before_attn``) happen inside
  ``CausalSelfAttention._prepare_qkv`` BEFORE the attention call, together
  with the ResFormer value-embedding gate.  Substituting
  ``attention.flash_attn.flash_attn_func`` therefore preserves native RoPE
  and Q/K norm before kernel entry for free.
- The normal (eval, no KV cache) path calls
  ``flash_attn_func(q, k, v, dropout_p=..., window_size=window_size,
  causal=True, use_packed=...)`` with ``softmax_scale=None``, i.e. the native
  kernel default ``1/sqrt(d_head)``.  The wrapper forwards the actual supplied
  ``softmax_scale`` when present and otherwise resolves the same default --
  it never overrides a supplied scale.
- Per-layer sliding windows come from ``config._window_sizes`` as
  ``(left, right)`` tuples (``L`` = (-1, 0)); both ``validate()`` (before any
  forward) and the wrapper normalize them to the C5 LEFT-only logical window
  via :func:`flash_core_eval.model.normalize_window` (``right != 0`` ->
  ``UnsupportedModelError``; ``left < 0`` -> None; else ``int(left) + 1``
  because GPT-Lab's left distance includes its boundary key).
  GQA is native (``n_kv_heads < n_heads``).
- Head (``DenseTransformer._forward``): ``lm_head(x)`` over all positions when
  ``labels`` is given, trimmed to ``logits[..., :config.vocab_size]``, then
  ``config.softcap * tanh(logits / config.softcap)``; the labels path keeps the
  compute/autocast dtype and computes ``loss_fn(logits.float(), labels)``,
  while the generation path projects only the last position and upcasts to
  fp32.  The adapter's selected head mirrors the labels path by default and
  offers ``upcast=True`` for generation semantics.
- The trunk below re-drives the native modules of ``DenseTransformer._forward``
  in the exact native order (embeds -> optional bf16 cast -> input norm ->
  per-layer ``res_h[i]*x + res_x0[i]*x0`` -> value_embeds -> DecoderLayer ->
  final norm) so one trunk forward executes embeddings, residuals, MLP, bias
  and tied weights natively and NEVER calls ``lm_head``.

This module intentionally does not import ``gpt_lab``; detection is duck-typed
so the file stays importable without the benchmark dependency installed.
"""

from __future__ import annotations

import math
from typing import Optional

import torch

from flash_core_eval.model import (
    AttentionOp,
    Capabilities,
    ModelAdapter,
    UnsupportedModelError,
    _default_positions,
    _default_segments,
    normalize_window,
)


def is_gptlab_model(model) -> bool:
    """Duck-typed check for a GPT-Lab DenseTransformer @ 3a2b132."""
    cfg = getattr(model, "config", None)
    return (
        hasattr(model, "blocks")
        and hasattr(model, "embeds")
        and hasattr(model, "lm_head")
        and hasattr(model, "pe_cache")
        and hasattr(model, "window_sizes")
        and cfg is not None
        and hasattr(cfg, "positional_encoding")
    )


class GPTLabBackend:
    """C4 backend for GPT-Lab DenseTransformer (attn layout (B,T,H,D))."""

    attn_layout = "BTHD"
    def __init__(self, model):
        self._intercepted = None
        self._rope_checked = False
        self._packed = False
        # Trust only the native projection type, never arbitrary replacement subclasses.
        self.linear_head_type = type(model.lm_head) if type(model.lm_head).__name__ == "Linear" else None

    # -- validation / capabilities ------------------------------------ #

    @staticmethod
    def _rope_type(cfg) -> str:
        rp = dict(getattr(cfg, "rope_params", None) or {})
        # handle rope_type as well as the legacy "type" key
        return str(rp.get("rope_type", rp.get("type", "default")))

    def validate(self, model) -> None:
        cfg = model.config
        if getattr(cfg, "tf_type", "dense") != "dense":
            raise UnsupportedModelError(f"GPT-Lab tf_type={cfg.tf_type!r} rejected; only 'dense'")
        if cfg.positional_encoding != "rope":
            raise UnsupportedModelError(
                f"positional_encoding={cfg.positional_encoding!r} rejected; "
                "absolute-position modes are unsupported, only 'rope'")
        rope_type = self._rope_type(cfg)
        if rope_type != "default" or "dynamic" in rope_type:
            raise UnsupportedModelError(
                f"rope_type {rope_type!r} rejected (dynamic/length-dependent positions unsupported); "
                "only 'default' (native precompute_rope implements exactly that)")
        if getattr(cfg, "quantization", None) is not None:
            raise UnsupportedModelError(f"quantization={cfg.quantization!r} rejected")
        if cfg.attn_impl in ("torch", "raw"):
            raise UnsupportedModelError(f"attn_impl={cfg.attn_impl!r} rejected (native separate-call path raises)")
        if cfg.softcap is None or float(cfg.softcap) <= 0:
            raise UnsupportedModelError(f"softcap={cfg.softcap!r} rejected (native applies softcap*tanh(x/softcap))")
        if int(cfg.max_context) < 1:
            raise UnsupportedModelError("max_context must be positive")
        if not isinstance(model.pe_cache, torch.Tensor) or len(model.pe_cache) < cfg.max_context:
            raise UnsupportedModelError("GPT-Lab RoPE cache does not cover the model context")
        for block in model.blocks:
            attn = block.attention
            if not callable(getattr(getattr(attn, "flash_attn", None), "flash_attn_func", None)):
                raise UnsupportedModelError("GPT-Lab attention module without flash_attn.flash_attn_func")
        # normalize every native (left, right) window BEFORE any forward:
        # GPT-Lab windows have right == 0, including the full-attention sentinel.
        for w in model.window_sizes:
            normalize_window(tuple(w))
            if w[1] != 0:
                raise UnsupportedModelError(f"GPT-Lab attention window right={w[1]} != 0")

    def capabilities(self, model) -> Capabilities:
        cfg = model.config
        return Capabilities(
            positional="rope",
            rope_type=self._rope_type(cfg),
            native_scale=None,  # native passes softmax_scale=None -> kernel default 1/sqrt(d_head); resolved per call
            logits_softcap=float(cfg.softcap),
            attention_softcap=None,  # GPT-Lab attention has no softcap
            sliding_window=any(w[0] != -1 for w in model.window_sizes),
            gqa=int(cfg.n_kv_heads) != int(cfg.n_heads),
            qk_norm=bool(cfg.norm_before_attn),
            head_bias=model.lm_head.bias is not None,
            head_dtype=model.lm_head.weight.dtype,
            tied_embeddings=bool(model.lm_head.weight is model.embeds.weight),
            max_context=int(cfg.max_context),
            attn_layout=self.attn_layout,
            attn_impl=str(cfg.attn_impl),
        )

    # -- trunk / head / loss ------------------------------------------- #

    def compute_dtype(self, model) -> torch.dtype:
        return model.pe_cache.dtype

    @staticmethod
    def _rope_cache(model, positions: Optional[torch.Tensor], T: int) -> torch.Tensor:
        pe = model.pe_cache
        if positions is None:
            return pe[:T]  # native path: physical positions 0..T-1
        pos = positions.to(pe.device)
        B = pos.shape[0]
        if B == 1:
            return pe[pos[0]]  # packed single row with branch-local logical positions
        ar = torch.arange(T, device=pe.device)
        if bool((pos == ar.unsqueeze(0)).all()):
            return pe[:T]  # uniform arange rows == native path
        raise UnsupportedModelError(
            "per-row custom positions require batch size 1 (packed) or uniform arange rows")

    def trunk(self, model, input_ids: torch.Tensor, positions: Optional[torch.Tensor]) -> torch.Tensor:
        """One native trunk forward (mirrors DenseTransformer._forward up to the
        final norm, minus the lm_head call) -> (B, T, D)."""
        config = model.config
        if input_ids.dtype != torch.long:
            input_ids = input_ids.long()
        B, T = input_ids.shape
        device_type = input_ids.device.type
        compute_dtype = (torch.get_autocast_dtype(device_type) if torch.is_autocast_enabled(device_type)
                         else model.pe_cache.dtype)
        x = model.embeds(input_ids)
        if compute_dtype == torch.bfloat16:
            x = x.to(torch.bfloat16)
        rope_cache = self._rope_cache(model, positions, T)  # positional_encoding == "rope" (validated)
        x = model.norm(x)
        x0 = x
        check_rope = self._packed and not self._rope_checked

        def verify_cache(module, args, kwargs):
            if kwargs.get("rope_cache") is not rope_cache:
                raise UnsupportedModelError("GPT-Lab attention bypassed packed RoPE cache")
            self._intercepted.append("rope")

        for i, layer in enumerate(model.blocks, 0):
            x = model.res_h[i] * x + model.res_x0[i] * x0
            ve = None
            if str(i) in model.value_embeds:
                ve = model.value_embeds[str(i)](input_ids).to(x.dtype)
            hook = layer.attention.register_forward_pre_hook(verify_cache, with_kwargs=True) if check_rope else None
            try:
                x, _ = layer(x, value_embeds=ve, rope_cache=rope_cache, window_size=model.window_sizes[i],
                             kv_cache=None, attn_mask=None, return_attn_weights=False)
            finally:
                if hook is not None:
                    hook.remove()
            if self._intercepted is not None:
                expected = ["rope", layer.attention] if check_rope else [layer.attention]
                if self._intercepted != expected:
                    raise UnsupportedModelError("GPT-Lab did not intercept the expected RoPE and attention calls")
                self._intercepted.clear()
        if check_rope:
            self._rope_checked = True
        x = model.norm(x)
        return x

    def head(self, model, hidden_sel: torch.Tensor, *, upcast: bool = False) -> torch.Tensor:
        config = model.config
        logits = model.lm_head(hidden_sel)  # native Linear casts weight to hidden dtype
        logits = logits[..., :config.vocab_size]  # trim padded vocabulary
        softcap = config.softcap
        logits = softcap * torch.tanh(logits / softcap)  # native logits softcap, before any fp32 upcast
        if upcast:
            logits = logits.float()  # native generation-path (labels=None) output dtype
        return logits

    # -- attention substitution ---------------------------------------- #

    def install_attention(self, model, op: AttentionOp, segments, positions):
        saved = []
        intercepted = []
        seg = segments.cpu() if segments is not None else None
        pos = positions.reshape(-1).cpu() if positions is not None else None
        implicit_shape = tuple(positions.shape) if positions is not None else None
        if seg is None and positions is not None:
            seg = _default_segments(positions.shape[0], positions.shape[1], "cpu")
        for block in model.blocks:
            attn = block.attention
            ns = attn.flash_attn  # per-module SimpleNamespace; mutating it cannot leak elsewhere
            orig = ns.flash_attn_func

            def wrapper(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False,
                        window_size=(-1, -1), *, _attn=attn, **kwargs):
                nonlocal seg, pos, implicit_shape
                intercepted.append(_attn)
                # Native GPT-Lab layout: q (B,T,Hq,D), k/v (B,T,Hkv,D); return (B,T,Hq,D).
                B, T, Hq, D = q.shape
                Hkv = k.shape[2]
                qf = q.reshape(B * T, Hq, D).contiguous()
                kf = k.reshape(B * T, Hkv, D).contiguous()
                vf = v.reshape(B * T, Hkv, D).contiguous()
                # C5 metadata (compact integer branch/position data) on CPU: the
                # Torch oracle builds its dense mask on CPU and moves it to
                # q.device itself, keeping the op device-portable.
                if implicit_shape != (B, T):
                    if segments is None:
                        seg = _default_segments(B, T, "cpu")
                    if positions is None:
                        pos = _default_positions(B, T, "cpu")
                    implicit_shape = (B, T)
                # actual supplied scale; None -> native kernel default 1/sqrt(d_head). Never overridden.
                scale = softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(D)
                # C5 left-only window: native (left, right) normalized (right != 0 rejected in validate)
                window_raw = tuple(window_size) if window_size is not None else None
                window = normalize_window(window_raw)
                if window is not None:
                    window += 1  # native left distance is inclusive, C5 counts keys
                out = op(qf, kf, vf, segments=seg, positions=pos, scale=scale, softcap=None, window=window)
                return out.reshape(B, T, Hq, D)

            ns.flash_attn_func = wrapper
            saved.append((ns, "flash_attn_func", orig))
        self._packed = segments is not None
        self._intercepted = intercepted
        return saved

    def restore_attention(self, model, handle) -> None:
        self._intercepted = None
        self._packed = False
        for ns, attr, orig in handle:
            setattr(ns, attr, orig)


def gptlab_adapter(model, tokenizer, **kwargs) -> ModelAdapter:
    """Build a C4 ModelAdapter for an in-memory GPT-Lab DenseTransformer."""
    if not is_gptlab_model(model):
        raise UnsupportedModelError("not a GPT-Lab DenseTransformer (see is_gptlab_model)")
    if not isinstance(tokenizer, GPTLabTokenizer) and callable(getattr(tokenizer, "encode_batch", None)):
        tokenizer = GPTLabTokenizer(tokenizer)
    return ModelAdapter(model, tokenizer, backend=GPTLabBackend(model), **kwargs)


class GPTLabTokenizer:
    """Use GPT-Lab's native batch encoding through the stock preparation protocol."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)

    @property
    def enc(self):
        return self.tokenizer.main

    def get_bos_token_id(self):
        from flash_core_eval.data import get_bos_token_id
        return get_bos_token_id(self.tokenizer)

    def __call__(self, texts, prepend=None):
        if prepend != self.get_bos_token_id():
            raise ValueError("GPT-Lab preparation requires its native BOS")
        return self.tokenizer.encode_batch(texts, prepend_bos=True)
