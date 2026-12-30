"""Bounded ordinary and contiguous shared-prefix layouts for CORE evaluation.

Ordinary rows right-pad beyond every real causal position.
Packed rows share only their actual cropped same-question prefix, stored once.
Other questions remain independent. Segments [start, end, prefix_len] partition
the physical buffer. A sharing branch sees root [0, prefix_len) and its own
segment. A prefix_len of zero denotes an independent segment. Positions remain logical
and branch-local, with predictor/target mapping supplied by score_map.

Limits count expanded option rows. Logical context and physical packed width
are bounded separately. Planners record crop and row-width metadata. Loss of
the first scored predictor empties the whole span.
See Row, OrdinaryBatch, PackedBatch and the public planners for their fields.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Sequence

import torch

MAX_ROWS_PER_FORWARD = 4
MAX_LOGICAL_CONTEXT = 258

KINDS = ("mc", "schema", "lm")


def _default_segments(B: int, T: int, device=None) -> torch.Tensor:
    """Ordinary rows are isolated segments with no shared prefix."""
    return torch.tensor([[i * T, (i + 1) * T, 0] for i in range(B)], dtype=torch.int32, device=device)


def _default_positions(B: int, T: int, device=None) -> torch.Tensor:
    return torch.arange(T, dtype=torch.int64, device=device).repeat(B)


class LayoutError(ValueError):
    """Rows or limits violate the layout contract."""


class PackedTooWide(LayoutError):
    """A packed batch would exceed the physical width bound."""


@dataclass(frozen=True)
class Row:
    """One flattened prepared row (C2): a (question, option) pair for mc/schema
    or a single LM continuation row.

    ``score_start``/``score_end`` are the declared scored span ``[start, end)``
    in row coordinates.  The predictor of token ``i`` is ``i - 1``; therefore a
    non-empty span must satisfy ``score_start >= 1`` so position 0 never
    predicts a negative index.  An empty span (``score_start == score_end``)
    scores nothing.
    """

    question_id: str
    option: int
    kind: str
    token_ids: Sequence[int]
    score_start: int
    score_end: int
    gold: int = 0
    task: str = ""
    cropped: bool = False

    def __post_init__(self) -> None:
        ids = tuple(int(t) for t in self.token_ids)
        if not ids:
            raise LayoutError("row must contain at least one token")
        if self.kind not in KINDS:
            raise LayoutError(f"unknown row kind {self.kind!r}; expected one of {KINDS}")
        n = len(ids)
        s, e = int(self.score_start), int(self.score_end)
        if not 1 <= s <= e <= n:
            raise LayoutError(
                f"invalid score span [{s}, {e}) for a row of length {n}: "
                "need 1 <= score_start <= score_end <= len(token_ids) "
                "(position 0 never predicts a negative index)"
            )
        object.__setattr__(self, "token_ids", ids)
        object.__setattr__(self, "score_start", s)
        object.__setattr__(self, "score_end", e)
        object.__setattr__(self, "option", int(self.option))
        object.__setattr__(self, "gold", int(self.gold))

    @property
    def length(self) -> int:
        return len(self.token_ids)

    @property
    def scorable(self) -> bool:
        return self.score_end > self.score_start


@dataclass(frozen=True)
class RowMeta:
    """Per flattened-row metadata carried by every batch."""

    question_id: str
    option: int
    kind: str
    gold: int
    task: str
    cropped: bool
    original_length: int
    score_start: int  # effective (post-crop) span in row coordinates
    score_end: int
    segment: int  # packed: index into segments; ordinary: row index


@dataclass
class OrdinaryBatch:
    """Right-padded cross-question batch of flattened rows."""

    input_ids: torch.Tensor  # (R, W) int32, right-padded with pad_token_id
    positions: torch.Tensor  # (R, W) int32; pads get `length` (never causally visible)
    attention_mask: torch.Tensor  # (R, W) bool, True = real token
    score_spans: torch.Tensor  # (R, 2) int32 effective spans in row coordinates
    row_meta: list[RowMeta]
    width: int  # physical padded width W, recorded separately from logical tokens
    logical_tokens: int  # sum of real row lengths
    pad_token_id: int
    max_rows: int
    max_tokens: int
    max_context: int

    @property
    def n_rows(self) -> int:
        return self.input_ids.shape[0]

    @property
    def row_map(self) -> list[tuple[str, int]]:
        """Flattened row -> (question_id, option)."""
        return [(m.question_id, m.option) for m in self.row_meta]


@dataclass
class _PromptBatch(OrdinaryBatch):
    """Native rows, some representing several options at one predictor."""

    options: tuple[Row, ...]
    collapsed: set[str]


@dataclass
class PackedBatch:
    """Contiguous shared-prefix packed batch (C3).

    The public planner emits legacy [start, end, prefix_len] segments.
    The multi-root planner adds the branch's root segment index (-1 for an
    independent segment). Scores retain their original spans. An omitted
    terminal target has packed index -1 and its token comes from _source_rows.
    """

    input_ids: torch.Tensor  # (T,) int32
    positions: torch.Tensor  # (T,) int32 branch-local logical positions
    segments: torch.Tensor  # (S, 3 or 4) int32
    score_map: list[torch.Tensor]  # per row: (M, 2) int32 (predictor, target)
    row_meta: list[RowMeta]
    row_segment: torch.Tensor  # (R,) int32 segment index per flattened row
    prefix_len: int  # legacy root length, or maximum root length in a multi-root batch
    physical_width: int  # T, recorded separately from logical context
    logical_context: int  # max logical position + 1
    max_rows: int
    max_context: int
    max_width: int
    _source_rows: tuple[Row, ...] = ()  # full rows when physical predictor-only execution omits suffixes

    @property
    def n_rows(self) -> int:
        return len(self.row_meta)

    @property
    def n_segments(self) -> int:
        return int(self.segments.shape[0])

    @property
    def row_map(self) -> list[tuple[str, int]]:
        return [(m.question_id, m.option) for m in self.row_meta]


def _crop_span(n: int, s: int, e: int, max_context: int) -> tuple[int, int, int, int]:
    """Stock crop: keep the last ``max_context`` tokens, shift the span.

    Returns ``(new_len, s, e, cropped)``.  If the predictor of the first
    scored token does not survive (``s < 1`` after the shift) the span is
    stored empty at 1 (explicitly unscorable), never silently scored.
    """
    cropped = 0
    if n > max_context:
        shift = n - max_context
        n = max_context
        s -= shift
        e -= shift
        cropped = 1
    if s < 1 or e < s:
        s = e = 1
    return n, s, e, cropped


def _crop_row(row: Row, max_context: int) -> Row:
    """Left-crop a row to ``max_context`` tokens, keeping the scored tail.

    If the first scored token loses its predictor, empty the whole span,
    matching preparation. The crop is recorded, never silent.
    """
    if row.length <= max_context:
        return row
    n, s, e, _ = _crop_span(row.length, row.score_start, row.score_end, max_context)
    ids = row.token_ids[-n:]
    return Row(
        question_id=row.question_id,
        option=row.option,
        kind=row.kind,
        token_ids=ids,
        score_start=s,
        score_end=e,
        gold=row.gold,
        task=row.task,
        cropped=True,
    )


def _common_prefix_len(seqs: Sequence[Sequence[int]]) -> int:
    if not seqs:
        return 0
    pl = 0
    for toks in zip(*seqs):
        if len(set(toks)) == 1:
            pl += 1
        else:
            break
    return pl


def _chunks(items: Sequence, size: int) -> Iterator[Sequence]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def _check_limits(max_rows: int, max_context: int) -> None:
    if max_rows < 1:
        raise LayoutError(f"max_rows must be >= 1, got {max_rows}")
    if max_context < 1:
        raise LayoutError(f"max_context must be >= 1, got {max_context}")


def plan_ordinary(
    rows: Sequence[Row],
    max_rows: int = MAX_ROWS_PER_FORWARD,
    max_tokens: int = 1024,
    *,
    max_context: int = MAX_LOGICAL_CONTEXT,
    pad_token_id: int = 0,
    max_physical_tokens: int | None = None,
    _input_limits=None, _expanded_limit=None, _prompts=None,
) -> list[OrdinaryBatch]:
    """Plan ordinary cross-question batches over flattened rows.

    Greedy, stable (input order preserved).  Each batch holds at most
    ``max_rows`` rows and at most ``max_tokens`` logical tokens; the padded
    physical width ``W`` is bounded by ``max_tokens`` and recorded separately.
    A single row longer than ``min(max_context, max_tokens)`` is cropped to
    that bound and recorded as ``cropped`` (limits are never silently
    disabled).  Oversize questions are split across microbatches; reassemble
    them with :func:`question_row_index`.
    """
    _check_limits(max_rows, max_context)
    if max_tokens < 1:
        raise LayoutError(f"max_tokens must be >= 1, got {max_tokens}")
    row_cap = min(max_context, max_tokens)
    prepped: list[tuple[int, Row]] = []
    for r in rows:
        if not isinstance(r, Row):
            raise LayoutError(f"expected Row, got {type(r).__name__}")
        if max_physical_tokens is not None and min(r.length, max_context) > max_physical_tokens:
            raise LayoutError("physical token budget cannot fit the cropped input")
        prepped.append((r.length, _crop_row(r, row_cap)))

    batches: list[OrdinaryBatch] = []
    cur: list[tuple[int, Row]] = []
    cur_tokens = width = expanded = 0
    limit = max_rows
    for item in prepped:
        r = item[1]
        next_width = max(width, r.length)
        physical_overflow = (max_physical_tokens is not None and
                             (len(cur) + 1) * next_width > max_physical_tokens)
        size = len(_prompts[r.question_id]) if _prompts and r.question_id in _prompts else 1
        cap = _input_limits[r.question_id] if _input_limits else max_rows
        if cur and (len(cur) + 1 > min(limit, cap) or cur_tokens + r.length > max_tokens
                    or physical_overflow or (_expanded_limit and expanded + size > _expanded_limit)):
            batches.append(_make_ordinary(cur, max_rows, max_tokens, max_context, pad_token_id))
            cur, cur_tokens, next_width = [], 0, r.length
            limit, expanded = max_rows, 0
        limit = min(limit, cap)
        expanded += size
        width = next_width
        cur.append(item)
        cur_tokens += r.length
    if cur:
        batches.append(_make_ordinary(cur, max_rows, max_tokens, max_context, pad_token_id))
    return batches


def _plan_length_aware(rows, **kwargs):
    maxima = {}
    for row in rows:
        maxima[row.question_id] = max(maxima.get(row.question_id, 0), min(row.length, kwargs["max_context"]))
    return plan_ordinary(sorted(rows, key=lambda row: maxima[row.question_id]), **kwargs)


def _by_question(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row.question_id, []).append(row)
    return groups


def _can_collapse(rows):
    first = rows[0]
    prefix = first.token_ids[:first.score_start]
    return len(rows) > 1 and first.kind in ("mc", "schema") and all(
        r.kind == first.kind and r.score_end == r.score_start + 1 and
        r.token_ids[:r.score_start] == prefix for r in rows)


def _plan_prompt_only(rows, *, max_rows, max_context, max_tokens=1024, pad_token_id=0,
                      max_physical_tokens=None, expanded_limit=None, _input_limits=None):
    """Collapse eligible choices and pool their predictors with other causal rows."""
    inputs, prompts, originals = [], {}, {}
    for qid, members in _by_question(rows).items():
        clipped = [_crop_row(r, max_context) for r in members]
        if not _can_collapse(clipped) or (expanded_limit and len(members) > expanded_limit):
            originals.update(((qid, r.option), r) for r in clipped)
            inputs.extend(members)
            continue
        first = clipped[0]
        prefix = first.token_ids[:first.score_start]
        prompts[qid] = list(zip(clipped, (r.length for r in members)))
        inputs.append(Row(qid, first.option, first.kind, prefix, len(prefix), len(prefix),
                          first.gold, first.task, first.cropped))

    batches = _plan_length_aware(inputs, max_rows=max_rows, max_context=max_context,
                                max_tokens=max_tokens, pad_token_id=pad_token_id,
                                max_physical_tokens=max_physical_tokens, _input_limits=_input_limits,
                                _expanded_limit=expanded_limit, _prompts=prompts)
    for i, batch in enumerate(batches):
        collapsed = {m.question_id for m in batch.row_meta if m.question_id in prompts}
        if not collapsed:
            continue
        options, metadata = [], []
        for r, meta in enumerate(batch.row_meta):
            if meta.question_id in collapsed:
                for option, length in prompts[meta.question_id]:
                    options.append(option)
                    metadata.append(_row_meta(option, length, r))
            else:
                options.append(originals[meta.question_id, meta.option])
                metadata.append(meta)
        fields = vars(batch).copy()
        fields.update(row_meta=metadata,
                      score_spans=torch.tensor([(m.score_start, m.score_end) for m in metadata], dtype=torch.int32))
        batches[i] = _PromptBatch(**fields, options=tuple(options), collapsed=collapsed)
    return batches


def _row_meta(row: Row, original_length: int, segment: int) -> RowMeta:
    return RowMeta(question_id=row.question_id, option=row.option, kind=row.kind,
                   gold=row.gold, task=row.task, cropped=row.cropped,
                   original_length=original_length, score_start=row.score_start,
                   score_end=row.score_end, segment=segment)


def _make_ordinary(prepped, max_rows, max_tokens, max_context, pad_token_id) -> OrdinaryBatch:
    return _ordinary_batch(
        [r.token_ids for _, r in prepped], [r.length for _, r in prepped],
        [_row_meta(r, original_length, i) for i, (original_length, r) in enumerate(prepped)],
        max_rows, max_tokens, max_context, pad_token_id,
    )


def _ordinary_batch(token_rows, lengths, row_meta, max_rows, max_tokens, max_context, pad_token_id) -> OrdinaryBatch:
    """Collate validated, cropped token sequences or tensor views without owning them."""
    n, width = len(lengths), max(lengths)
    input_ids = torch.full((n, width), int(pad_token_id), dtype=torch.int32)
    positions = torch.arange(width, dtype=torch.int32).repeat(n, 1)
    mask = torch.zeros((n, width), dtype=torch.bool)
    for i, tokens in enumerate(token_rows):
        input_ids[i, :lengths[i]] = torch.as_tensor(tokens, dtype=torch.int32)
        mask[i, :lengths[i]] = True
    spans = torch.tensor([(m.score_start, m.score_end) for m in row_meta], dtype=torch.int32)
    return OrdinaryBatch(
        input_ids=input_ids, positions=positions, attention_mask=mask, score_spans=spans,
        row_meta=row_meta, width=width, logical_tokens=sum(lengths), pad_token_id=int(pad_token_id),
        max_rows=max_rows, max_tokens=max_tokens, max_context=max_context,
    )


def pack_shared_prefix(
    rows: Sequence[Row],
    *,
    max_rows: int = MAX_ROWS_PER_FORWARD,
    max_context: int = MAX_LOGICAL_CONTEXT,
    max_width: int = 4096,
) -> PackedBatch:
    """Pack ``rows`` into one contiguous shared-prefix :class:`PackedBatch`.

    The largest same-question group (ties: longer common prefix) shares its
    actual cropped token prefix, stored once at packed positions
    ``[0, prefix_len)``; all other rows become independent rows
    (``prefix_len == 0``) and stay isolated from the group and each other.
    Sharing is only used within one ``question_id`` — sharing across questions
    is not semantically valid.

    Raises :class:`LayoutError` if there are more than ``max_rows`` rows and
    :class:`PackedTooWide` if the physical width would exceed ``max_width``.
    """
    _check_limits(max_rows, max_context)
    if max_width < 1:
        raise LayoutError(f"max_width must be >= 1, got {max_width}")
    if len(rows) > max_rows:
        raise LayoutError(
            f"pack_shared_prefix got {len(rows)} rows but max_rows={max_rows} "
            "(limit counts expanded options); split the question across microbatches"
        )
    prepped: list[tuple[int, Row]] = []
    for r in rows:
        if not isinstance(r, Row):
            raise LayoutError(f"expected Row, got {type(r).__name__}")
        prepped.append((r.length, _crop_row(r, max_context)))
    return _pack_prepared(prepped, max_rows, max_context, max_width)


def _pack_prepared(prepped, max_rows, max_context, max_width, max_inputs=None) -> PackedBatch:
    # Choose the shareable group: same question_id, >= 2 rows, common prefix >= 1.
    groups: dict[str, list[int]] = {}
    for i, (_, r) in enumerate(prepped):
        groups.setdefault(r.question_id, []).append(i)
    prefix_len = 0
    group_idx: list[int] = []
    for idxs in groups.values():
        if len(idxs) < 2:
            continue
        pl = _common_prefix_len([prepped[i][1].token_ids for i in idxs])
        if pl >= 1 and (len(idxs), pl) > (len(group_idx), prefix_len):
            prefix_len, group_idx = pl, idxs
    shared = set(group_idx)
    blocks = [(group_idx, prefix_len)] if prefix_len else []
    blocks.extend(([i], 0) for i in range(len(prepped)) if i not in shared)
    if max_inputs is not None and len(blocks) > max_inputs:
        raise PackedTooWide(f"packed inputs exceed batch_size={max_inputs}")
    return _assemble_packed(prepped, blocks, max_rows, max_context, max_width)


def _assemble_packed(prepped, blocks, max_rows, max_context, max_width, *, multiple=False, omit_suffix=False):
    logical_context = max((r.length for _, r in prepped), default=0)
    stops = [r.score_end - 1 if omit_suffix and r.scorable else r.length for _, r in prepped]
    width = sum(stops) - sum((len(indices) - 1) * prefix_len for indices, prefix_len in blocks)
    if width > max_width:
        raise PackedTooWide(f"packed physical width {width} exceeds max_width={max_width}")
    segments, input_ids, positions, row_segment, score_map, meta, source_rows = [], [], [], [], [], [], []

    def emit(tokens, prefix_len, root):
        start = len(input_ids)
        segments.append([start, start + len(tokens), prefix_len] + ([root] if multiple else []))
        input_ids.extend(tokens)
        positions.extend(range(prefix_len, prefix_len + len(tokens)))

    for indices, prefix_len in blocks:
        root_start = len(input_ids)
        root = -1
        if prefix_len:
            root = len(segments)
            emit(prepped[indices[0]][1].token_ids[:prefix_len], 0, -1)
        for i in indices:
            orig_len, row = prepped[i]
            seg_idx = len(segments)
            start = len(input_ids)
            stop = stops[i]
            emit(row.token_ids[prefix_len:stop], prefix_len, root)
            row_segment.append(seg_idx)

            def mapping(j):
                return root_start + j if j < prefix_len else start + j - prefix_len

            sm = [[mapping(t - 1), mapping(t) if t < stop else -1] for t in range(row.score_start, row.score_end)]
            score_map.append(torch.tensor(sm, dtype=torch.int32).reshape(-1, 2))
            meta.append(_row_meta(row, orig_len, seg_idx))
            if omit_suffix:
                source_rows.append(row)

    return PackedBatch(
        input_ids=torch.tensor(input_ids, dtype=torch.int32),
        positions=torch.tensor(positions, dtype=torch.int32),
        segments=torch.tensor(segments, dtype=torch.int32).reshape(-1, 4 if multiple else 3),
        score_map=score_map,
        row_meta=meta,
        row_segment=torch.tensor(row_segment, dtype=torch.int32),
        prefix_len=max((prefix for _, prefix in blocks), default=0),
        physical_width=width,
        logical_context=logical_context,
        max_rows=max_rows,
        max_context=max_context,
        max_width=max_width,
        _source_rows=tuple(source_rows),
    )


def _packed_cost(rows, share, omit_suffix):
    """Return shared tokens, physical positions, independent roots and longest path."""
    lengths = [r.score_end - 1 if omit_suffix and r.scorable else r.length for r in rows]
    prefix = 0
    if share and len(rows) > 1:
        prefix = min(_common_prefix_len([r.token_ids for r in rows]), min(lengths))
    return prefix, sum(lengths) - (len(rows) - 1) * prefix, 1 if prefix else len(rows), max(lengths)


def _plan_multi_prefix(
    rows: Sequence[Row], *, max_rows: int, max_context: int, max_width: int,
    omit_suffix: bool = True, share: bool = True, max_inputs: int | None = None, input_limits=None,
) -> list[PackedBatch]:
    """Pack complete question groups once; fixed-input batches never silently split."""
    _check_limits(max_rows, max_context)
    groups: dict[str | int, list[tuple[int, Row]]] = {}
    for i, row in enumerate(rows):
        key = row.question_id if share else i
        groups.setdefault(key, []).append((row.length, _crop_row(row, max_context)))

    batches, blocks, pending = [], [], []
    physical = inputs = 0
    limit = max_inputs or max_rows

    def flush():
        if pending:
            batches.append(_assemble_packed(pending, blocks, max_rows, max_context, max_width,
                                            multiple=True, omit_suffix=omit_suffix))
            pending.clear()
            blocks.clear()

    for qid, members in groups.items():
        prefix, unique, roots, _ = _packed_cost([row for _, row in members], share, omit_suffix)
        cap = input_limits[members[0][1].question_id] if input_limits else max_inputs or max_rows
        if roots > cap:
            raise PackedTooWide(f"complete question {qid!r} needs {roots} inputs at batch_size={cap}")
        if (len(pending) + len(members) > max_rows or physical + unique > max_width or
                inputs + roots > min(limit, cap)):
            flush()
            physical = inputs = 0
            limit = max_inputs or max_rows
            if len(members) > max_rows or unique > max_width:
                raise PackedTooWide(f"complete question {qid!r} exceeds its row or token capacity")
        limit = min(limit, cap)
        blocks.append((range(len(pending), len(pending) + len(members)), prefix))
        pending.extend(members)
        inputs += roots
        physical += unique
    flush()
    return batches


def plan_packed(
    rows: Sequence[Row],
    *,
    max_rows: int = MAX_ROWS_PER_FORWARD,
    max_context: int = MAX_LOGICAL_CONTEXT,
    max_width: int = 4096,
    max_tokens: int | None = None,
    _refill: bool = False,
    _max_inputs: int | None = None, _input_limits=None,
) -> list[PackedBatch]:
    """Plan packed batches over all flattened rows.

    Questions are processed in first-appearance order; rows of different
    questions may share one forward (one question shares its prefix, the rest
    ride along as isolated independent rows).  Oversize questions are split
    across microbatches — reassemble with :func:`question_row_index`.
    """
    _check_limits(max_rows, max_context)
    by_q: dict[str, list[Row]] = {}
    for r in rows:
        if not isinstance(r, Row):
            raise LayoutError(f"expected Row, got {type(r).__name__}")
        by_q.setdefault(r.question_id, []).append(_crop_row(r, max_context))

    batches: list[PackedBatch] = []
    pending: list[Row] = []
    pending_batch = None
    limit = _max_inputs
    for qid, group in by_q.items():
        cap = _input_limits[qid] if _input_limits else _max_inputs
        for chunk in _chunks(group, max_rows):
            candidate = pending + list(chunk)
            if len(candidate) <= max_rows and (
                max_tokens is None or sum(r.length for r in candidate) <= max_tokens
            ):
                try:
                    packed = _pack_prepared([(r.length, r) for r in candidate],
                                            max_rows, max_context, max_width, min(limit, cap) if cap else None)
                    if cap:
                        limit = min(limit, cap)
                    pending, pending_batch = candidate, packed
                    continue
                except PackedTooWide:
                    pass
            if pending_batch is not None:
                batches.append(pending_batch)
            pending, pending_batch = [], None
            limit = cap
            packed_chunks = _pack_chunk(list(chunk), max_rows, max_context, max_width, max_tokens, cap)
            if _refill and len(packed_chunks) == 1 and (max_tokens is None or sum(r.length for r in chunk) <= max_tokens):
                pending, pending_batch = list(chunk), packed_chunks[0]
            else:
                batches.extend(packed_chunks)
    if pending_batch is not None:
        batches.append(pending_batch)
    return batches


def _pack_chunk(
    chunk: list[Row],
    max_rows: int,
    max_context: int,
    max_width: int,
    max_tokens: int | None,
    max_inputs: int | None,
) -> list[PackedBatch]:
    """Pack one question chunk, splitting further to respect both budgets."""
    if len(chunk) == 1 and max_tokens is not None and chunk[0].length > max_tokens:
        chunk = [_crop_row(chunk[0], max_tokens)]
    try:
        if max_tokens is not None and sum(r.length for r in chunk) > max_tokens:
            raise PackedTooWide(f"logical tokens exceed max_tokens={max_tokens}")
        return [_pack_prepared([(r.length, r) for r in chunk], max_rows, max_context, max_width, max_inputs)]
    except PackedTooWide:
        if len(chunk) == 1:
            raise
        mid = len(chunk) // 2
        return _pack_chunk(chunk[:mid], max_rows, max_context, max_width, max_tokens, max_inputs) + _pack_chunk(
            chunk[mid:], max_rows, max_context, max_width, max_tokens, max_inputs
        )


def question_row_index(batches: Sequence) -> dict[str, list[tuple[int, int]]]:
    """Microbatch reassembly map: question_id -> [(batch_idx, row_idx), ...].

    Works for both :class:`OrdinaryBatch` and :class:`PackedBatch` lists; an
    oversize question split across microbatches is reassembled by collecting
    all its ``(batch, row)`` entries.
    """
    index: dict[str, list[tuple[int, int]]] = {}
    for b, batch in enumerate(batches):
        for r, m in enumerate(batch.row_meta):
            index.setdefault(m.question_id, []).append((b, r))
    return index
