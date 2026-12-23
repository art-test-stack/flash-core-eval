"""Optional stratified sampling estimates and population-weighted CORE."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence, Mapping, TYPE_CHECKING

if TYPE_CHECKING:
    from . import data as D
    from .results import TaskAggregate

def _validate_alpha(alpha: float) -> float:
    from .results import EvaluatorError
    alpha = float(alpha)
    if not math.isfinite(alpha) or alpha < 0:
        raise EvaluatorError(f"alpha must be finite and >= 0, got {alpha}")
    return alpha


def task_weights(n_ts: Mapping[str, int], alpha: float, tasks: Sequence[str]) -> dict[str, float]:
    """``w_t(alpha) = N_t^alpha / sum_j(N_j^alpha)`` over the explicitly given
    task set (the evaluated tasks).  ``N_t`` is the FULL population size from
    verified metadata (manifest/sidecar) — never a sample count.  ``alpha=0``
    gives equal-task weights 1/|tasks|; ``alpha=1`` population-weighted."""
    from .results import EvaluatorError
    alpha = _validate_alpha(alpha)
    sel = list(tasks)
    if not sel:
        raise EvaluatorError("task_weights needs a non-empty task set")
    raw = {t: (1.0 if alpha == 0.0 else float(n_ts.get(t, 0)) ** alpha) for t in sel}
    s = sum(raw.values())
    if not s > 0:
        raise EvaluatorError(f"degenerate weights: sum N_t^{alpha} == 0 over {sel}")
    return {t: raw[t] / s for t in sel}


def weighted_core_alpha(
    per_task: Mapping[str, TaskAggregate], alpha: float
) -> tuple[float, dict[str, float]]:
    """Opt-in weighted CORE ``C_alpha = sum_t w_t c_t`` over the explicitly
    EVALUATED task set (``n_evaluated > 0``), with ``w_t(alpha)`` from
    :func:`task_weights` using manifest population sizes ``N_t``.

    ``alpha=0`` reproduces the standard equal-task CORE; ``alpha=1`` is
    population-weighted centered CORE.  Pure post-processing of per-task
    results — no inference.  Returns ``(C_alpha, weights)``.
    """
    alpha = _validate_alpha(alpha)
    ev = [t for t, ta in per_task.items() if ta.n_evaluated > 0]
    if not ev:
        return float("nan"), {}
    w = task_weights({t: per_task[t].N_t for t in ev}, alpha, ev)
    c = float(sum(w[t] * per_task[t].c_t for t in ev))
    return c, w


@dataclass
class StratumReport:
    """Per-stratum counts and estimate for one task (R2)."""

    stratum: int
    N_th: int          # full stratum population (verified metadata, not sample)
    n_selected: int    # planned by the cap (ranks <= min(cap, N_t))
    n_evaluated: int   # actually scored
    n_correct: int
    n_skipped: int     # selected but unscorable (crop) — breaks the fixed-n design
    a_hat_th: float    # stratum accuracy = n_correct / n_evaluated (nan if none)


@dataclass
class StratifiedTaskReport:
    """Per-task stratified estimate (R2 opt-in protocol)."""

    task: str
    kind: str
    N_t: int                 # full task population (manifest, verified vs sidecar)
    b_t: float               # stock random baseline
    strata: list[StratumReport]
    n_selected: int
    n_evaluated: int
    n_correct: int
    n_skipped: int
    raw_a_t: float           # plain sample accuracy n_correct/n_evaluated (provenance)
    a_hat_t: float           # stratified estimate sum_h (N_th/N_t) a_hat_th (partial if incomplete)
    c_t: float               # centered (a_hat_t - b_t)/(1 - b_t)
    coverage: float          # sum of N_th over cap-covered strata / N_t
    complete: bool           # every stratum cap-covered and evaluated
    missing_strata: list[int]    # selected but not evaluated (skipped)
    uncovered_strata: list[int]  # not entered by the cap (cap too small for full coverage)
    var_a: float             # finite-population Var(a_hat_t); nan when not estimable
    var_reason: str          # "" when estimable


@dataclass
class StratifiedReport:
    """R2 opt-in stratified protocol report (estimation uncertainty only — NOT
    numerical kernel drift, NOT model-to-model paired change).

    Tracks the selected protocol, the rank artifact fingerprint, cap, seed and
    the actual sample/population/coverage counts.  ``c_alpha`` is the aggregate
    ``C_alpha = sum_t w_t c_t`` over the evaluated task set with stratified
    ``c_t``; ``var``/``se``/``interval95`` are the finite-population sampling
    uncertainty, reported only when estimable (``estimable``)."""

    protocol: str                      # "stratified"
    ranks_name: str
    ranks_path: str
    rank_content_sha256: str           # rank artifact fingerprint (content hash)
    rank_files: tuple                  # per-file sha256 records from the sidecar
    dataset_fingerprint: str
    dataset_content_sha256: str
    seed: Optional[int]
    cap: int                           # stratified per-task cap n
    alpha: float
    per_task: dict[str, StratifiedTaskReport]
    c_alpha: float
    weights: dict[str, float]
    var: float                         # aggregate FPC estimate; nan when undefined
    se: float                          # sqrt(var)
    interval95: Optional[tuple[float, float]]  # approximate 95% interval, labeled
    estimable: bool
    warnings: list[str]
    n_selected: int                    # total selected questions
    n_population: int                  # total full population over reported tasks

    def c_at_alpha(self, alpha: float) -> float:
        """Recompute ``C_alpha`` for another alpha from the SAME stratified task
        results — no inference, no extra forward."""
        alpha = _validate_alpha(alpha)
        ev = [t for t, r in self.per_task.items() if r.n_evaluated > 0]
        if not ev:
            return float("nan")
        w = task_weights({t: self.per_task[t].N_t for t in ev}, alpha, ev)
        return float(sum(w[t] * self.per_task[t].c_t for t in ev))


_Z95 = 1.959963984540054  # normal quantile for the labeled approximate interval


def _finalize_stratified_report(
    sidecar: "D.RankSidecar",
    counts: dict[str, dict[int, dict[str, int]]],
    task_info: Mapping[str, dict],
    *,
    alpha: float,
    proto: dict,
) -> StratifiedReport:
    """Build the StratifiedReport from per-stratum counts.

    ``task_info``: task -> {"kind", "N_t", "b_t"} (manifest order).  Population
    sizes ``N_t``/``N_{t,h}`` come from the verified sidecar+manifest metadata,
    never from sample counts.  Estimators:
    ``a_hat_t = sum_h (N_th/N_t) a_hat_th`` over evaluated strata (missing strata
    are reported, never silently estimated from other strata);
    ``c_t = (a_hat_t - b_t)/(1-b_t)``;
    ``Var(a_hat_t) = sum_h (N_th/N_t)^2 (1 - n_th/N_th) s_th^2/n_th`` with binary
    sample variance ``s_th^2 = n p (1-p)/(n-1)``; census strata (n_th == N_th)
    contribute zero; aggregate ``Var = sum_t (w_t/(1-b_t))^2 Var(a_hat_t)``.
    """
    from .results import _centered
    per_task: dict[str, StratifiedTaskReport] = {}
    rep_warnings: list[str] = []
    for task, info in task_info.items():
        strata_N = sidecar.strata_sizes.get(task, {})
        N_t = int(info.get("N_t") or sidecar.task_sizes.get(task, 0))
        b_t = float(info.get("b_t", 0.0))
        kind = str(info.get("kind", ""))
        crep: dict[int, StratumReport] = {}
        tcounts = counts.get(task, {})
        for h in sorted(strata_N):
            N_th = strata_N[h]
            c = tcounts.get(h, {"n_selected": 0, "n_evaluated": 0, "n_correct": 0, "n_skipped": 0})
            n_ev, n_cor = int(c["n_evaluated"]), int(c["n_correct"])
            a_th = (n_cor / n_ev) if n_ev else float("nan")
            crep[h] = StratumReport(
                stratum=h, N_th=N_th,
                n_selected=int(c["n_selected"]), n_evaluated=n_ev,
                n_correct=n_cor, n_skipped=int(c["n_skipped"]), a_hat_th=a_th,
            )
        n_selected = sum(s.n_selected for s in crep.values())
        n_evaluated = sum(s.n_evaluated for s in crep.values())
        n_correct = sum(s.n_correct for s in crep.values())
        n_skipped = sum(s.n_skipped for s in crep.values())
        raw_a_t = (n_correct / n_evaluated) if n_evaluated else float("nan")
        covered = [h for h in crep if crep[h].n_evaluated > 0]
        if N_t > 0 and covered:
            a_hat_t = float(sum((crep[h].N_th / N_t) * crep[h].a_hat_th for h in covered))
        else:
            a_hat_t = float("nan")
        missing = sorted(h for h in crep if crep[h].n_selected > 0 and crep[h].n_evaluated == 0)
        uncovered = sorted(h for h in crep if crep[h].n_selected == 0)
        complete = bool(strata_N) and not missing and not uncovered
        coverage = (
            sum(crep[h].N_th for h in crep if crep[h].n_selected > 0) / N_t if N_t else 0.0
        )
        # ---- finite-population variance of a_hat_t ----
        var_a = float("nan")
        reason = ""
        if not strata_N:
            reason = "task has no strata in the sidecar"
        elif not complete:
            reason = (
                f"incomplete strata coverage (uncovered={uncovered}, missing={missing}): "
                "estimate is partial, not unbiased; variance not estimable"
            )
        elif n_skipped > 0:
            reason = (
                f"{n_skipped} selected question(s) skipped (unscorable/cropped): "
                "fixed-n sampling design broken; variance not estimable"
            )
        else:
            singleton = sorted(
                h for h in crep if crep[h].n_evaluated != crep[h].N_th and crep[h].n_evaluated == 1
            )
            if singleton:
                reason = f"singleton noncensus strata {singleton} lack variance info (n=1)"
            elif b_t == 1.0:
                reason = "random baseline b_t == 1: centering undefined"
            else:
                var_a = 0.0
                for h in crep:
                    s = crep[h]
                    if s.n_evaluated == s.N_th:
                        continue  # census stratum: contributes exactly zero
                    p = s.a_hat_th
                    s2 = s.n_evaluated * p * (1.0 - p) / (s.n_evaluated - 1)  # binary sample variance
                    var_a += (s.N_th / N_t) ** 2 * (1.0 - s.n_evaluated / s.N_th) * s2 / s.n_evaluated
                reason = ""
        c_t = _centered(a_hat_t, b_t) if (a_hat_t == a_hat_t and n_evaluated) else float("nan")
        if uncovered:
            rep_warnings.append(
                f"task {task!r}: cap {proto['cap']} does not cover strata {uncovered} "
                f"(N_th={[crep[h].N_th for h in uncovered]}): stratified estimate is "
                "INCOMPLETE for this task (limitation exposed, not an unbiased metric)"
            )
        if missing:
            rep_warnings.append(
                f"task {task!r}: strata {missing} selected but not evaluated (skipped): "
                "their means are NOT estimated from other strata"
            )
        per_task[task] = StratifiedTaskReport(
            task=task, kind=kind, N_t=N_t, b_t=b_t, strata=list(crep.values()),
            n_selected=n_selected, n_evaluated=n_evaluated, n_correct=n_correct,
            n_skipped=n_skipped, raw_a_t=raw_a_t, a_hat_t=a_hat_t, c_t=c_t,
            coverage=coverage, complete=complete, missing_strata=missing,
            uncovered_strata=uncovered, var_a=var_a, var_reason=reason,
        )

    # ---- aggregate over the explicitly evaluated task set ----
    ev = [t for t, r in per_task.items() if r.n_evaluated > 0]
    weights: dict[str, float] = {}
    c_alpha = float("nan")
    if ev:
        weights = task_weights({t: per_task[t].N_t for t in ev}, alpha, ev)
        c_alpha = float(sum(weights[t] * per_task[t].c_t for t in ev))
    selected_skips = sum(task.n_skipped for task in per_task.values())
    if selected_skips:
        rep_warnings.append(f"{selected_skips} selected question(s) skipped: fixed-n uncertainty withheld")
    estimable = bool(ev) and not selected_skips and all(
        per_task[t].complete
        and per_task[t].var_a == per_task[t].var_a
        and per_task[t].c_t == per_task[t].c_t
        and per_task[t].b_t != 1.0
        for t in ev
    )
    var = float("nan")
    if estimable:
        var = 0.0
        for t in ev:
            var += (weights[t] / (1.0 - per_task[t].b_t)) ** 2 * per_task[t].var_a
    if estimable and var == 0.0 and any(
        stratum.n_evaluated < stratum.N_th
        for task in ev for stratum in per_task[task].strata
    ):
        estimable = False
        rep_warnings.append(
            "zero empirical variance with noncensus sampling does not establish certainty: interval withheld"
        )
    se = math.sqrt(var) if (estimable and var == var and var >= 0) else float("nan")
    interval95 = (
        (c_alpha - _Z95 * se, c_alpha + _Z95 * se) if (estimable and se == se) else None
    )
    if interval95 is not None:
        rep_warnings.append(
            "interval95 is an APPROXIMATE 95% normal interval for the stratified "
            "estimator under the fixed-n without-replacement design; it is estimation "
            "uncertainty only (not numerical kernel drift, not paired model change)"
        )
    n_selected = sum(r.n_selected for r in per_task.values())
    n_population = sum(r.N_t for r in per_task.values())
    return StratifiedReport(
        protocol="stratified",
        ranks_name=str(proto["ranks_name"]),
        ranks_path=str(proto["ranks_path"]),
        rank_content_sha256=str(proto["rank_content_sha256"]),
        rank_files=tuple(dict(f) for f in proto.get("rank_files", ())),
        dataset_fingerprint=str(proto.get("dataset_fingerprint") or ""),
        dataset_content_sha256=str(proto.get("dataset_content_sha256") or ""),
        seed=proto.get("seed"),
        cap=int(proto["cap"]),
        alpha=float(alpha),
        per_task=per_task,
        c_alpha=c_alpha,
        weights=weights,
        var=var,
        se=se,
        interval95=interval95,
        estimable=estimable,
        warnings=rep_warnings,
        n_selected=n_selected,
        n_population=n_population,
    )
