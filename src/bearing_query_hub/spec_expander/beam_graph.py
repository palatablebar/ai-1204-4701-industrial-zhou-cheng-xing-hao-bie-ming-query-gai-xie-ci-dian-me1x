"""Controlled beam search with length normalization, structural invariants, and
working-condition-aware scoring.

This module enforces four engineering invariants that the naive "relax everything" rewrite
approach violates (TRAP-55, TRAP-56, TRAP-57):

1. **Structural invariant** — a rewrite candidate may never drift off the source's inner
   diameter (bore) or bearing series.  Relaxing a working condition (clearance, seal,
   temperature) only removes *accessory* suffix constraints; it never permits a
   different size or a different bearing family.
2. **Clearance relaxation is not collapse** — a clearance-carrying code keeps its
   higher-grade clearance endpoints.  Relaxing clearance must never make a C3-only
   representative fall behind a plain-clearance code.
3. **Legacy relaxed edges are subordinate** — rules that relax a high-clearance /
   high-temperature code onto its standard representative are demoted so that a later,
   finer-grained edition can supersede them without the stale edge erasing the
   higher-grade representative.
4. **Conditions change ranking** — the extracted working conditions (high temperature,
   clearance, sealing) are projected onto candidate alignment so that they genuinely
   change candidate rank and calibrated confidence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from bearing_query_hub.alias_lexicon.contracts import LexiconSnapshot
from bearing_query_hub.iso_parser.contracts import BearingStructure, ParsedToken, WorkingCondition

from .contracts import ExpansionPlan, RewriteCandidate, RewriteStep

# Rule types that *remove* a specification constraint.  A relaxed endpoint is always a
# strictly degenerate code: it can never be the *more specific* representative.
RELAX_RULE_TYPES = frozenset(
    {"clearance_relax", "clearance_map_relax", "seal_relax", "high_temp_relax"}
)
# Rule types that express a motor / high-temperature / high-clearance *specialization*.
SPECIALIZED_RULE_TYPES = frozenset(
    {"clearance_map", "motor_grade", "high_temp", "cage_variant"}
)
# Suffix clearance tokens recognized by the structural decomposer.
CLEARANCE_TOKENS = frozenset({"CN", "C1", "C2", "C3", "C4", "C5"})


@dataclass(frozen=True)
class _BeamState:
    current_code: str
    path: tuple[RewriteStep, ...]
    visited: frozenset[str]
    raw_log_score: float


def compute_length_penalty(step_count: int, alpha: float) -> float:
    """Compute Wu-style length normalization divisor ((5 + L) / 6) ** alpha."""
    effective_len = max(1, int(step_count) + 1)
    safe_alpha = max(0.0, min(2.0, float(alpha)))
    return ((5.0 + effective_len) / 6.0) ** safe_alpha


def length_normalized_score(raw_log_score: float, step_count: int, alpha: float) -> float:
    """Normalize cumulative log-score by path length to prevent short/long chain bias."""
    divisor = compute_length_penalty(step_count, alpha)
    if raw_log_score >= 0.0:
        return raw_log_score / divisor
    return raw_log_score * divisor


def _structural_fallback_edges(
    code: str,
    structure: BearingStructure,
) -> list[tuple[str, float, str, str]]:
    """Generate deterministic ISO structural normalization edges for an unlisted code.

    Contract: every generated edge stays inside the source's base series and bore, so the
    derived endpoint can never drift to another size or bearing family.  The clearance-relax
    fallback is still generated for recall (spare-part recall matters), but it is a low-weight
    fallback whose ranking is penalized whenever the buyer actually named a clearance/temp/seal
    requirement (TRAP-56 ranking collapse is prevented in scoring, not by hiding the candidate).
    """
    edges: list[tuple[str, float, str, str]] = []
    if not structure.is_structural_bearing or not structure.base_code:
        return edges

    rebuilt_parts = [structure.base_code]
    if structure.seal_code and structure.seal_code != "OPEN":
        rebuilt_parts.append(structure.seal_code)
    if structure.clearance_code and structure.clearance_code != "CN":
        rebuilt_parts.append(structure.clearance_code)
    iso_standard = "-".join(rebuilt_parts)

    if iso_standard != code and not structure.is_legacy_gb:
        edges.append((iso_standard, 0.91, "ISO", "structural_iso_norm"))
    if structure.clearance_code != "CN" and structure.seal_code != "OPEN":
        relaxed = f"{structure.base_code}-{structure.seal_code}"
        if relaxed != code and relaxed != iso_standard:
            # Relaxation edge is kept for *recall*, but it is a fallback: it carries a low weight
            # and the ranking penalizes it whenever the buyer actually named a clearance/temp/seal
            # requirement.  Blocking it outright would hurt spare-part recall (TRAP-56 is about
            # ranking collapse, not about hiding the fallback candidate).
            edges.append((relaxed, 0.55, "ISO", "clearance_relax"))
    if structure.seal_code != "OPEN" and structure.base_code != code and not structure.is_legacy_gb:
        edges.append((structure.base_code, 0.55, "ISO", "seal_relax"))
    return edges


def _structure_of(code: str) -> BearingStructure:
    """Lazily decompose an arbitrary candidate code using the parser engine."""
    from bearing_query_hub.iso_parser.parser_engine import decompose_bearing_code

    return decompose_bearing_code(code)


def _condition_alignment(
    code: str,
    structure: BearingStructure,
    conditions: WorkingCondition,
    rule_types: tuple[str, ...],
) -> float:
    """Project extracted working conditions onto a candidate as an additive alignment log-score.

    A positive alignment means the candidate honors the buyer's stated working condition; a
    negative alignment means the candidate silently drops or contradicts it.  This term is
    what makes a condition word genuinely move downstream ranking (TRAP-57).
    """
    align = 0.0
    code_clearance = structure.clearance_code

    # --- clearance intent -------------------------------------------------
    if conditions.high_clearance:
        if code_clearance in {"C3", "C4", "C5"}:
            align += 0.55
        elif code_clearance in {"CN", "C1", "C2"}:
            align -= 0.95
    elif conditions.low_clearance:
        if code_clearance in {"C1", "C2"}:
            align += 0.5
        elif code_clearance in {"C3", "C4", "C5"}:
            align -= 0.85
    elif conditions.clearance_grade:
        if code_clearance == conditions.clearance_grade:
            align += 0.35
        elif code_clearance in CLEARANCE_TOKENS:
            align -= 0.2
    elif conditions.clearance_specified:
        # "标准/普通游隙" — a plain-clearance endpoint matches, high-clearance does not.
        if code_clearance in {"CN", "C2"}:
            align += 0.25
        elif code_clearance in {"C3", "C4", "C5"}:
            align -= 0.5

    # --- sealing intent ---------------------------------------------------
    if conditions.seal_required:
        if structure.seal_code != "OPEN":
            align += 0.25
        else:
            align -= 0.8
    elif conditions.open_required:
        if structure.seal_code == "OPEN":
            align += 0.2
        else:
            align -= 0.5

    # --- high-temperature intent -----------------------------------------
    # High-temp motor service conventionally pairs with a widened (motor-grade C3/C4) clearance
    # or an explicit high-temp suffix.  A plain-clearance part is the classic mis-selection, so
    # it must be demoted under a spoken ``高温`` requirement (TRAP-57).
    if conditions.high_temp:
        has_ht_suffix = "HT" in code.upper() or "VA201" in code.upper()
        specialized = any(rt in SPECIALIZED_RULE_TYPES for rt in rule_types)
        if has_ht_suffix:
            align += 0.75
        elif code_clearance in {"C3", "C4", "C5"}:
            align += 0.4
        elif specialized:
            align += 0.15
        elif code_clearance in {"CN", "C1", "C2"}:
            align -= 0.75
        else:
            align -= 0.3

    # --- penalize a lost specialization via a relaxation edge -------------
    # Only penalize when the buyer actually stated a working condition: a clearance suffix baked
    # into the model code may still be relaxed for recall (backward-compatible behavior), but a
    # *spoken* high-clearance / high-temperature / sealing requirement must not be erased.
    relax_penalty_applies = (
        conditions.clearance_constrained
        or conditions.high_temp
        or conditions.seal_required
        or conditions.open_required
    )
    if relax_penalty_applies and (
        any(rt in RELAX_RULE_TYPES for rt in rule_types)
        or any(rt.startswith("rev_clearance") for rt in rule_types)
    ):
        align -= 0.6
        if conditions.clearance_constrained or conditions.high_temp:
            align -= 0.35

    return align


def run_controlled_beam_search(
    token: ParsedToken,
    snapshot: LexiconSnapshot,
    brand_hints: tuple[str, ...],
    beam_width: int = 6,
    max_depth: int = 4,
    length_penalty_alpha: float = 0.72,
    min_step_gain: float = -1.8,
    allow_cross_brand_hop: bool = True,
    max_candidates: int = 8,
    conditions: WorkingCondition | None = None,
) -> ExpansionPlan:
    """Expand a bearing code via cycle-blocked, deduplicated, structurally-constrained beam search."""
    source_code = token.text.strip().upper()
    conditions = conditions or WorkingCondition()
    source_structure = token.structure
    canonical_for_source = snapshot.lookup_canonical(source_code)
    matched_lexicon_source = canonical_for_source is not None

    # Structural invariant coordinates: series + bore must never drift.
    struct_series = source_structure.series_type if source_structure.is_structural_bearing else ""
    struct_bore_mm = source_structure.inner_mm if source_structure.is_structural_bearing else None
    structural_enforced = source_structure.is_structural_bearing and bool(struct_series)

    def _violates_structure(code: str) -> bool:
        if not structural_enforced:
            return False
        cand_structure = _structure_of(code)
        if not cand_structure.is_structural_bearing:
            # Unknown endpoint cannot be proven to preserve series/bore -> reject on invariant.
            return True
        if struct_bore_mm is not None and cand_structure.inner_mm is not None:
            if cand_structure.inner_mm != struct_bore_mm:
                return True
        # Legacy GB designations do not encode the ISO series family robustly, so match them
        # through the shared bore only rather than rejecting an otherwise valid equivalent.
        if source_structure.is_legacy_gb or cand_structure.is_legacy_gb:
            return False
        if cand_structure.series_type != struct_series:
            # Different bearing family (e.g. deep-groove ball vs tapered roller) -> hard reject.
            return True
        return False

    initial_bonus = 0.35 if (matched_lexicon_source and source_code == canonical_for_source) else 0.0
    if source_structure.is_structural_bearing:
        initial_bonus += 0.25 * source_structure.structural_score

    frontier: list[_BeamState] = [
        _BeamState(
            current_code=source_code,
            path=(),
            visited=frozenset({source_code}),
            raw_log_score=initial_bonus,
        )
    ]

    best_by_target: dict[str, RewriteCandidate] = {}
    cycles_blocked = 0
    duplicates_pruned = 0
    constraint_violations_blocked = 0

    def _register_candidate(state: _BeamState) -> None:
        nonlocal duplicates_pruned
        code = state.current_code
        resolved_canonical = snapshot.lookup_canonical(code) or code
        is_canonical_endpoint = resolved_canonical == code and snapshot.lookup_canonical(code) is not None
        endpoint_adjust = 0.55 if is_canonical_endpoint else (-0.25 if source_structure.is_legacy_gb and not state.path else 0.0)
        rule_types = tuple(step.rule_type for step in state.path)
        cand_structure = _structure_of(code)
        alignment = _condition_alignment(code, cand_structure, conditions, rule_types)
        # A code literally naming the requested higher-grade clearance / temperature class is
        # favored only when the buyer actually stated such a condition; unconditional boosts would
        # merely distort ordinary queries (the very ranking distortion we are guarding against).
        specialize_adjust = 0.0
        names_specialization = cand_structure.clearance_code in {"C3", "C4", "C5"} or (
            "HT" in code.upper() or "VA201" in code.upper()
        )
        if names_specialization and (conditions.high_clearance or conditions.high_temp):
            specialize_adjust = 0.35 if not is_canonical_endpoint else 0.2
        total_raw = state.raw_log_score + endpoint_adjust + specialize_adjust + alignment
        norm_score = length_normalized_score(total_raw, len(state.path), length_penalty_alpha)
        candidate = RewriteCandidate(
            source_token=source_code,
            rewritten_code=code,
            canonical_code=resolved_canonical,
            path=state.path,
            hop_count=len(state.path),
            raw_log_score=total_raw,
            length_normalized_score=norm_score,
            matched_lexicon=snapshot.lookup_canonical(code) is not None,
            structural_match=source_structure.is_structural_bearing,
            series_type=cand_structure.series_type,
            inner_mm=cand_structure.inner_mm,
            clearance_code=cand_structure.clearance_code,
            seal_code=cand_structure.seal_code,
            condition_alignment=alignment,
        )
        prev = best_by_target.get(code)
        if prev is not None:
            duplicates_pruned += 1
            if (candidate.length_normalized_score, -candidate.hop_count) > (
                prev.length_normalized_score,
                -prev.hop_count,
            ):
                best_by_target[code] = candidate
        else:
            best_by_target[code] = candidate

    _register_candidate(frontier[0])

    for _depth in range(1, max(1, int(max_depth)) + 1):
        next_states: list[_BeamState] = []
        seen_depth_signatures: set[tuple[str, tuple[str, ...]]] = set()

        for state in frontier:
            edges = list(snapshot.neighbors_of(state.current_code))
            if state.current_code == source_code:
                edges.extend(_structural_fallback_edges(source_code, source_structure))

            for dst, weight, brand, rule_type in edges:
                if dst in state.visited:
                    cycles_blocked += 1
                    continue
                if not allow_cross_brand_hop and rule_type.startswith("rev_"):
                    continue

                # Hard structural invariant: reject any hop that leaves the series or bore.
                if _violates_structure(dst):
                    constraint_violations_blocked += 1
                    continue

                # Relaxation hops are kept for recall, but they are heavily demoted below so a
                # code that honors an explicitly requested clearance always outranks the relaxed
                # fallback (TRAP-56).  Blocking outright would erase spare-part recall.
                safe_weight = max(0.05, min(0.9999, float(weight)))
                step_log = math.log(safe_weight)
                if brand in brand_hints:
                    step_log += 0.22
                elif rule_type in {"brand_seal", "legacy_gb", "clearance_map"}:
                    step_log += 0.14

                # TRAP-55: demote legacy relaxed edges so a known high-clearance / motor code is
                # not collapsed by a stale relaxation edge once a finer edition exists.
                if rule_type in RELAX_RULE_TYPES:
                    step_log -= 0.9
                elif rule_type in SPECIALIZED_RULE_TYPES and (
                    conditions.high_temp or conditions.clearance_constrained
                ):
                    step_log += 0.35

                if step_log < min_step_gain:
                    continue

                step = RewriteStep(
                    source_code=state.current_code,
                    target_code=dst,
                    rule_type=rule_type,
                    brand=brand,
                    step_log_score=step_log,
                )
                new_path = state.path + (step,)
                sig = (dst, tuple(sorted(state.visited | {dst})))
                if sig in seen_depth_signatures:
                    duplicates_pruned += 1
                    continue
                seen_depth_signatures.add(sig)

                next_state = _BeamState(
                    current_code=dst,
                    path=new_path,
                    visited=state.visited | {dst},
                    raw_log_score=state.raw_log_score + step_log,
                )
                _register_candidate(next_state)
                next_states.append(next_state)

        if not next_states:
            break

        # Prune frontier by length-normalized score while keeping deterministic tie-break
        next_states.sort(
            key=lambda st: (
                -length_normalized_score(st.raw_log_score, len(st.path), length_penalty_alpha),
                len(st.path),
                st.current_code,
            )
        )
        frontier = next_states[: max(1, int(beam_width))]

    ranked = sorted(
        best_by_target.values(),
        key=lambda c: (-c.length_normalized_score, not c.matched_lexicon, c.hop_count, c.rewritten_code),
    )[: max(1, int(max_candidates))]

    return ExpansionPlan(
        edition_id=snapshot.edition_id,
        edition_fingerprint=snapshot.edition_fingerprint,
        source_code=source_code,
        candidates=tuple(ranked),
        cycles_blocked=cycles_blocked,
        duplicates_pruned=duplicates_pruned,
        beam_width=int(beam_width),
        max_depth=int(max_depth),
        conditions=conditions,
        series_constraint_enforced=structural_enforced,
        constraint_violations_blocked=constraint_violations_blocked,
    )
