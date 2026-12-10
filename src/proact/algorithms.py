from __future__ import annotations

from dataclasses import dataclass, field
from math import log
from typing import Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd


class DisjointSet:
    """Disjoint-set with component-level anchor metadata."""

    def __init__(self, ids: Iterable[str], anchors: Mapping[str, Optional[str]]):
        self.parent: Dict[str, str] = {x: x for x in ids}
        self.rank: Dict[str, int] = {x: 0 for x in ids}
        self.anchors: Dict[str, Set[str]] = {
            x: ({anchors[x]} if anchors.get(x) not in (None, "", np.nan) else set())
            for x in ids
        }

    def find(self, x: str) -> str:
        p = self.parent[x]
        if p != x:
            self.parent[x] = self.find(p)
        return self.parent[x]

    def anchor_set(self, x: str) -> Set[str]:
        return self.anchors[self.find(x)]

    def compatible(self, x: str, y: str) -> bool:
        ax, ay = self.anchor_set(x), self.anchor_set(y)
        return not ax or not ay or bool(ax & ay)

    def union(self, x: str, y: str, force: bool = False) -> bool:
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return True
        if not force and not self.compatible(rx, ry):
            return False
        if self.rank[rx] < self.rank[ry]:
            rx, ry = ry, rx
        self.parent[ry] = rx
        if self.rank[rx] == self.rank[ry]:
            self.rank[rx] += 1
        self.anchors[rx] = self.anchors[rx] | self.anchors[ry]
        del self.anchors[ry]
        return True


def _compatibilities(families: Iterable[str], graph: Mapping[str, Set[str]]) -> Dict[str, Set[str]]:
    out: Dict[str, Set[str]] = {}
    for f in set(families):
        out[f] = set(graph.get(f, {f})) | {f}
    return out


def proact_semantic(
    events: pd.DataFrame,
    compatibility_graph: Mapping[str, Set[str]],
    window_hours: float = 72.0,
    use_anchors: bool = True,
    use_boundaries: bool = True,
    use_family_compatibility: bool = True,
    use_replay_links: bool = True,
) -> pd.Series:
    """Semantic event-to-case correlation matching Algorithm 1 in the source paper.

    Required columns: event_id, entity_id, family, event_time, anchor,
    duplicate_of, boundary. Returns a Series indexed like ``events``.
    """
    required = {
        "event_id", "entity_id", "family", "event_time", "anchor",
        "duplicate_of", "boundary",
    }
    missing = required - set(events.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    df = events.copy()
    df["event_id"] = df["event_id"].astype(str)
    ids = df["event_id"].tolist()
    anchors = {
        row.event_id: (str(row.anchor) if use_anchors and pd.notna(row.anchor) and str(row.anchor) else None)
        for row in df.itertuples(index=False)
    }
    event_time_by_id = dict(zip(df["event_id"].astype(str), df["event_time"].astype(float)))
    dsu = DisjointSet(ids, anchors)
    id_set = set(ids)

    # Hard links are set relations and therefore independent of arrival order.
    if use_replay_links:
        for row in df.itertuples(index=False):
            dup = row.duplicate_of
            if pd.notna(dup) and str(dup) in id_set:
                # Conflicting non-null anchors are not silently overridden.
                dsu.union(str(row.event_id), str(dup))

    if use_anchors:
        first_by_anchor: Dict[Tuple[str, str], str] = {}
        for row in df.itertuples(index=False):
            if pd.notna(row.anchor) and str(row.anchor):
                # Anchor values are scoped to the longitudinal entity. In a
                # production connector this key should additionally include the
                # source-system namespace when anchor vocabularies can collide.
                key = (str(row.entity_id), str(row.anchor))
                if key in first_by_anchor:
                    dsu.union(str(row.event_id), first_by_anchor[key], force=True)
                else:
                    first_by_anchor[key] = str(row.event_id)

    comp = _compatibilities(df["family"].unique(), compatibility_graph)
    if not use_family_compatibility:
        families = set(df["family"].unique())
        comp = {f: set(families) for f in families}

    ordered = df.sort_values(["entity_id", "event_time", "event_id"], kind="mergesort")
    latest: Dict[Tuple[str, str], str] = {}
    for row in ordered.itertuples(index=False):
        eid = str(row.event_id)
        entity = str(row.entity_id)
        family = str(row.family)
        t = float(row.event_time)
        for g in comp.get(family, {family}):
            prior_id = latest.get((entity, g))
            if prior_id is None:
                continue
            prior_t = event_time_by_id[prior_id]
            if 0 <= t - prior_t <= window_hours and dsu.compatible(eid, prior_id):
                dsu.union(eid, prior_id)
        if use_boundaries and bool(row.boundary):
            # Retire only the component closed by this event. Other concurrent
            # episodes for the same entity remain active.
            current_root = dsu.find(eid)
            for key in [
                k for k, last_id in latest.items()
                if k[0] == entity and dsu.find(last_id) == current_root
            ]:
                latest.pop(key, None)
        else:
            latest[(entity, family)] = eid

    roots = [dsu.find(str(x)) for x in df["event_id"]]
    # Stable compact case labels based on lexical root order.
    root_map = {r: f"P{j:06d}" for j, r in enumerate(sorted(set(roots)))}
    return pd.Series([root_map[r] for r in roots], index=events.index, name="pred_case")


def fixed_window(events: pd.DataFrame, window_hours: float = 72.0) -> pd.Series:
    """Patient/entity + family fixed-window sessionization baseline."""
    labels = pd.Series(index=events.index, dtype="object")
    counter = 0
    for (_, _), group in events.sort_values(["entity_id", "family", "event_time", "event_id"]).groupby(
        ["entity_id", "family"], sort=False
    ):
        last_t: Optional[float] = None
        current: Optional[str] = None
        for idx, row in group.iterrows():
            t = float(row["event_time"])
            if last_t is None or t - last_t > window_hours:
                current = f"F{counter:06d}"
                counter += 1
            labels.at[idx] = current
            last_t = t
    return labels.rename("pred_case")


def adaptive_sessionization(
    events: pd.DataFrame,
    compatibility_graph: Mapping[str, Set[str]],
    initial_hours: float = 72.0,
    alpha: float = 0.30,
    min_hours: float = 24.0,
    max_hours: float = 168.0,
) -> pd.Series:
    """Aligned adaptive-session baseline using event time and family compatibility.

    It receives no semantic anchors, replay links, or terminal boundaries.
    """
    labels = pd.Series(index=events.index, dtype="object")
    counter = 0
    comp = _compatibilities(events["family"].unique(), compatibility_graph)
    thresholds: Dict[str, float] = {f: initial_hours for f in events["family"].unique()}
    latest_gap: Dict[str, float] = {}

    for entity, group in events.sort_values(["entity_id", "event_time", "event_id"]).groupby("entity_id", sort=False):
        active: List[Dict[str, object]] = []
        for idx, row in group.iterrows():
            t = float(row["event_time"])
            family = str(row["family"])
            candidates: List[Tuple[float, int]] = []
            for i, case in enumerate(active):
                last_t = float(case["last_t"])
                last_family = str(case["last_family"])
                gap = t - last_t
                threshold = max(thresholds.get(family, initial_hours), thresholds.get(last_family, initial_hours))
                if last_family in comp.get(family, {family}) and 0 <= gap <= threshold:
                    candidates.append((gap, i))
            if candidates:
                gap, i = min(candidates)
                case = active[i]
                labels.at[idx] = str(case["label"])
                case["last_t"] = t
                case["last_family"] = family
                old = thresholds.get(family, initial_hours)
                thresholds[family] = float(np.clip((1 - alpha) * old + alpha * gap, min_hours, max_hours))
                latest_gap[family] = gap
            else:
                label = f"A{counter:06d}"
                counter += 1
                labels.at[idx] = label
                active.append({"label": label, "last_t": t, "last_family": family})
            # Discard stale active cases to bound memory.
            active = [c for c in active if t - float(c["last_t"]) <= max_hours]
    return labels.rename("pred_case")


@dataclass
class TransitionModel:
    start_logp: Dict[str, float]
    trans_logp: Dict[Tuple[str, str], float]
    unseen_logp: float
    end_activities: Set[str]
    gap_scale: float


def train_transition_model(events: pd.DataFrame, smoothing: float = 0.5) -> TransitionModel:
    """Train a simple first-order process model from ground-truth traces."""
    activities = sorted(events["activity"].astype(str).unique())
    start_counts = {a: smoothing for a in activities}
    trans_counts = {(a, b): smoothing for a in activities for b in activities}
    out_counts = {a: smoothing * len(activities) for a in activities}
    end_counts = {a: 0 for a in activities}
    gaps: List[float] = []

    for _, g in events.sort_values(["true_case_id", "event_time", "event_id"]).groupby("true_case_id"):
        acts = g["activity"].astype(str).tolist()
        times = g["event_time"].astype(float).tolist()
        if not acts:
            continue
        start_counts[acts[0]] += 1
        end_counts[acts[-1]] += 1
        for a, b, t1, t2 in zip(acts[:-1], acts[1:], times[:-1], times[1:]):
            trans_counts[(a, b)] += 1
            out_counts[a] += 1
            if t2 >= t1:
                gaps.append(t2 - t1)

    total_start = sum(start_counts.values())
    start_logp = {a: log(c / total_start) for a, c in start_counts.items()}
    trans_logp = {(a, b): log(c / out_counts[a]) for (a, b), c in trans_counts.items()}
    unseen_logp = log(smoothing / (smoothing * len(activities) + 1.0))
    max_end = max(end_counts.values()) if end_counts else 0
    end_activities = {a for a, c in end_counts.items() if c > 0 and c >= 0.25 * max_end}
    gap_scale = float(np.median(gaps)) if gaps else 24.0
    return TransitionModel(start_logp, trans_logp, unseen_logp, end_activities, max(gap_scale, 0.25))


@dataclass(order=True)
class BeamState:
    score: float
    cases: Tuple[Tuple[str, float, Tuple[int, ...]], ...] = field(compare=False)


def process_model_beam(
    events: pd.DataFrame,
    model: TransitionModel,
    beam_width: int = 24,
    max_gap_hours: float = 240.0,
    start_penalty: float = 1.35,
    transition_weight: float = 2.0,
    gap_weight: float = 0.35,
) -> pd.Series:
    """Process-model-aware event correlation using beam search.

    This is a transparent process-aware baseline, not an implementation of
    EC-SA-Data. It uses only activity, event time, and a model learned on
    disjoint development traces; it does not use anchors, replay links, or
    explicit terminal boundaries.
    """
    labels = pd.Series(index=events.index, dtype="object")
    global_counter = 0

    for entity, group in events.sort_values(["entity_id", "event_time", "event_id"]).groupby("entity_id", sort=False):
        rows = list(group.iterrows())
        # case tuple: (last_activity, last_time, event_positions)
        beam: List[BeamState] = [BeamState(0.0, tuple())]
        for pos, (_, row) in enumerate(rows):
            activity = str(row["activity"])
            t = float(row["event_time"])
            new_states: List[BeamState] = []
            for state in beam:
                # Start a new case.
                start_score = model.start_logp.get(activity, model.unseen_logp) - start_penalty
                new_case = (activity, t, (pos,))
                new_states.append(BeamState(state.score + start_score, state.cases + (new_case,)))

                # Assign to an existing active case.
                for ci, case in enumerate(state.cases):
                    last_activity, last_t, positions = case
                    gap = t - last_t
                    if gap < 0 or gap > max_gap_hours:
                        continue
                    lp = model.trans_logp.get((last_activity, activity), model.unseen_logp)
                    time_penalty = gap_weight * gap / model.gap_scale
                    score = state.score + transition_weight * lp - time_penalty
                    updated = list(state.cases)
                    updated[ci] = (activity, t, positions + (pos,))
                    new_states.append(BeamState(score, tuple(updated)))
            # Deduplicate equivalent assignments and retain top beam states.
            best: Dict[Tuple[Tuple[int, ...], ...], BeamState] = {}
            for st in new_states:
                key = tuple(sorted((c[2] for c in st.cases), key=lambda z: z[0]))
                if key not in best or st.score > best[key].score:
                    best[key] = st
            beam = sorted(best.values(), reverse=True)[:beam_width]

        best_state = max(beam, key=lambda s: s.score)
        for case in best_state.cases:
            label = f"M{global_counter:06d}"
            global_counter += 1
            for pos in case[2]:
                idx = rows[pos][0]
                labels.at[idx] = label
    return labels.rename("pred_case")


def process_model_greedy(
    events: pd.DataFrame,
    model: TransitionModel,
    max_gap_hours: float = 240.0,
    start_penalty: float = 1.35,
    transition_weight: float = 2.0,
    gap_weight: float = 0.35,
) -> pd.Series:
    """Efficient process-model-aware event correlation baseline.

    Events are processed in deterministic event-time order. For each entity, an
    event is assigned to the active case that maximizes a first-order transition
    likelihood penalized by temporal distance, or starts a new case when the
    start likelihood is higher. Completed and stale cases are retired. The
    baseline uses only activity and event time; it receives no anchors, replay
    links, family graph, or explicit source boundary flags.
    """
    labels = pd.Series(index=events.index, dtype="object")
    counter = 0
    for _, group in events.sort_values(["entity_id", "event_time", "event_id"], kind="mergesort").groupby(
        "entity_id", sort=False
    ):
        active: List[Dict[str, object]] = []
        for idx, row in group.iterrows():
            activity = str(row["activity"])
            t = float(row["event_time"])
            active = [c for c in active if 0 <= t - float(c["last_t"]) <= max_gap_hours]
            start_score = model.start_logp.get(activity, model.unseen_logp) - start_penalty
            best_i = None
            best_score = start_score
            for i, case in enumerate(active):
                gap = t - float(case["last_t"])
                last_activity = str(case["last_activity"])
                lp = model.trans_logp.get((last_activity, activity), model.unseen_logp)
                score = transition_weight * lp - gap_weight * gap / model.gap_scale
                if score > best_score:
                    best_score = score
                    best_i = i
            if best_i is None:
                label = f"G{counter:06d}"
                counter += 1
                labels.at[idx] = label
                if activity not in model.end_activities:
                    active.append({"label": label, "last_activity": activity, "last_t": t})
            else:
                case = active[best_i]
                labels.at[idx] = str(case["label"])
                case["last_activity"] = activity
                case["last_t"] = t
                if activity in model.end_activities:
                    active.pop(best_i)
    return labels.rename("pred_case")


def proact_hybrid(
    events: pd.DataFrame,
    compatibility_graph: Mapping[str, Set[str]],
    model: TransitionModel,
    max_gap_hours: float = 240.0,
    start_penalty: float = 1.35,
    transition_weight: float = 2.0,
    gap_weight: float = 0.35,
    use_anchors: bool = True,
    use_boundaries: bool = True,
    use_family_compatibility: bool = True,
    use_replay_links: bool = True,
) -> pd.Series:
    """Hybrid semantic/process-aware event-to-case correlation.

    Explicit replay links and semantic anchors are treated as hard evidence.
    For events not already connected by hard evidence, compatible active cases
    are scored with the same first-order transition model used by the
    process-aware baseline. Conflicting anchors and explicit terminal
    boundaries remain hard guards. Thus, learned control-flow evidence is used
    only to resolve soft-link ambiguity; it cannot override source semantics.

    The transition model must be trained on disjoint development traces. The
    active horizon and scoring weights intentionally match
    :func:`process_model_greedy`, so the hybrid introduces no test-tuned score
    parameters.
    """
    required = {
        "event_id", "entity_id", "activity", "family", "event_time", "anchor",
        "duplicate_of", "boundary",
    }
    missing = required - set(events.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    df = events.copy()
    df["event_id"] = df["event_id"].astype(str)
    ids = df["event_id"].tolist()
    id_set = set(ids)
    anchors = {
        row.event_id: (str(row.anchor) if use_anchors and pd.notna(row.anchor) and str(row.anchor) else None)
        for row in df.itertuples(index=False)
    }
    dsu = DisjointSet(ids, anchors)

    # Hard source evidence is applied before any learned soft decision.
    if use_replay_links:
        for row in df.itertuples(index=False):
            dup = row.duplicate_of
            if pd.notna(dup) and str(dup) in id_set:
                # Conflicting non-null anchors are not silently overridden.
                dsu.union(str(row.event_id), str(dup))

    first_by_anchor: Dict[Tuple[str, str], str] = {}
    if use_anchors:
        for row in df.itertuples(index=False):
            if pd.notna(row.anchor) and str(row.anchor):
                # Scope anchors to the longitudinal entity; connectors may add a
                # source namespace when different systems reuse anchor strings.
                key = (str(row.entity_id), str(row.anchor))
                if key in first_by_anchor:
                    dsu.union(str(row.event_id), first_by_anchor[key], force=True)
                else:
                    first_by_anchor[key] = str(row.event_id)

    comp = _compatibilities(df["family"].unique(), compatibility_graph)
    if not use_family_compatibility:
        families = set(df["family"].unique())
        comp = {f: set(families) for f in families}
    rows_by_id = {str(r.event_id): r for r in df.itertuples(index=False)}
    ordered = df.sort_values(["entity_id", "event_time", "event_id"], kind="mergesort")
    # entity -> {component_root: latest_seen_event_id}
    active: Dict[str, Dict[str, str]] = {}

    for row in ordered.itertuples(index=False):
        eid = str(row.event_id)
        entity = str(row.entity_id)
        family = str(row.family)
        activity = str(row.activity)
        t = float(row.event_time)
        entity_active = active.setdefault(entity, {})

        # Canonicalize roots after previous unions and retire stale components.
        canonical: Dict[str, str] = {}
        for root, last_id in entity_active.items():
            canonical_root = dsu.find(root)
            last_row = rows_by_id[last_id]
            gap = t - float(last_row.event_time)
            if not (0 <= gap <= max_gap_hours):
                continue
            if (
                canonical_root not in canonical
                or float(rows_by_id[canonical[canonical_root]].event_time) < float(last_row.event_time)
            ):
                canonical[canonical_root] = last_id
        entity_active.clear()
        entity_active.update(canonical)

        current_root = dsu.find(eid)
        # If a hard-linked earlier event already activated this component, no
        # learned decision is needed. Otherwise compare starting a case with
        # extending each compatible active component.
        if current_root not in entity_active:
            best_score = model.start_logp.get(activity, model.unseen_logp) - start_penalty
            best_last_id: Optional[str] = None
            for root, last_id in entity_active.items():
                last_row = rows_by_id[last_id]
                if str(last_row.family) not in comp.get(family, {family}):
                    continue
                if not dsu.compatible(eid, last_id):
                    continue
                gap = t - float(last_row.event_time)
                if gap < 0 or gap > max_gap_hours:
                    continue
                lp = model.trans_logp.get((str(last_row.activity), activity), model.unseen_logp)
                score = transition_weight * lp - gap_weight * gap / model.gap_scale
                if score > best_score:
                    best_score = score
                    best_last_id = last_id
            if best_last_id is not None:
                dsu.union(eid, best_last_id)
                current_root = dsu.find(eid)

        # Re-canonicalize active roots after a possible union.
        updated: Dict[str, str] = {}
        for root, last_id in entity_active.items():
            canonical_root = dsu.find(root)
            if (
                canonical_root not in updated
                or float(rows_by_id[updated[canonical_root]].event_time)
                < float(rows_by_id[last_id].event_time)
            ):
                updated[canonical_root] = last_id
        entity_active.clear()
        entity_active.update(updated)
        current_root = dsu.find(eid)

        # A terminal boundary retires only the component that it closes. Other
        # concurrent episodes for the same entity remain active.
        if use_boundaries and bool(row.boundary):
            entity_active.pop(current_root, None)
        else:
            entity_active[current_root] = eid

    roots = [dsu.find(str(x)) for x in df["event_id"]]
    root_map = {r: f"H{j:06d}" for j, r in enumerate(sorted(set(roots)))}
    return pd.Series([root_map[r] for r in roots], index=events.index, name="pred_case")
