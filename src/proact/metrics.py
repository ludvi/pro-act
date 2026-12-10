from __future__ import annotations

from collections import Counter, defaultdict
from math import comb, log
from typing import Dict, Iterable, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon


def partition_metrics(true_labels: Sequence[str], pred_labels: Sequence[str]) -> Dict[str, float]:
    true = pd.Series(true_labels, dtype="object")
    pred = pd.Series(pred_labels, dtype="object")
    tab = pd.crosstab(true, pred)
    tp = float(sum(comb(int(n), 2) for n in tab.to_numpy().ravel() if n >= 2))
    pred_pairs = float(sum(comb(int(n), 2) for n in tab.sum(axis=0) if n >= 2))
    true_pairs = float(sum(comb(int(n), 2) for n in tab.sum(axis=1) if n >= 2))
    precision = tp / pred_pairs if pred_pairs else 1.0
    recall = tp / true_pairs if true_pairs else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    true_sets = {k: set(np.flatnonzero(true.to_numpy() == k)) for k in true.unique()}
    pred_sets = {k: set(np.flatnonzero(pred.to_numpy() == k)) for k in pred.unique()}
    pred_set_values = list(pred_sets.values())
    apcr = float(np.mean([any(ts == ps for ps in pred_set_values) for ts in true_sets.values()]))

    dar_terms = []
    for ts in true_sets.values():
        d = sum(bool(ts & ps) for ps in pred_set_values)
        dar_terms.append(max(0, d - 1))
    dar = float(np.mean(dar_terms)) if dar_terms else 0.0

    cor_sum = 0.0
    for ps in pred_set_values:
        u = sum(bool(ps & ts) for ts in true_sets.values())
        cor_sum += max(0, u - 1)
    cor = cor_sum / max(len(true_sets), 1)
    adi = dar + cor
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "apcr": apcr,
        "dar": dar,
        "cor": cor,
        "adi": adi,
        "n_true": float(len(true_sets)),
        "n_pred": float(len(pred_sets)),
    }


def _trace_dict(events: pd.DataFrame, label_col: str) -> Dict[str, pd.DataFrame]:
    return {
        str(k): g.sort_values(["event_time", "event_id"], kind="mergesort")
        for k, g in events.groupby(label_col)
    }


def _dfg_distribution(traces: Mapping[str, pd.DataFrame]) -> Counter:
    counts: Counter = Counter()
    for g in traces.values():
        acts = g["activity"].astype(str).tolist()
        counts.update(zip(acts[:-1], acts[1:]))
    return counts


def _variant_distribution(traces: Mapping[str, pd.DataFrame]) -> Counter:
    return Counter(tuple(g["activity"].astype(str).tolist()) for g in traces.values())


def _js_counter(a: Counter, b: Counter) -> float:
    keys = sorted(set(a) | set(b), key=str)
    if not keys:
        return 0.0
    pa = np.array([a[k] for k in keys], dtype=float)
    pb = np.array([b[k] for k in keys], dtype=float)
    if pa.sum() == 0 or pb.sum() == 0:
        return 1.0
    pa /= pa.sum()
    pb /= pb.sum()
    return float(jensenshannon(pa, pb, base=2.0) ** 2)


def _edge_waiting_times(traces: Mapping[str, pd.DataFrame]) -> Dict[Tuple[str, str], float]:
    vals: Dict[Tuple[str, str], list] = defaultdict(list)
    for g in traces.values():
        acts = g["activity"].astype(str).tolist()
        times = g["event_time"].astype(float).tolist()
        for a, b, t1, t2 in zip(acts[:-1], acts[1:], times[:-1], times[1:]):
            if t2 >= t1:
                vals[(a, b)].append(t2 - t1)
    return {k: float(np.mean(v)) for k, v in vals.items() if v}


def downstream_metrics(events: pd.DataFrame, pred_col: str = "pred_case") -> Dict[str, float]:
    true_traces = _trace_dict(events, "true_case_id")
    pred_traces = _trace_dict(events, pred_col)
    true_dfg = _dfg_distribution(true_traces)
    pred_dfg = _dfg_distribution(pred_traces)
    true_var = _variant_distribution(true_traces)
    pred_var = _variant_distribution(pred_traces)

    edge_union = set(true_dfg) | set(pred_dfg)
    edge_inter = set(true_dfg) & set(pred_dfg)
    dfg_jaccard = len(edge_inter) / len(edge_union) if edge_union else 1.0
    edge_inflation = len(pred_dfg) / max(len(true_dfg), 1)

    # Duration error: map each true case to the predicted case with greatest event overlap.
    duration_errors = []
    for tc, tg in true_traces.items():
        true_idx = set(tg.index)
        candidates = []
        for pc, pg in pred_traces.items():
            overlap = len(true_idx & set(pg.index))
            if overlap:
                candidates.append((overlap, pc, pg))
        if not candidates:
            continue
        _, _, pg = max(candidates, key=lambda x: x[0])
        td = max(float(tg["event_time"].max() - tg["event_time"].min()), 1e-6)
        pdur = max(float(pg["event_time"].max() - pg["event_time"].min()), 1e-6)
        duration_errors.append(abs(log(pdur / td)))

    true_wait = _edge_waiting_times(true_traces)
    pred_wait = _edge_waiting_times(pred_traces)
    common = sorted(set(true_wait) & set(pred_wait), key=str)
    if len(common) >= 3:
        a = pd.Series([true_wait[k] for k in common], dtype=float).rank(method="average").to_numpy()
        b = pd.Series([pred_wait[k] for k in common], dtype=float).rank(method="average").to_numpy()
        if np.std(a) == 0 or np.std(b) == 0:
            bottleneck_rho = 0.0
        else:
            bottleneck_rho = float(np.corrcoef(a, b)[0, 1])
            if np.isnan(bottleneck_rho):
                bottleneck_rho = 0.0
    else:
        bottleneck_rho = float("nan")

    return {
        "dfg_jsd": _js_counter(true_dfg, pred_dfg),
        "dfg_edge_jaccard": dfg_jaccard,
        "dfg_edge_inflation": edge_inflation,
        "variant_jsd": _js_counter(true_var, pred_var),
        "duration_abs_log_error": float(np.median(duration_errors)) if duration_errors else float("nan"),
        "bottleneck_spearman": bottleneck_rho,
    }

# --- Lightweight process-model replay diagnostics ---------------------------------
# These diagnostics deliberately use a DFG learned on disjoint development traces.
# They are not substitutes for token/alignment-based Petri-net conformance, but they
# provide a genuine train/test process-model replay check without using test case IDs
# for model construction.


def build_reference_dfg(events: pd.DataFrame, label_col: str = "true_case_id") -> Dict[str, object]:
    """Build a directly-follows reference model from labeled development traces.

    The returned model contains allowed starts, ends, and outgoing transitions. It
    is intended to be learned on disjoint development data and then frozen.
    """
    traces = _trace_dict(events, label_col)
    starts = Counter()
    ends = Counter()
    edges = Counter()
    outgoing: Dict[str, set] = defaultdict(set)
    activities = set()
    for g in traces.values():
        acts = g["activity"].astype(str).tolist()
        if not acts:
            continue
        activities.update(acts)
        starts[acts[0]] += 1
        ends[acts[-1]] += 1
        for a, b in zip(acts[:-1], acts[1:]):
            edges[(a, b)] += 1
            outgoing[a].add(b)
    return {
        "starts": set(starts),
        "ends": set(ends),
        "edges": set(edges),
        "outgoing": {k: set(v) for k, v in outgoing.items()},
        "activities": set(activities),
    }


def dfg_replay_metrics(
    events: pd.DataFrame,
    reference_model: Mapping[str, object],
    label_col: str,
) -> Dict[str, float]:
    """Replay a case log against a frozen development DFG.

    ``replay_fitness`` is the fraction of start/DFG/end moves admitted by the
    frozen model. ``edge_coverage`` is the fraction of reference DFG edges that
    occur at least once in the evaluated log. ``conformance_f1`` is their
    harmonic mean. These metrics are intentionally simple and transparent; the
    manuscript labels them DFG-replay diagnostics, not alignment fitness.
    """
    starts = set(reference_model.get("starts", set()))
    ends = set(reference_model.get("ends", set()))
    ref_edges = set(reference_model.get("edges", set()))
    traces = _trace_dict(events, label_col)
    allowed = 0
    total = 0
    observed_edges = set()
    for g in traces.values():
        acts = g["activity"].astype(str).tolist()
        if not acts:
            continue
        total += 1
        allowed += int(acts[0] in starts)
        for a, b in zip(acts[:-1], acts[1:]):
            total += 1
            observed_edges.add((a, b))
            allowed += int((a, b) in ref_edges)
        total += 1
        allowed += int(acts[-1] in ends)
    replay = allowed / total if total else 1.0
    coverage = len(observed_edges & ref_edges) / len(ref_edges) if ref_edges else 1.0
    f1 = 2 * replay * coverage / (replay + coverage) if replay + coverage else 0.0
    return {
        "dfg_replay_fitness": float(replay),
        "dfg_model_coverage": float(coverage),
        "dfg_conformance_f1": float(f1),
    }
