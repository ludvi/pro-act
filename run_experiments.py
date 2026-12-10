"""Shared evaluation routines for the final-holdout and anchor-corruption runners."""
from functools import partial
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import t, wilcoxon

from proact.algorithms import (
    adaptive_sessionization,
    fixed_window,
    proact_hybrid,
    proact_semantic,
    process_model_greedy,
)
from proact.generators import DEFAULT_COMPATIBILITY
from proact.metrics import dfg_replay_metrics, downstream_metrics, partition_metrics


def observed_test_frame(events):
    """Build the observable frame before calling any inference method."""
    return events.drop(columns=["true_case_id"]).copy()


def evaluate_dataset(events, model, dataset, seed, regime, reference_dfg):
    observed = observed_test_frame(events)
    true_replay = dfg_replay_metrics(events, reference_dfg, "true_case_id")
    methods = {
        "Fixed-72h": fixed_window,
        "Adaptive": partial(adaptive_sessionization, compatibility_graph=DEFAULT_COMPATIBILITY),
        "Process-aware": partial(process_model_greedy, model=model),
        "PRO-ACT-S": partial(proact_semantic, compatibility_graph=DEFAULT_COMPATIBILITY),
        "PRO-ACT-H": partial(proact_hybrid, compatibility_graph=DEFAULT_COMPATIBILITY, model=model),
    }
    rows = []
    for method, correlate in methods.items():
        started = perf_counter()
        predictions = correlate(observed)
        elapsed = perf_counter() - started
        predicted = events.assign(pred_case=predictions)
        replay = dfg_replay_metrics(predicted, reference_dfg, "pred_case")
        rows.append({
            "dataset": dataset,
            "regime": regime,
            "seed": seed,
            "method": method,
            "events": len(events),
            "true_cases": events["true_case_id"].nunique(),
            "entities": events["entity_id"].nunique(),
            "runtime_s": elapsed,
            "events_per_s": len(events) / elapsed,
            **partition_metrics(events["true_case_id"], predictions),
            **downstream_metrics(predicted),
            **replay,
            **{f"{name}_gap": abs(value - true_replay[name]) for name, value in replay.items()},
            **{f"true_{name}": value for name, value in true_replay.items()},
        })
    return rows


def summarize(frame, group_columns):
    rows = []
    numeric = frame.select_dtypes(include="number").columns
    metrics = [name for name in numeric if name not in {*group_columns, "seed", "entities", "n_true", "n_pred"}]
    for keys, group in frame.groupby(group_columns, sort=False):
        if len(group_columns) == 1 and not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_columns, keys))
        row["runs"] = len(group)
        for metric in metrics:
            values = group[metric]
            n = values.count()
            sd = values.std(ddof=1)
            row[f"{metric}_mean"] = values.mean()
            row[f"{metric}_sd"] = sd
            row[f"{metric}_ci95_half"] = t.ppf(.975, n - 1) * sd / np.sqrt(n) if n > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def paired_f1_confirmatory(primary, shift, public):
    regimes = {
        "Cross-domain primary": primary,
        "Semantic shift": shift,
        "Running replay": public.loc[public.dataset.eq("running-example")],
        "Regular replay": public.loc[public.dataset.eq("correlation-mining")],
    }
    rng = np.random.default_rng(2027)
    rows = []
    for regime, data in regimes.items():
        scores = data.pivot(index="seed", columns="method", values="f1")
        for comparator in ("PRO-ACT-S", "Process-aware"):
            diff = (scores["PRO-ACT-H"] - scores[comparator]).to_numpy()
            low, high = np.quantile(rng.choice(diff, (10_000, len(diff))).mean(axis=1), [.025, .975])
            stat, p = wilcoxon(diff, alternative="two-sided")
            rows.append({
                "regime": regime,
                "contrast": f"PRO-ACT-H vs {comparator}",
                "n": len(diff),
                "mean_diff_f1": diff.mean(),
                "ci95_low": low,
                "ci95_high": high,
                "wilcoxon_stat": stat,
                "p_raw": p,
            })
    result = pd.DataFrame(rows)
    order = np.argsort(result["p_raw"].to_numpy(), kind="stable")
    adjusted = np.maximum.accumulate(result["p_raw"].to_numpy()[order] * np.arange(len(order), 0, -1))
    result.loc[order, "p_holm"] = np.minimum(adjusted, 1.0)
    return result
