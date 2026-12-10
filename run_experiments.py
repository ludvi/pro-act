#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from scipy.stats import wilcoxon, t as student_t

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from proact_icpm.algorithms import (  # noqa: E402
    adaptive_sessionization,
    fixed_window,
    process_model_greedy,
    proact_semantic,
    proact_hybrid,
    train_transition_model,
)
from proact_icpm.generators import (  # noqa: E402
    DEFAULT_COMPATIBILITY,
    generate_cross_domain,
    generate_mental_health,
)
from proact_icpm.metrics import (  # noqa: E402
    downstream_metrics,
    partition_metrics,
    build_reference_dfg,
    dfg_replay_metrics,
)
from proact_icpm.ocel import export_ocel2_json  # noqa: E402
from proact_icpm.public_replay import load_public_templates, replay_public_templates  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
ARTIFACT = ROOT / "artifact"
DATA = ROOT / "data" / "public"


def _observed_test_frame(events: pd.DataFrame) -> pd.DataFrame:
    """Return the test-time information frame.

    Ground-truth case identifiers are stripped before any correlation method is
    invoked. They remain available only to the scoring code. This makes the
    anti-leakage boundary executable rather than merely descriptive.
    """
    return events.drop(columns=["true_case_id"], errors="ignore").copy()


def method_predictions(events: pd.DataFrame, model) -> Dict[str, pd.Series]:
    observed = _observed_test_frame(events)
    return {
        "Fixed-72h": fixed_window(observed, 72.0),
        "Adaptive": adaptive_sessionization(observed, DEFAULT_COMPATIBILITY),
        "Process-aware": process_model_greedy(observed, model),
        "PRO-ACT-S": proact_semantic(observed, DEFAULT_COMPATIBILITY),
        "PRO-ACT-H": proact_hybrid(observed, DEFAULT_COMPATIBILITY, model),
    }


def evaluate_dataset(
    events: pd.DataFrame,
    model,
    dataset: str,
    seed: int,
    regime: str,
    dfg_model=None,
) -> List[dict]:
    rows: List[dict] = []
    observed = _observed_test_frame(events)
    true_replay = dfg_replay_metrics(events, dfg_model, "true_case_id") if dfg_model is not None else {}
    for method, pred_fn in [
        ("Fixed-72h", lambda: fixed_window(observed, 72.0)),
        ("Adaptive", lambda: adaptive_sessionization(observed, DEFAULT_COMPATIBILITY)),
        ("Process-aware", lambda: process_model_greedy(observed, model)),
        ("PRO-ACT-S", lambda: proact_semantic(observed, DEFAULT_COMPATIBILITY)),
        ("PRO-ACT-H", lambda: proact_hybrid(observed, DEFAULT_COMPATIBILITY, model)),
    ]:
        t0 = time.perf_counter()
        pred = pred_fn()
        runtime = time.perf_counter() - t0
        p = partition_metrics(events["true_case_id"], pred)
        scored = events.assign(pred_case=pred)
        d = downstream_metrics(scored)
        replay = dfg_replay_metrics(scored, dfg_model, "pred_case") if dfg_model is not None else {}
        replay_gaps = {}
        if replay:
            replay_gaps = {
                "dfg_replay_fitness_gap": abs(replay["dfg_replay_fitness"] - true_replay["dfg_replay_fitness"]),
                "dfg_model_coverage_gap": abs(replay["dfg_model_coverage"] - true_replay["dfg_model_coverage"]),
                "dfg_conformance_f1_gap": abs(replay["dfg_conformance_f1"] - true_replay["dfg_conformance_f1"]),
                "true_dfg_replay_fitness": true_replay["dfg_replay_fitness"],
                "true_dfg_model_coverage": true_replay["dfg_model_coverage"],
                "true_dfg_conformance_f1": true_replay["dfg_conformance_f1"],
            }
        rows.append({
            "dataset": dataset,
            "regime": regime,
            "seed": seed,
            "method": method,
            "events": len(events),
            "true_cases": events["true_case_id"].nunique(),
            "entities": events["entity_id"].nunique(),
            "runtime_s": runtime,
            "events_per_s": len(events) / max(runtime, 1e-12),
            **p,
            **d,
            **replay,
            **replay_gaps,
        })
    return rows

def summarize(raw: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    metrics = [
        "events", "true_cases", "precision", "recall", "f1", "apcr", "dar", "cor", "adi",
        "dfg_jsd", "dfg_edge_jaccard", "dfg_edge_inflation", "variant_jsd",
        "duration_abs_log_error", "bottleneck_spearman",
        "dfg_replay_fitness", "dfg_model_coverage", "dfg_conformance_f1",
        "dfg_replay_fitness_gap", "dfg_model_coverage_gap", "dfg_conformance_f1_gap",
        "true_dfg_replay_fitness", "true_dfg_model_coverage", "true_dfg_conformance_f1",
        "runtime_s", "events_per_s",
    ]
    out = []
    for keys, g in raw.groupby(group_cols, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        row["runs"] = len(g)
        for m in metrics:
            if m not in g.columns:
                continue
            vals = pd.to_numeric(g[m], errors="coerce").dropna().to_numpy(float)
            row[f"{m}_mean"] = float(vals.mean()) if len(vals) else np.nan
            row[f"{m}_sd"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            if len(vals) > 1:
                crit = float(student_t.ppf(0.975, df=len(vals) - 1))
                half = crit * vals.std(ddof=1) / np.sqrt(len(vals))
            else:
                half = 0.0
            row[f"{m}_ci95_half"] = float(half)
        out.append(row)
    return pd.DataFrame(out)


def run_cross_domain(quick: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train = generate_cross_domain(
        seed=41, entities_per_domain=16 if quick else 24,
        anchor_coverage=0.85, boundary_recall=0.98, false_boundary_rate=0.002,
    )
    model = train_transition_model(train)
    dfg_model = build_reference_dfg(train)
    rows: List[dict] = []
    n = 3 if quick else 10
    epd = 10 if quick else 14
    for i in range(n):
        events = generate_cross_domain(
            seed=100 + i, entities_per_domain=epd,
            anchor_coverage=0.85, boundary_recall=0.98, false_boundary_rate=0.002,
        )
        rows.extend(evaluate_dataset(events, model, "Cross-domain", 100 + i, "primary", dfg_model))
    primary = pd.DataFrame(rows)

    shift_rows: List[dict] = []
    n_shift = 2 if quick else 8
    for i in range(n_shift):
        events = generate_cross_domain(
            seed=200 + i, entities_per_domain=epd,
            mean_cases_per_entity=3.8,
            anchor_coverage=0.50, boundary_recall=0.80, false_boundary_rate=0.04,
            duplicate_rate=0.06, late_rate=0.10,
        )
        shift_rows.extend(evaluate_dataset(events, model, "Cross-domain", 200 + i, "semantic-shift", dfg_model))
    shifted = pd.DataFrame(shift_rows)
    return primary, shifted


def run_public_replays(quick: bool = False) -> pd.DataFrame:
    templates = load_public_templates(DATA)
    rows: List[dict] = []
    n = 3 if quick else 10
    copies = 6 if quick else 8
    for name, template in templates.items():
        train = replay_public_templates(
            template, name, seed=5000, copies_per_trace=max(5, copies // 2), n_entities=15,
            anchor_coverage=0.85, boundary_recall=0.98, false_boundary_rate=0.002,
        )
        model = train_transition_model(train)
        dfg_model = build_reference_dfg(train)
        for i in range(n):
            events = replay_public_templates(
                template, name, seed=500 + i, copies_per_trace=copies, n_entities=15,
                anchor_coverage=0.85, boundary_recall=0.98, false_boundary_rate=0.002,
            )
            rows.extend(evaluate_dataset(events, model, name, 500 + i, "public-trace-replay", dfg_model))
    return pd.DataFrame(rows)


def run_mental_health(quick: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Dedicated community-mental-health engineering benchmark.

    The generator contains missed appointments/outreach, delayed medication,
    post-discharge follow-up, crisis contact, referral and care-plan workflows.
    These are synthetic operational episodes; no patient data or clinical
    outcome claims are involved.
    """
    train = generate_mental_health(
        seed=71, entities_per_domain=20 if quick else 48,
        anchor_coverage=0.85, boundary_recall=0.98, false_boundary_rate=0.002,
    )
    model = train_transition_model(train)
    dfg_model = build_reference_dfg(train)
    n = 3 if quick else 6
    epd = 12 if quick else 20
    primary_rows: List[dict] = []
    for i in range(n):
        events = generate_mental_health(
            seed=300 + i, entities_per_domain=epd,
            anchor_coverage=0.85, boundary_recall=0.98, false_boundary_rate=0.002,
        )
        primary_rows.extend(evaluate_dataset(events, model, "Community mental health", 300 + i, "mental-health-primary", dfg_model))

    n_shift = 2 if quick else 6
    shift_rows: List[dict] = []
    for i in range(n_shift):
        events = generate_mental_health(
            seed=400 + i, entities_per_domain=epd, mean_cases_per_entity=3.8,
            anchor_coverage=0.50, boundary_recall=0.80, false_boundary_rate=0.04,
            duplicate_rate=0.06, late_rate=0.10,
        )
        shift_rows.extend(evaluate_dataset(events, model, "Community mental health", 400 + i, "mental-health-shift", dfg_model))
    return pd.DataFrame(primary_rows), pd.DataFrame(shift_rows)


def run_semantic_coverage(quick: bool = False) -> pd.DataFrame:
    """Sensitivity curve for the amount of reliable anchor semantics available.

    This experiment isolates anchor coverage while holding boundary quality and
    all scoring parameters fixed. It reports partition/action metrics only to
    keep the sweep computationally lightweight.
    """
    train = generate_cross_domain(
        seed=81, entities_per_domain=18 if quick else 28,
        anchor_coverage=0.85, boundary_recall=0.98, false_boundary_rate=0.002,
    )
    model = train_transition_model(train)
    coverages = [0.0, 0.10, 0.25, 0.50, 0.75, 1.00]
    n = 2 if quick else 8
    epd = 8 if quick else 12
    rows: List[dict] = []
    for cov in coverages:
        for i in range(n):
            events = generate_cross_domain(
                seed=1100 + i, entities_per_domain=epd,
                anchor_coverage=cov, boundary_recall=0.98, false_boundary_rate=0.002,
            )
            observed = _observed_test_frame(events)
            for method, fn in [
                ("Process-aware", lambda: process_model_greedy(observed, model)),
                ("PRO-ACT-S", lambda: proact_semantic(observed, DEFAULT_COMPATIBILITY)),
                ("PRO-ACT-H", lambda: proact_hybrid(observed, DEFAULT_COMPATIBILITY, model)),
            ]:
                t0 = time.perf_counter()
                pred = fn()
                runtime = time.perf_counter() - t0
                pm = partition_metrics(events["true_case_id"], pred)
                rows.append({
                    "dataset": "Cross-domain",
                    "regime": f"anchor-{cov:.2f}",
                    "anchor_coverage": cov,
                    "seed": 1100 + i,
                    "method": method,
                    "events": len(events),
                    "true_cases": events["true_case_id"].nunique(),
                    "entities": events["entity_id"].nunique(),
                    "runtime_s": runtime,
                    "events_per_s": len(events) / max(runtime, 1e-12),
                    **pm,
                })
    return pd.DataFrame(rows)

def run_conformance_diagnostic(quick: bool = False) -> pd.DataFrame:
    """Replay reconstructed cases against a DFG frozen on development traces.

    This is a lightweight, transparent conformance diagnostic. It is not
    presented as token/alignment fitness from an Inductive-Miner Petri net.
    """
    train = generate_cross_domain(
        seed=91, entities_per_domain=18 if quick else 32,
        anchor_coverage=0.85, boundary_recall=0.98, false_boundary_rate=0.002,
    )
    model = train_transition_model(train)
    ref = build_reference_dfg(train)
    rows: List[dict] = []
    regimes = [
        ("primary", dict(anchor_coverage=0.85, boundary_recall=0.98, false_boundary_rate=0.002)),
        ("semantic-shift", dict(mean_cases_per_entity=3.8, anchor_coverage=0.50, boundary_recall=0.80,
                                false_boundary_rate=0.04, duplicate_rate=0.06, late_rate=0.10)),
    ]
    n = 2 if quick else 6
    epd = 8 if quick else 12
    for regime, pars in regimes:
        for i in range(n):
            events = generate_cross_domain(seed=1200 + i, entities_per_domain=epd, **pars)
            observed = _observed_test_frame(events)
            true_rep = dfg_replay_metrics(events, ref, "true_case_id")
            for method, fn in [
                ("Process-aware", lambda: process_model_greedy(observed, model)),
                ("PRO-ACT-S", lambda: proact_semantic(observed, DEFAULT_COMPATIBILITY)),
                ("PRO-ACT-H", lambda: proact_hybrid(observed, DEFAULT_COMPATIBILITY, model)),
            ]:
                pred = fn()
                pm = partition_metrics(events["true_case_id"], pred)
                scored = events.assign(pred_case=pred)
                rep = dfg_replay_metrics(scored, ref, "pred_case")
                rows.append({
                    "regime": regime, "seed": 1200 + i, "method": method,
                    "f1": pm["f1"], "apcr": pm["apcr"], "adi": pm["adi"],
                    **rep,
                    "true_dfg_replay_fitness": true_rep["dfg_replay_fitness"],
                    "true_dfg_model_coverage": true_rep["dfg_model_coverage"],
                    "true_dfg_conformance_f1": true_rep["dfg_conformance_f1"],
                    "dfg_replay_fitness_gap": abs(rep["dfg_replay_fitness"] - true_rep["dfg_replay_fitness"]),
                    "dfg_model_coverage_gap": abs(rep["dfg_model_coverage"] - true_rep["dfg_model_coverage"]),
                    "dfg_conformance_f1_gap": abs(rep["dfg_conformance_f1"] - true_rep["dfg_conformance_f1"]),
                })
    return pd.DataFrame(rows)


def run_ablation(quick: bool = False) -> pd.DataFrame:
    """Ablate the hybrid method used in the ICPM paper.

    The transition model and score parameters are identical to the process-aware
    comparator and are trained once on disjoint development traces.
    """
    rows: List[dict] = []
    n = 3 if quick else 10
    epd = 10 if quick else 14
    train = generate_cross_domain(42, entities_per_domain=20)
    model = train_transition_model(train)
    variants = {
        "Full": dict(),
        "No anchors": dict(use_anchors=False),
        "No boundaries": dict(use_boundaries=False),
        "No family constraint": dict(use_family_compatibility=False),
        "No replay links": dict(use_replay_links=False),
    }
    for i in range(n):
        events = generate_cross_domain(
            seed=700 + i, entities_per_domain=epd,
            anchor_coverage=0.85, boundary_recall=0.98, false_boundary_rate=0.002,
            duplicate_rate=0.10,
        )
        observed = _observed_test_frame(events)
        for variant, kwargs in variants.items():
            t0 = time.perf_counter()
            pred = proact_hybrid(observed, DEFAULT_COMPATIBILITY, model, **kwargs)
            runtime = time.perf_counter() - t0
            pm = partition_metrics(events["true_case_id"], pred)
            dm = downstream_metrics(events.assign(pred_case=pred))
            rows.append({
                "variant": variant, "seed": 700 + i, "method": "PRO-ACT-H",
                "events": len(events), "runtime_s": runtime,
                "events_per_s": len(events) / max(runtime, 1e-12),
                **pm, **dm,
            })
    return pd.DataFrame(rows)


def run_order_and_duplicate_checks(quick: bool = False) -> pd.DataFrame:
    rows: List[dict] = []
    n = 2 if quick else 6
    epd = 8 if quick else 12
    train = generate_cross_domain(42, entities_per_domain=20)
    model = train_transition_model(train)
    conditions = {
        "clean": dict(duplicate_rate=0.0, late_rate=0.0),
        "duplicates": dict(duplicate_rate=0.10, late_rate=0.0),
        "late": dict(duplicate_rate=0.0, late_rate=0.25),
        "combined": dict(duplicate_rate=0.10, late_rate=0.25),
    }
    for condition, pars in conditions.items():
        for i in range(n):
            events = generate_cross_domain(
                seed=900 + i, entities_per_domain=epd,
                anchor_coverage=0.85, boundary_recall=0.98, false_boundary_rate=0.002,
                **pars,
            )
            shuffled = events.sample(frac=1.0, random_state=1900 + i).reset_index(drop=True)
            observed = _observed_test_frame(events)
            shuffled_observed = _observed_test_frame(shuffled)
            for method, fn in [
                ("Fixed-72h", lambda x: fixed_window(x, 72.0)),
                ("Adaptive", lambda x: adaptive_sessionization(x, DEFAULT_COMPATIBILITY)),
                ("Process-aware", lambda x: process_model_greedy(x, model)),
                ("PRO-ACT-S", lambda x: proact_semantic(x, DEFAULT_COMPATIBILITY)),
                ("PRO-ACT-H", lambda x: proact_hybrid(x, DEFAULT_COMPATIBILITY, model)),
            ]:
                p1 = fn(observed)
                p2 = fn(shuffled_observed)
                map2 = dict(zip(shuffled["event_id"].astype(str), p2.astype(str)))
                aligned2 = events["event_id"].astype(str).map(map2)
                pm = partition_metrics(events["true_case_id"], p1)
                ari = adjusted_rand_score(p1.astype(str), aligned2.astype(str))
                duplicate_mask = events["duplicate_of"].notna()
                if duplicate_mask.any():
                    lab_by_id = dict(zip(events["event_id"].astype(str), p1.astype(str)))
                    dup_ok = np.mean([
                        lab_by_id[str(r.event_id)] == lab_by_id.get(str(r.duplicate_of), "__missing__")
                        for r in events[duplicate_mask].itertuples(index=False)
                    ])
                else:
                    dup_ok = np.nan
                rows.append({
                    "condition": condition, "seed": 900 + i, "method": method,
                    "f1": pm["f1"], "apcr": pm["apcr"], "adi": pm["adi"],
                    "order_ari": ari, "duplicate_suppression": dup_ok,
                })
    return pd.DataFrame(rows)


def _holm_adjust(pvalues: Sequence[float]) -> List[float]:
    """Holm step-down adjusted p-values, preserving input order."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running = max(running, val)
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()


def _paired_bootstrap_ci(diff: np.ndarray, seed: int, n_resamples: int = 10000) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(diff)
    if n == 0:
        return (np.nan, np.nan)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = diff[idx].mean(axis=1)
    return (float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)))


def paired_f1_confirmatory(primary: pd.DataFrame, shift: pd.DataFrame, public: pd.DataFrame) -> pd.DataFrame:
    """Eight pre-specified paired F1 contrasts reported in the manuscript."""
    families = [
        ("Cross-domain primary", primary, None),
        ("Semantic shift", shift, None),
        ("Running replay", public, "running-example"),
        ("Regular replay", public, "correlation-mining"),
    ]
    rows: List[dict] = []
    boot_seed = 20270825
    for family_i, (label, df, dataset) in enumerate(families):
        sub = df if dataset is None else df[df["dataset"] == dataset]
        for comp_i, comparator in enumerate(["PRO-ACT-S", "Process-aware"]):
            h = sub[sub["method"] == "PRO-ACT-H"].set_index("seed")["f1"].sort_index()
            b = sub[sub["method"] == comparator].set_index("seed")["f1"].sort_index()
            common = h.index.intersection(b.index)
            diff = (h.loc[common] - b.loc[common]).to_numpy(float)
            if len(diff) == 0:
                continue
            stat, p_raw = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
            lo, hi = _paired_bootstrap_ci(diff, boot_seed + family_i * 10 + comp_i)
            rows.append({
                "regime": label, "contrast": f"PRO-ACT-H vs {comparator}",
                "n": len(diff), "mean_diff_f1": float(diff.mean()),
                "ci95_low": lo, "ci95_high": hi,
                "wilcoxon_stat": float(stat), "p_raw": float(p_raw),
            })
    out = pd.DataFrame(rows)
    out["p_holm"] = _holm_adjust(out["p_raw"].tolist())
    return out


def make_figures(primary: pd.DataFrame, shift: pd.DataFrame, public: pd.DataFrame, ablation: pd.DataFrame, mental: pd.DataFrame | None = None, coverage: pd.DataFrame | None = None) -> None:
    import matplotlib.pyplot as plt

    FIGURES.mkdir(parents=True, exist_ok=True)

    def grouped_metric(data: pd.DataFrame, group: str, metric: str, filename: str, ylabel: str):
        summary = data.groupby([group, "method"])[metric].mean().unstack()
        ax = summary.plot(kind="bar", figsize=(8.5, 4.2), rot=0)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("")
        ax.legend(frameon=False, ncol=2)
        ax.set_ylim(bottom=0)
        plt.tight_layout()
        plt.savefig(FIGURES / filename, dpi=220, bbox_inches="tight")
        plt.close()

    all_cross = pd.concat([primary, shift], ignore_index=True)
    grouped_metric(all_cross, "regime", "f1", "cross_domain_f1.pdf", "Pairwise F1")
    grouped_metric(all_cross, "regime", "apcr", "cross_domain_apcr.pdf", "Action-preserving case rate")
    grouped_metric(public, "dataset", "f1", "public_replay_f1.pdf", "Pairwise F1")

    down = public.groupby(["dataset", "method"])["variant_jsd"].mean().unstack()
    ax = down.plot(kind="bar", figsize=(8.5, 4.2), rot=0)
    ax.set_ylabel("Variant-distribution JSD (lower is better)")
    ax.set_xlabel("")
    ax.legend(frameon=False, ncol=2)
    plt.tight_layout()
    plt.savefig(FIGURES / "public_replay_variant_jsd.pdf", dpi=220, bbox_inches="tight")
    plt.close()

    abl = ablation.groupby("variant")[["f1", "apcr", "adi"]].mean().loc[
        ["Full", "No anchors", "No boundaries", "No family constraint", "No replay links"]
    ]
    ax = abl.plot(kind="bar", figsize=(9.2, 4.3), rot=15)
    ax.set_ylabel("Score / rate")
    ax.set_xlabel("")
    ax.legend(frameon=False, ncol=3)
    plt.tight_layout()
    plt.savefig(FIGURES / "ablation.pdf", dpi=220, bbox_inches="tight")
    plt.close()

    if mental is not None and not mental.empty:
        summary = mental.groupby(["regime", "method"])["f1"].mean().unstack()
        ax = summary.plot(kind="bar", figsize=(8.5, 4.2), rot=0)
        ax.set_ylabel("Pairwise F1")
        ax.set_xlabel("")
        ax.set_ylim(0, 1.0)
        ax.legend(frameon=False, ncol=2)
        plt.tight_layout()
        plt.savefig(FIGURES / "mental_health_f1.pdf", dpi=220, bbox_inches="tight")
        plt.close()

    if coverage is not None and not coverage.empty:
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        summary = (
            coverage.groupby(["anchor_coverage", "method"])["f1"]
            .agg(["mean", "std", "count"])
            .reset_index()
        )
        for method, group in summary.groupby("method", sort=False):
            group = group.sort_values("anchor_coverage")
            x = group["anchor_coverage"].to_numpy(float)
            y = group["mean"].to_numpy(float)
            n = group["count"].to_numpy(float)
            sd = group["std"].fillna(0.0).to_numpy(float)
            crit = np.array([
                float(student_t.ppf(0.975, max(int(k) - 1, 1))) for k in n
            ])
            half = crit * sd / np.sqrt(np.maximum(n, 1.0))
            ax.plot(x, y, marker="o", label=method)
            ax.fill_between(x, np.clip(y - half, 0, 1), np.clip(y + half, 0, 1), alpha=0.12)
        ax.set_ylabel("Pairwise F1")
        ax.set_xlabel("Reliable anchor coverage")
        ax.set_ylim(0, 1.0)
        ax.legend(frameon=False)
        plt.tight_layout()
        plt.savefig(FIGURES / "semantic_coverage_f1.pdf", dpi=220, bbox_inches="tight")
        plt.close()


def finalize_outputs(quick: bool = False) -> None:
    primary = pd.read_csv(RESULTS / "cross_domain_primary_raw.csv")
    shift = pd.read_csv(RESULTS / "cross_domain_shift_raw.csv")
    public = pd.read_csv(RESULTS / "public_trace_replay_raw.csv")
    ablation = pd.read_csv(RESULTS / "ablation_raw.csv")
    robustness = pd.read_csv(RESULTS / "robustness_raw.csv")
    mental_primary = pd.read_csv(RESULTS / "mental_health_primary_raw.csv") if (RESULTS / "mental_health_primary_raw.csv").exists() else pd.DataFrame()
    mental_shift = pd.read_csv(RESULTS / "mental_health_shift_raw.csv") if (RESULTS / "mental_health_shift_raw.csv").exists() else pd.DataFrame()
    coverage = pd.read_csv(RESULTS / "semantic_coverage_raw.csv") if (RESULTS / "semantic_coverage_raw.csv").exists() else pd.DataFrame()
    conformance = pd.read_csv(RESULTS / "conformance_diagnostic_raw.csv") if (RESULTS / "conformance_diagnostic_raw.csv").exists() else pd.DataFrame()
    mental = pd.concat([mental_primary, mental_shift], ignore_index=True) if (not mental_primary.empty or not mental_shift.empty) else pd.DataFrame()

    summarize(primary, ["dataset", "regime", "method"]).to_csv(RESULTS / "cross_domain_primary_summary.csv", index=False)
    summarize(shift, ["dataset", "regime", "method"]).to_csv(RESULTS / "cross_domain_shift_summary.csv", index=False)
    summarize(public, ["dataset", "regime", "method"]).to_csv(RESULTS / "public_trace_replay_summary.csv", index=False)
    summarize(ablation, ["variant"]).to_csv(RESULTS / "ablation_summary.csv", index=False)
    if not mental_primary.empty:
        summarize(mental_primary, ["dataset", "regime", "method"]).to_csv(RESULTS / "mental_health_primary_summary.csv", index=False)
    if not mental_shift.empty:
        summarize(mental_shift, ["dataset", "regime", "method"]).to_csv(RESULTS / "mental_health_shift_summary.csv", index=False)
    if not coverage.empty:
        summarize(coverage, ["anchor_coverage", "method"]).to_csv(RESULTS / "semantic_coverage_summary.csv", index=False)
    if not conformance.empty:
        summarize(conformance, ["regime", "method"]).to_csv(RESULTS / "conformance_diagnostic_summary.csv", index=False)
    robustness.groupby(["condition", "method"], sort=False).agg(
        runs=("seed", "count"), f1_mean=("f1", "mean"), apcr_mean=("apcr", "mean"),
        adi_mean=("adi", "mean"), order_ari_mean=("order_ari", "mean"),
        duplicate_suppression_mean=("duplicate_suppression", "mean"),
    ).reset_index().to_csv(RESULTS / "robustness_summary.csv", index=False)

    paired_f1_confirmatory(primary, shift, public).to_csv(RESULTS / "paired_f1_confirmatory.csv", index=False)

    make_figures(primary, shift, public, ablation, mental, coverage)
    example = generate_cross_domain(1234, entities_per_domain=2, anchor_coverage=0.85, boundary_recall=0.98)
    example.to_csv(ARTIFACT / "example_events.csv", index=False)
    export_ocel2_json(example, ARTIFACT / "example_ocel2.json")

    manifest = {
        "quick": quick,
        "complete_benchmark": not quick,
        "generated_unix": time.time(),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "seeds": {
            "cross_domain_primary": sorted(primary["seed"].astype(int).unique().tolist()),
            "cross_domain_shift": sorted(shift["seed"].astype(int).unique().tolist()),
            "public_replay": sorted(public["seed"].astype(int).unique().tolist()),
            "ablation": sorted(ablation["seed"].astype(int).unique().tolist()),
            "robustness": sorted(robustness["seed"].astype(int).unique().tolist()),
            "mental_health_primary": sorted(mental_primary["seed"].astype(int).unique().tolist()) if not mental_primary.empty else [],
            "mental_health_shift": sorted(mental_shift["seed"].astype(int).unique().tolist()) if not mental_shift.empty else [],
            "semantic_coverage": sorted(coverage["seed"].astype(int).unique().tolist()) if not coverage.empty else [],
            "conformance_diagnostic": sorted(conformance["seed"].astype(int).unique().tolist()) if not conformance.empty else [],
        },
        "methods": ["Fixed-72h", "Adaptive", "Process-aware", "PRO-ACT-S", "PRO-ACT-H"],
        "confirmatory_statistics": "Eight paired F1 contrasts; two-sided Wilcoxon, 10,000 paired bootstrap resamples, Holm correction.",
        "anti_leakage": "true_case_id is removed from every test frame before correlation and is used only by scoring code; opaque anchors do not encode it. Process models are trained on disjoint development traces.",
        "note": "Public-log experiments are public-trace replay benchmarks, not untouched BPI/4TU evaluations. Community-mental-health experiments are synthetic engineering benchmarks and do not establish clinical effectiveness. Availability-time perturbations test complete-batch order invariance, not online stream processing.",
    }
    (RESULTS / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Run a reduced smoke-test benchmark")
    parser.add_argument(
        "--stage", choices=["all", "cross", "mental", "coverage", "conformance", "public", "ablation", "robustness", "finalize"],
        default="all", help="Run one reproducibility stage or the complete pipeline",
    )
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    ARTIFACT.mkdir(parents=True, exist_ok=True)
    started = time.time()

    if args.stage in ("all", "cross"):
        primary, shift = run_cross_domain(args.quick)
        primary.to_csv(RESULTS / "cross_domain_primary_raw.csv", index=False)
        shift.to_csv(RESULTS / "cross_domain_shift_raw.csv", index=False)
    if args.stage in ("all", "mental"):
        mental_primary, mental_shift = run_mental_health(args.quick)
        mental_primary.to_csv(RESULTS / "mental_health_primary_raw.csv", index=False)
        mental_shift.to_csv(RESULTS / "mental_health_shift_raw.csv", index=False)
    if args.stage in ("all", "coverage"):
        coverage = run_semantic_coverage(args.quick)
        coverage.to_csv(RESULTS / "semantic_coverage_raw.csv", index=False)
    if args.stage in ("all", "conformance"):
        conformance = run_conformance_diagnostic(args.quick)
        conformance.to_csv(RESULTS / "conformance_diagnostic_raw.csv", index=False)
    if args.stage in ("all", "public"):
        public = run_public_replays(args.quick)
        public.to_csv(RESULTS / "public_trace_replay_raw.csv", index=False)
    if args.stage in ("all", "ablation"):
        ablation = run_ablation(args.quick)
        ablation.to_csv(RESULTS / "ablation_raw.csv", index=False)
    if args.stage in ("all", "robustness"):
        robustness = run_order_and_duplicate_checks(args.quick)
        robustness.to_csv(RESULTS / "robustness_raw.csv", index=False)
    if args.stage in ("all", "finalize"):
        finalize_outputs(args.quick)

    print(json.dumps({"status": "ok", "stage": args.stage, "duration_s": time.time() - started}, indent=2))


if __name__ == "__main__":
    main()
