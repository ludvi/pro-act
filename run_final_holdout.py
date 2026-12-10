#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))

from run_experiments import (  # noqa: E402
    observed_test_frame,
    evaluate_dataset,
    paired_f1_confirmatory,
    summarize,
)
from proact.algorithms import (  # noqa: E402
    adaptive_sessionization,
    fixed_window,
    process_model_greedy,
    proact_hybrid,
    proact_semantic,
    train_transition_model,
)
from proact.generators import (  # noqa: E402
    DEFAULT_COMPATIBILITY,
    generate_cross_domain,
    generate_mental_health,
)
from proact.metrics import (  # noqa: E402
    build_reference_dfg,
    dfg_replay_metrics,
    downstream_metrics,
    partition_metrics,
)
from proact.public_replay import load_public_templates, replay_public_templates  # noqa: E402

DATA = ROOT / 'data' / 'public'

# Frozen development seeds. These fit process models only; none is used for final scoring.
DEV_SEEDS = {
    'cross': 41,
    'mental': 71,
    'coverage': 81,
    'conformance': 91,
    'ablation_robustness': 42,
    'public': 5000,
}

# Final holdout seeds were reserved after the algorithm, hyperparameters, generator
# regimes, metrics, and contrasts had been frozen. They are disjoint from every
# seed in the original benchmark manifest and from DEV_SEEDS.
HOLDOUT_SEEDS = {
    'cross_primary': list(range(21000, 21010)),
    'cross_shift': list(range(21100, 21108)),
    'mental_primary': list(range(21200, 21206)),
    'mental_shift': list(range(21300, 21306)),
    'semantic_coverage': list(range(21400, 21408)),
    'public_replay': list(range(21500, 21510)),
    'ablation': list(range(21600, 21610)),
    'robustness': list(range(21700, 21706)),
    'conformance': list(range(21800, 21806)),
}

FROZEN_PARAMETERS = {
    'fixed_window_hours': 72.0,
    'adaptive_initial_hours': 72.0,
    'adaptive_alpha': 0.30,
    'adaptive_min_hours': 24.0,
    'adaptive_max_hours': 168.0,
    'process_max_gap_hours': 240.0,
    'process_start_penalty': 1.35,
    'process_transition_weight': 2.0,
    'process_gap_weight': 0.35,
    'primary_anchor_coverage': 0.85,
    'primary_boundary_recall': 0.98,
    'primary_false_boundary_rate': 0.002,
    'shift_mean_cases_per_entity': 3.8,
    'shift_anchor_coverage': 0.50,
    'shift_boundary_recall': 0.80,
    'shift_false_boundary_rate': 0.04,
    'shift_duplicate_rate': 0.06,
    'shift_late_rate': 0.10,
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _assert_seed_separation(previous_manifest: Path | None) -> None:
    old_test = set()
    if previous_manifest is not None:
        old_manifest = json.loads(previous_manifest.read_text())
        for vals in old_manifest["seeds"].values():
            old_test.update(int(v) for v in vals)
    dev = set(int(v) for v in DEV_SEEDS.values())
    holdout = set()
    for vals in HOLDOUT_SEEDS.values():
        for v in vals:
            if v in holdout:
                raise AssertionError(f'duplicate holdout seed: {v}')
            holdout.add(v)
    if holdout & old_test:
        raise AssertionError(f'holdout overlaps original test seeds: {sorted(holdout & old_test)}')
    if holdout & dev:
        raise AssertionError(f'holdout overlaps development seeds: {sorted(holdout & dev)}')


def _assert_hidden_label_boundary(events: pd.DataFrame) -> None:
    observed = observed_test_frame(events)
    if 'true_case_id' in observed.columns:
        raise AssertionError('true_case_id leaked into observed test frame')
    if len(observed) != len(events):
        raise AssertionError('observed frame changed row count')


def run_cross() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = generate_cross_domain(
        seed=DEV_SEEDS['cross'], entities_per_domain=24,
        anchor_coverage=.85, boundary_recall=.98, false_boundary_rate=.002,
    )
    model = train_transition_model(train)
    dfg_model = build_reference_dfg(train)
    rows: List[dict] = []
    for seed in HOLDOUT_SEEDS['cross_primary']:
        events = generate_cross_domain(
            seed=seed, entities_per_domain=14,
            anchor_coverage=.85, boundary_recall=.98, false_boundary_rate=.002,
        )
        _assert_hidden_label_boundary(events)
        rows.extend(evaluate_dataset(events, model, 'Cross-domain', seed, 'primary-final-holdout', dfg_model))
    primary = pd.DataFrame(rows)

    rows = []
    for seed in HOLDOUT_SEEDS['cross_shift']:
        events = generate_cross_domain(
            seed=seed, entities_per_domain=14, mean_cases_per_entity=3.8,
            anchor_coverage=.50, boundary_recall=.80, false_boundary_rate=.04,
            duplicate_rate=.06, late_rate=.10,
        )
        _assert_hidden_label_boundary(events)
        rows.extend(evaluate_dataset(events, model, 'Cross-domain', seed, 'semantic-shift-final-holdout', dfg_model))
    return primary, pd.DataFrame(rows)


def run_mental() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = generate_mental_health(
        seed=DEV_SEEDS['mental'], entities_per_domain=48,
        anchor_coverage=.85, boundary_recall=.98, false_boundary_rate=.002,
    )
    model = train_transition_model(train)
    dfg_model = build_reference_dfg(train)
    rows = []
    for seed in HOLDOUT_SEEDS['mental_primary']:
        events = generate_mental_health(
            seed=seed, entities_per_domain=20,
            anchor_coverage=.85, boundary_recall=.98, false_boundary_rate=.002,
        )
        _assert_hidden_label_boundary(events)
        rows.extend(evaluate_dataset(events, model, 'Community mental health', seed, 'mental-health-primary-final-holdout', dfg_model))
    primary = pd.DataFrame(rows)

    rows = []
    for seed in HOLDOUT_SEEDS['mental_shift']:
        events = generate_mental_health(
            seed=seed, entities_per_domain=20, mean_cases_per_entity=3.8,
            anchor_coverage=.50, boundary_recall=.80, false_boundary_rate=.04,
            duplicate_rate=.06, late_rate=.10,
        )
        _assert_hidden_label_boundary(events)
        rows.extend(evaluate_dataset(events, model, 'Community mental health', seed, 'mental-health-shift-final-holdout', dfg_model))
    return primary, pd.DataFrame(rows)


def run_coverage() -> pd.DataFrame:
    train = generate_cross_domain(
        seed=DEV_SEEDS['coverage'], entities_per_domain=28,
        anchor_coverage=.85, boundary_recall=.98, false_boundary_rate=.002,
    )
    model = train_transition_model(train)
    rows = []
    for cov in [0.0, .10, .25, .50, .75, 1.0]:
        for seed in HOLDOUT_SEEDS['semantic_coverage']:
            events = generate_cross_domain(
                seed=seed, entities_per_domain=12,
                anchor_coverage=cov, boundary_recall=.98, false_boundary_rate=.002,
            )
            _assert_hidden_label_boundary(events)
            observed = observed_test_frame(events)
            for method, fn in [
                ('Process-aware', lambda: process_model_greedy(observed, model)),
                ('PRO-ACT-S', lambda: proact_semantic(observed, DEFAULT_COMPATIBILITY)),
                ('PRO-ACT-H', lambda: proact_hybrid(observed, DEFAULT_COMPATIBILITY, model)),
            ]:
                pred = fn()
                pm = partition_metrics(events['true_case_id'], pred)
                rows.append({
                    'dataset': 'Cross-domain', 'regime': f'anchor-{cov:.2f}',
                    'anchor_coverage': cov, 'seed': seed, 'method': method,
                    **pm,
                })
    return pd.DataFrame(rows)


def run_public() -> pd.DataFrame:
    templates = load_public_templates(DATA)
    rows = []
    for name, template in templates.items():
        train = replay_public_templates(
            template, name, seed=DEV_SEEDS['public'], copies_per_trace=5, n_entities=15,
            anchor_coverage=.85, boundary_recall=.98, false_boundary_rate=.002,
        )
        model = train_transition_model(train)
        dfg_model = build_reference_dfg(train)
        for seed in HOLDOUT_SEEDS['public_replay']:
            events = replay_public_templates(
                template, name, seed=seed, copies_per_trace=8, n_entities=15,
                anchor_coverage=.85, boundary_recall=.98, false_boundary_rate=.002,
            )
            _assert_hidden_label_boundary(events)
            rows.extend(evaluate_dataset(events, model, name, seed, 'public-trace-replay-final-holdout', dfg_model))
    return pd.DataFrame(rows)


def run_ablation() -> pd.DataFrame:
    train = generate_cross_domain(DEV_SEEDS['ablation_robustness'], entities_per_domain=20)
    model = train_transition_model(train)
    variants = {
        'Full': dict(),
        'No anchors': dict(use_anchors=False),
        'No boundaries': dict(use_boundaries=False),
        'No family constraint': dict(use_family_compatibility=False),
        'No replay links': dict(use_replay_links=False),
    }
    rows = []
    for seed in HOLDOUT_SEEDS['ablation']:
        events = generate_cross_domain(
            seed=seed, entities_per_domain=14,
            anchor_coverage=.85, boundary_recall=.98, false_boundary_rate=.002,
            duplicate_rate=.10,
        )
        _assert_hidden_label_boundary(events)
        observed = observed_test_frame(events)
        for variant, kwargs in variants.items():
            pred = proact_hybrid(observed, DEFAULT_COMPATIBILITY, model, **kwargs)
            pm = partition_metrics(events['true_case_id'], pred)
            dm = downstream_metrics(events.assign(pred_case=pred))
            rows.append({'variant': variant, 'seed': seed, 'method': 'PRO-ACT-H', **pm, **dm})
    return pd.DataFrame(rows)


def run_robustness() -> pd.DataFrame:
    train = generate_cross_domain(DEV_SEEDS['ablation_robustness'], entities_per_domain=20)
    model = train_transition_model(train)
    conditions = {
        'clean': dict(duplicate_rate=0.0, late_rate=0.0),
        'duplicates': dict(duplicate_rate=.10, late_rate=0.0),
        'late': dict(duplicate_rate=0.0, late_rate=.25),
        'combined': dict(duplicate_rate=.10, late_rate=.25),
    }
    from sklearn.metrics import adjusted_rand_score
    rows = []
    for condition, pars in conditions.items():
        for j, seed in enumerate(HOLDOUT_SEEDS['robustness']):
            events = generate_cross_domain(
                seed=seed, entities_per_domain=12,
                anchor_coverage=.85, boundary_recall=.98, false_boundary_rate=.002,
                **pars,
            )
            _assert_hidden_label_boundary(events)
            shuffled = events.sample(frac=1.0, random_state=31700 + j).reset_index(drop=True)
            observed = observed_test_frame(events)
            shuffled_observed = observed_test_frame(shuffled)
            for method, fn in [
                ('Fixed-72h', lambda x: fixed_window(x, 72.0)),
                ('Adaptive', lambda x: adaptive_sessionization(x, DEFAULT_COMPATIBILITY)),
                ('Process-aware', lambda x: process_model_greedy(x, model)),
                ('PRO-ACT-S', lambda x: proact_semantic(x, DEFAULT_COMPATIBILITY)),
                ('PRO-ACT-H', lambda x: proact_hybrid(x, DEFAULT_COMPATIBILITY, model)),
            ]:
                p1 = fn(observed)
                p2 = fn(shuffled_observed)
                map2 = dict(zip(shuffled['event_id'].astype(str), p2.astype(str)))
                aligned2 = events['event_id'].astype(str).map(map2)
                pm = partition_metrics(events['true_case_id'], p1)
                ari = adjusted_rand_score(p1.astype(str), aligned2.astype(str))
                duplicate_mask = events['duplicate_of'].notna()
                if duplicate_mask.any():
                    lab_by_id = dict(zip(events['event_id'].astype(str), p1.astype(str)))
                    dup_ok = np.mean([
                        lab_by_id[str(r.event_id)] == lab_by_id.get(str(r.duplicate_of), '__missing__')
                        for r in events[duplicate_mask].itertuples(index=False)
                    ])
                else:
                    dup_ok = np.nan
                rows.append({
                    'condition': condition, 'seed': seed, 'method': method,
                    'f1': pm['f1'], 'apcr': pm['apcr'], 'adi': pm['adi'],
                    'order_ari': ari, 'duplicate_suppression': dup_ok,
                })
    return pd.DataFrame(rows)


def run_conformance() -> pd.DataFrame:
    train = generate_cross_domain(
        seed=DEV_SEEDS['conformance'], entities_per_domain=32,
        anchor_coverage=.85, boundary_recall=.98, false_boundary_rate=.002,
    )
    model = train_transition_model(train)
    ref = build_reference_dfg(train)
    rows = []
    regimes = [
        ('primary', dict(anchor_coverage=.85, boundary_recall=.98, false_boundary_rate=.002)),
        ('semantic-shift', dict(mean_cases_per_entity=3.8, anchor_coverage=.50, boundary_recall=.80,
                                false_boundary_rate=.04, duplicate_rate=.06, late_rate=.10)),
    ]
    for regime, pars in regimes:
        for seed in HOLDOUT_SEEDS['conformance']:
            events = generate_cross_domain(seed=seed, entities_per_domain=12, **pars)
            _assert_hidden_label_boundary(events)
            observed = observed_test_frame(events)
            true_rep = dfg_replay_metrics(events, ref, 'true_case_id')
            for method, fn in [
                ('Process-aware', lambda: process_model_greedy(observed, model)),
                ('PRO-ACT-S', lambda: proact_semantic(observed, DEFAULT_COMPATIBILITY)),
                ('PRO-ACT-H', lambda: proact_hybrid(observed, DEFAULT_COMPATIBILITY, model)),
            ]:
                pred = fn()
                pm = partition_metrics(events['true_case_id'], pred)
                rep = dfg_replay_metrics(events.assign(pred_case=pred), ref, 'pred_case')
                rows.append({
                    'regime': regime, 'seed': seed, 'method': method,
                    'f1': pm['f1'], 'apcr': pm['apcr'], 'adi': pm['adi'], **rep,
                    'true_dfg_replay_fitness': true_rep['dfg_replay_fitness'],
                    'true_dfg_model_coverage': true_rep['dfg_model_coverage'],
                    'true_dfg_conformance_f1': true_rep['dfg_conformance_f1'],
                    'dfg_replay_fitness_gap': abs(rep['dfg_replay_fitness'] - true_rep['dfg_replay_fitness']),
                    'dfg_model_coverage_gap': abs(rep['dfg_model_coverage'] - true_rep['dfg_model_coverage']),
                    'dfg_conformance_f1_gap': abs(rep['dfg_conformance_f1'] - true_rep['dfg_conformance_f1']),
                })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__ or "Reproduce the PRO-ACT final holdout.")
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced" / "holdout")
    parser.add_argument("--previous-manifest", type=Path, help="Original exploratory seed manifest, if available.")
    args = parser.parse_args()
    output = args.output.resolve()
    archived = ROOT / "results"
    if output == archived or archived in output.parents:
        parser.error("Choose an output directory outside the archived results.")
    _assert_seed_separation(args.previous_manifest)
    output.mkdir(parents=True, exist_ok=True)
    started = time.time()

    primary, shift = run_cross()
    mental_primary, mental_shift = run_mental()
    coverage = run_coverage()
    public = run_public()
    ablation = run_ablation()
    robustness = run_robustness()
    conformance = run_conformance()

    data = {
        'cross_domain_primary_raw.csv': primary,
        'cross_domain_shift_raw.csv': shift,
        'mental_health_primary_raw.csv': mental_primary,
        'mental_health_shift_raw.csv': mental_shift,
        'semantic_coverage_raw.csv': coverage,
        'public_trace_replay_raw.csv': public,
        'ablation_raw.csv': ablation,
        'robustness_raw.csv': robustness,
        'conformance_diagnostic_raw.csv': conformance,
    }
    for name, df in data.items():
        df.to_csv(output / name, index=False)

    summarize(primary, ['dataset','regime','method']).to_csv(output / 'cross_domain_primary_summary.csv', index=False)
    summarize(shift, ['dataset','regime','method']).to_csv(output / 'cross_domain_shift_summary.csv', index=False)
    summarize(mental_primary, ['dataset','regime','method']).to_csv(output / 'mental_health_primary_summary.csv', index=False)
    summarize(mental_shift, ['dataset','regime','method']).to_csv(output / 'mental_health_shift_summary.csv', index=False)
    summarize(coverage, ['anchor_coverage','method']).to_csv(output / 'semantic_coverage_summary.csv', index=False)
    summarize(public, ['dataset','regime','method']).to_csv(output / 'public_trace_replay_summary.csv', index=False)
    summarize(ablation, ['variant']).to_csv(output / 'ablation_summary.csv', index=False)
    summarize(conformance, ['regime','method']).to_csv(output / 'conformance_diagnostic_summary.csv', index=False)
    robustness.groupby(['condition','method'], sort=False).agg(
        runs=('seed','count'), f1_mean=('f1','mean'), apcr_mean=('apcr','mean'),
        adi_mean=('adi','mean'), order_ari_mean=('order_ari','mean'),
        duplicate_suppression_mean=('duplicate_suppression','mean'),
    ).reset_index().to_csv(output / 'robustness_summary.csv', index=False)

    paired = paired_f1_confirmatory(primary, shift, public)
    paired.to_csv(output / 'paired_f1_confirmatory.csv', index=False)

    # Audit that opaque anchors do not contain reference case IDs in a fresh sample.
    anchor_audit = generate_cross_domain(21999, entities_per_domain=8, anchor_coverage=1.0)
    anchor_leaks = sum(str(r.true_case_id) in str(r.anchor) for r in anchor_audit.itertuples(index=False))
    if anchor_leaks:
        raise AssertionError(f'opaque-anchor audit failed: {anchor_leaks} leaks')

    manifest = {
        'protocol': 'final-holdout-after-freeze',
        'started_unix': started,
        'completed_unix': time.time(),
        'python': sys.version,
        'platform': platform.platform(),
        'numpy': np.__version__,
        'pandas': pd.__version__,
        'development_seeds': DEV_SEEDS,
        'holdout_seeds': HOLDOUT_SEEDS,
        'frozen_parameters': FROZEN_PARAMETERS,
        'development_holdout_seed_separation_checked': True,
        'prior_exploratory_seed_separation_checked': args.previous_manifest is not None,
        'target_leakage_checks': {
            'true_case_id_removed_before_every_correlator': True,
            'opaque_anchor_contains_case_id_count': int(anchor_leaks),
        },
        'adaptive_baseline_note': 'Adaptive sessionization updates thresholds sequentially from observable past event-time gaps during inference; it never reads labels, anchors, replay links, boundaries, or future events.',
        'code_sha256': {
            'run_experiments.py': _sha256(ROOT/'run_experiments.py'),
            'algorithms.py': _sha256(ROOT/'src/proact/algorithms.py'),
            'generators.py': _sha256(ROOT/'src/proact/generators.py'),
            'metrics.py': _sha256(ROOT/'src/proact/metrics.py'),
            'public_replay.py': _sha256(ROOT/'src/proact/public_replay.py'),
            'run_final_holdout.py': _sha256(ROOT/'run_final_holdout.py'),
        },
    }
    (output / 'final_holdout_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')

    print(json.dumps({'status':'ok','duration_s':time.time()-started,'out':str(output)}, indent=2))


if __name__ == '__main__':
    main()
