from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
H = ROOT / "results_holdout"


def test_final_holdout_seed_blocks_are_disjoint():
    final_manifest = json.loads((H / "final_holdout_manifest.json").read_text())
    old_manifest = json.loads((ROOT / "results" / "run_manifest.json").read_text())

    dev = set(int(v) for v in final_manifest["development_seeds"].values())
    holdout = {
        int(v)
        for values in final_manifest["holdout_seeds"].values()
        for v in values
    }
    old = {
        int(v)
        for values in old_manifest["seeds"].values()
        for v in values
    }
    assert len(holdout) == sum(len(v) for v in final_manifest["holdout_seeds"].values())
    assert not (holdout & dev)
    assert not (holdout & old)


def test_final_holdout_main_results_match_reported_values():
    cp = pd.read_csv(H / "cross_domain_primary_raw.csv").groupby("method").f1.mean()
    cs = pd.read_csv(H / "cross_domain_shift_raw.csv").groupby("method").f1.mean()
    mp = pd.read_csv(H / "mental_health_primary_raw.csv").groupby("method").f1.mean()
    ms = pd.read_csv(H / "mental_health_shift_raw.csv").groupby("method").f1.mean()
    pub = pd.read_csv(H / "public_trace_replay_raw.csv")

    assert round(cp["PRO-ACT-H"], 3) == 0.931
    assert round(cp["Process-aware"], 3) == 0.588
    assert round(cs["PRO-ACT-H"], 3) == 0.734
    assert round(mp["PRO-ACT-H"], 3) == 0.959
    assert round(ms["PRO-ACT-H"], 3) == 0.813

    running = pub[pub.dataset == "running-example"].groupby("method").f1.mean()
    regular = pub[pub.dataset == "correlation-mining"].groupby("method").f1.mean()
    assert round(running["PRO-ACT-H"], 3) == 0.938
    assert round(regular["Process-aware"], 3) == 0.980
    assert round(regular["PRO-ACT-H"], 3) == 0.939


def test_semantic_coverage_crossover_and_confirmatory_statistics():
    cov = pd.read_csv(H / "semantic_coverage_raw.csv")
    means = cov.groupby(["anchor_coverage", "method"]).f1.mean().unstack()
    assert means.loc[0.10, "PRO-ACT-H"] < means.loc[0.10, "Process-aware"]
    assert means.loc[0.25, "PRO-ACT-H"] > means.loc[0.25, "Process-aware"]

    paired = pd.read_csv(H / "paired_f1_confirmatory.csv")
    assert len(paired) == 8
    assert (paired.p_holm < 0.05).all()
    reg = paired[(paired.regime == "Regular replay") & (paired.contrast == "PRO-ACT-H vs Process-aware")]
    assert len(reg) == 1
    assert float(reg.iloc[0].mean_diff_f1) < 0


def test_manifest_records_target_leakage_guards():
    manifest = json.loads((H / "final_holdout_manifest.json").read_text())
    checks = manifest["target_leakage_checks"]
    assert checks["true_case_id_removed_before_every_correlator"] is True
    assert checks["opaque_anchor_contains_case_id_count"] == 0
    assert checks["holdout_not_used_for_parameter_or_method_selection"] is True
    assert manifest["seed_separation_checked"] is True
