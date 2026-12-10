from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def test_full_result_bundle_matches_reported_main_effects():
    primary = pd.read_csv(RESULTS / "cross_domain_primary_raw.csv")
    shift = pd.read_csv(RESULTS / "cross_domain_shift_raw.csv")
    public = pd.read_csv(RESULTS / "public_trace_replay_raw.csv")
    ablation = pd.read_csv(RESULTS / "ablation_raw.csv")
    paired = pd.read_csv(RESULTS / "paired_f1_confirmatory.csv")

    assert sorted(primary.seed.unique()) == list(range(100, 110))
    assert sorted(shift.seed.unique()) == list(range(200, 208))
    assert sorted(ablation.seed.unique()) == list(range(700, 710))
    assert len(paired) == 8
    assert (paired.p_holm < 0.05).sum() == 7

    p = primary.groupby("method").f1.mean()
    assert round(p["PRO-ACT-H"], 3) == 0.928
    assert round(p["PRO-ACT-S"], 3) == 0.834
    assert round(p["Process-aware"], 3) == 0.574

    s = shift.groupby("method").f1.mean()
    assert round(s["PRO-ACT-H"], 3) == 0.751
    assert round(s["PRO-ACT-S"], 3) == 0.545
    assert round(s["Process-aware"], 3) == 0.526

    running = public[public.dataset == "running-example"].groupby("method").f1.mean()
    regular = public[public.dataset == "correlation-mining"].groupby("method").f1.mean()
    assert round(running["PRO-ACT-H"], 3) == 0.934
    assert round(regular["Process-aware"], 3) == 0.959
    assert round(regular["PRO-ACT-H"], 3) == 0.946

    manifest = json.loads((RESULTS / "run_manifest.json").read_text())
    assert manifest["quick"] is False
    assert manifest["complete_benchmark"] is True
