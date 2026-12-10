"""Additional packaging checks; the original thirteen tests are unchanged."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
NOISY = ROOT / 'experiments/noisy_anchor'

def test_frozen_hashes():
    manifest = json.loads((ROOT/'results_holdout/final_holdout_manifest.json').read_text())
    for name, expected in manifest['code_sha256'].items():
        path = ROOT/name if (ROOT/name).is_file() else ROOT/'src/proact_icpm'/name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected

def test_noisy_design_and_seed_separation():
    raw = pd.read_csv(NOISY/'noisy_anchor_raw.csv')
    assert len(raw) == 600
    assert set(raw.seed) == set(range(23000,23020))
    assert set(raw['mode']) == {'record','episode'}
    assert set(raw.rate) == {0,1,2,5,10}
    assert set(raw.method) == {'PRO-ACT-S','PRO-ACT-H','Process-aware'}
    assert not raw.duplicated(['seed','mode','rate','method']).any()
    assert (raw.groupby(['mode','rate','method']).size() == 20).all()
    m = json.loads((ROOT/'results_holdout/final_holdout_manifest.json').read_text())
    old = json.loads((ROOT/'results/run_manifest.json').read_text())
    excluded = set(m['development_seeds'].values()) | {s for block in m['holdout_seeds'].values() for s in block} | {s for block in old['seeds'].values() for s in block}
    assert not excluded.intersection(raw.seed)

def test_noisy_summary_matches_raw():
    raw = pd.read_csv(NOISY/'noisy_anchor_raw.csv')
    summary = pd.read_csv(NOISY/'noisy_anchor_summary.csv').set_index(['mode','rate','method'])
    metrics = ['f1','cor','precision','recall','apcr','dar','adi','wrong_record_fraction','mixed_anchor_groups']
    assert len(summary) == 30
    for key, g in raw.groupby(['mode','rate','method']):
        row = summary.loc[key]
        assert row['n'] == len(g)
        assert np.isclose(row.realized_unit_rate, 100*g.changed_units.sum()/g.total_units.sum())
        for metric in metrics:
            assert np.isclose(row[metric], g[metric].mean())
            assert np.isclose(row[metric+'_ci'], t.ppf(.975,len(g)-1)*g[metric].std(ddof=1)/np.sqrt(len(g)))

def test_noisy_control_invariance_and_headlines():
    raw = pd.read_csv(NOISY/'noisy_anchor_raw.csv')
    assert (raw[raw.method=='Process-aware'].groupby('seed').f1.nunique()==1).all()
    assert (raw[raw.rate==0].groupby(['seed','method']).f1.nunique()==1).all()
    means = raw[raw.method=='PRO-ACT-H'].groupby(['mode','rate'])[['f1','cor','apcr']].mean()
    assert means.loc['record','f1'].round(3).tolist() == [.959,.939,.917,.862,.772]
    assert round(means.loc[('episode',10),'f1'],3) == .861
    assert round(means.loc[('record',10),'cor'],3) == .424
    assert round(means.loc[('record',10),'apcr'],3) == .363
    assert np.allclose(raw.adi, raw.dar + raw.cor)
