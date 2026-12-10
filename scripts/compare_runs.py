"""Compare regenerated run-level outcomes against archived outcomes, excluding timings."""
import argparse
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# Wall-clock runtime and throughput are expected to vary across machines.
IGNORE = {'runtime_s','events_per_s'}

def compare(expected, actual):
    a,b = pd.read_csv(expected),pd.read_csv(actual)
    cols = [c for c in a.columns if c not in IGNORE]
    if set(cols) != set(b.columns)-IGNORE:
        raise AssertionError(f'Column mismatch: {expected.name}')
    # The frozen runners emit deterministic row order.
    pd.testing.assert_frame_equal(a[cols],b[cols],check_dtype=False,check_exact=False,rtol=1e-10,atol=1e-12)
    print(f'OK {expected.name}: {len(a)} rows, {len(cols)} non-runtime columns')
    return len(a)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--holdout',type=Path,required=True,help='Regenerated results_holdout directory')
    p.add_argument('--noisy',type=Path,required=True,help='Regenerated noisy-anchor output directory')
    a=p.parse_args(); n=0
    stems=['cross_domain_primary','cross_domain_shift','mental_health_primary','mental_health_shift','semantic_coverage','public_trace_replay','ablation','robustness','conformance_diagnostic']
    for stem in stems:
        name=stem+'_raw.csv'; n+=compare(ROOT/'results_holdout'/name,a.holdout/name)
    compare(ROOT/'results_holdout/paired_f1_confirmatory.csv',a.holdout/'paired_f1_confirmatory.csv')
    for name in ['noisy_anchor_raw.csv','noisy_anchor_summary.csv']:
        compare(ROOT/'experiments/noisy_anchor'/name,a.noisy/name)
    print(f'Confirmed {n} final-holdout raw rows and 600 noisy-anchor raw rows.')

if __name__=='__main__': main()
