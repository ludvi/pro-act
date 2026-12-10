## Overview

PRO-ACT reconstructs cases from longitudinal event streams. PRO-ACT-S uses scoped source anchors, replay links, workflow compatibility, time and terminal boundaries. PRO-ACT-H uses the same hard constraints and a first-order process model for ambiguous admissible links. It compares evidence regimes rather than claiming state-of-the-art performance against EC-SA implementations.

## Quick start

Python 3.13 is recommended for the checked environment. Run from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q
```

The cependency specification is `requirements.txt` records the versions of the main packages used in the packaging verification.

## Reproduction

Use a disposable copy of the repository: the original runner overwrites the archived results and manifest.

```bash
# Runs the benchmark 
export PYTHONHASHSEED=0
python run_final_holdout.py

# Separate post-review experiment
python experiments/noisy_anchor/noisy_anchor.py . reproduced/noisy_anchor

```

The final-holdout experiment writes to `reproduced/holdout/`. The anchor-corruption experiment writes to `reproduced/noisy_anchor/`. The first takes an optional `--output PATH` argument.


## Repository map

| Path | Content |
|---|---|
| `src/proact/` | Frozen algorithms, generator, metrics, replay and OCEL utilities |
| `run_final_holdout.py` | Confirmatory experiment runner |
| `experiments/noisy_anchor/` | Sensitivity code and 600 run-level rows / 30 summaries |
| `results/` | Exploratory results, retained for audit/tests |
| `results_holdout/` | Original run-level data, summaries, seed manifest, paired contrasts |
| `data/` and `artifact/` | Example replay templates and synthetic event / OCEL examples |
| `tests/` | Verification and tests |

## Data, ethics and scope

The mental-health benchmark is synthetic and contains no patient records. The public-trace experiments resample small external example traces; they are not untouched real-world clinical logs. APCR, DAR, COR and ADI describe structural case-container distortion, not clinical harm or effectiveness. Batch reconstruction is not an online late-data correction system. Erroneous hard links cannot be undone by the current soft scoring. This is research software, not a clinical decision system.

## Verification status

The original 13 tests plus four archive-integrity tests pass, and all six original frozen-code hashes match. Passing tests alone do not establish numerical reproduction of every method.

## Citation and licensing

Use `CITATION.cff` or cite the paper DOI above.
