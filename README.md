## Overview

PRO-ACT reconstructs cases from longitudinal event streams. PRO-ACT-S uses scoped source anchors, replay links, workflow compatibility, time and terminal boundaries. PRO-ACT-H uses the same hard constraints and a first-order process model for ambiguous admissible links. It compares evidence regimes rather than claiming state-of-the-art performance against EC-SA implementations.

## Quick start

Python 3.13 is recommended for the checked environment. Run from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q
python scripts/verify_frozen.py
```

The original dependency specification is retained. `requirements-verified.txt` records the versions of the main packages used in the packaging verification, not a recovered lockfile for the original runs.

## Reproduction

Use a disposable copy of the repository: the original runner overwrites the archived results and manifest. Do not tune against the spent holdout.

```bash
# Original confirmatory experiments (writes results_holdout/)
python run_final_holdout.py

# Separate post-review experiment (writes to an independent directory)
python experiments/noisy_anchor/noisy_anchor.py . reproduced/noisy_anchor

```

`python run_experiments.py` runs the **earlier exploratory benchmark**. See [reproduction guide](docs/REPRODUCIBILITY.md) for precise file mapping and interpretation.


## Repository map

| Path | Content |
|---|---|
| `src/proact/` | Original frozen algorithms, generator, metrics, replay and OCEL utilities |
| `run_final_holdout.py` | Original confirmatory experiment runner |
| `results_holdout/` | Original run-level data, summaries, seed manifest, paired contrasts |
| `experiments/noisy_anchor/` | Original sensitivity code and 600 run-level rows / 30 summaries |
| `results/` | Original earlier exploratory results, retained for audit/tests |
| `data/` and `artifact/` | Example replay templates and synthetic event / OCEL examples |
| `scripts/`, `tests/`, `docs/` | Verification, reporting, tests and reproducibility documentation |

## Data, ethics and scope

The mental-health benchmark is synthetic and contains no patient records. The public-trace experiments resample small external example traces; they are not untouched real-world clinical logs. APCR, DAR, COR and ADI describe structural case-container distortion, not clinical harm or effectiveness. Batch reconstruction is not an online late-data correction system. Erroneous hard links cannot be undone by the current soft scoring. This is research software, not a clinical decision system.

## Verification status

The original 13 tests plus four archive-integrity tests pass, and all six original frozen-code hashes match. Passing tests alone do not establish numerical reproduction of every method.

## Citation and licensing

Use `CITATION.cff` or cite the paper DOI above.
