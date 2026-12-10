from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Mapping, Set, Tuple

import numpy as np
import pandas as pd

from .generators import DEFAULT_COMPATIBILITY


RUNNING_FAMILY = {
    "register request": "intake",
    "examine casually": "assessment",
    "examine thoroughly": "assessment",
    "check ticket": "assessment",
    "decide": "decision",
    "reinitiate request": "decision",
    "pay compensation": "execution",
    "reject request": "execution",
}
CORRELATION_FAMILY = {"A": "intake", "B": "assessment", "C": "assessment", "D": "assessment", "E": "closure"}


def load_public_templates(data_dir: Path) -> Dict[str, pd.DataFrame]:
    running = pd.read_csv(data_dir / "running_example.csv")
    running["timestamp"] = pd.to_datetime(running["timestamp"], utc=True)
    corr = pd.read_csv(data_dir / "correlation_mining.csv")
    corr["timestamp"] = pd.to_datetime(corr["timestamp"], utc=True)
    return {"running-example": running, "correlation-mining": corr}


def replay_public_templates(
    template: pd.DataFrame,
    name: str,
    seed: int,
    copies_per_trace: int = 8,
    n_entities: int = 10,
    anchor_coverage: float = 0.50,
    boundary_recall: float = 0.88,
    false_boundary_rate: float = 0.02,
) -> pd.DataFrame:
    """Build a longitudinal event stream from public trace templates.

    The activity sequences and within-trace timing come from the public log.
    Inter-case start times, repeated-case identities, longitudinal entity IDs,
    anchor availability, and boundary noise are resampled. This is therefore a
    public-trace replay benchmark rather than an untouched-log experiment.
    """
    rng = np.random.default_rng(seed)
    family_map = RUNNING_FAMILY if name == "running-example" else CORRELATION_FAMILY
    terminal_activities = {"pay compensation", "reject request"} if name == "running-example" else {"E"}
    rows: List[dict] = []
    event_counter = 0
    traces = []
    for cid, g in template.sort_values(["true_case_id", "timestamp"]).groupby("true_case_id"):
        base = g.sort_values("timestamp").copy()
        base_start = base["timestamp"].iloc[0]
        offsets = (base["timestamp"] - base_start).dt.total_seconds().to_numpy() / 3600.0
        traces.append((str(cid), base["activity"].astype(str).tolist(), offsets))

    replay_idx = 0
    for _, activities, offsets in traces:
        for _copy in range(copies_per_trace):
            entity = f"{name}-E{int(rng.integers(0, n_entities)):03d}"
            case_id = f"{name}-C{replay_idx:05d}"
            replay_idx += 1
            # A 21-day window creates deliberate case overlap while preserving within-trace timing.
            start = float(rng.uniform(0, 21 * 24))
            # Opaque anchor generated independently of the evaluation case label.
            anchor_token = f"A-{int(rng.integers(0, 2**63, dtype=np.int64)):016x}"
            for pos, (activity, offset) in enumerate(zip(activities, offsets)):
                event_id = f"{name}-EV{event_counter:07d}"
                event_counter += 1
                terminal = activity in terminal_activities or pos == len(activities) - 1
                boundary = (terminal and rng.random() < boundary_recall) or (
                    not terminal and rng.random() < false_boundary_rate
                )
                rows.append({
                    "event_id": event_id,
                    "entity_id": entity,
                    "true_case_id": case_id,
                    "activity": activity,
                    "family": family_map.get(activity, "assessment"),
                    "event_time": start + float(offset),
                    "availability_time": start + float(offset) + float(rng.exponential(0.25)),
                    "anchor": anchor_token if rng.random() < anchor_coverage else None,
                    "duplicate_of": None,
                    "boundary": bool(boundary),
                    "domain": name,
                    "source": f"src-{family_map.get(activity, 'assessment')}",
                })
    return pd.DataFrame(rows).sort_values(["availability_time", "event_id"]).reset_index(drop=True)
