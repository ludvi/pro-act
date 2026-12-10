from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ProcessSpec:
    name: str
    variants: Tuple[Tuple[str, ...], ...]
    family: Mapping[str, str]
    terminal: Set[str]
    gap_medians: Mapping[str, float]


SPECS: Dict[str, ProcessSpec] = {}


def _register(spec: ProcessSpec) -> None:
    SPECS[spec.name] = spec


_register(ProcessSpec(
    "healthcare",
    (
        ("referral", "assessment", "care_plan", "follow_up", "close"),
        ("discharge", "telephone_contact", "appointment", "follow_up", "close"),
        ("missed_appointment", "outreach", "rebook", "attendance", "close"),
        ("medication_due", "administration", "monitoring", "close"),
        ("crisis_contact", "assessment", "urgent_visit", "follow_up", "close"),
    ),
    {
        "referral": "intake", "discharge": "intake", "missed_appointment": "intake",
        "medication_due": "intake", "crisis_contact": "intake",
        "assessment": "assessment", "telephone_contact": "assessment", "outreach": "assessment",
        "care_plan": "decision", "appointment": "decision", "rebook": "decision", "administration": "decision", "urgent_visit": "decision",
        "follow_up": "execution", "attendance": "execution", "monitoring": "execution",
        "close": "closure",
    },
    {"close"},
    {"intake": 8, "assessment": 18, "decision": 30, "execution": 48, "closure": 24},
))

_register(ProcessSpec(
    "loan",
    (
        ("application", "eligibility_check", "credit_check", "approve", "offer", "accept", "close"),
        ("application", "eligibility_check", "credit_check", "reject", "close"),
        ("application", "eligibility_check", "request_information", "eligibility_check", "approve", "offer", "accept", "close"),
        ("application", "eligibility_check", "credit_check", "approve", "offer", "decline", "close"),
    ),
    {
        "application": "intake", "eligibility_check": "assessment", "credit_check": "assessment",
        "request_information": "assessment", "approve": "decision", "reject": "decision",
        "offer": "execution", "accept": "execution", "decline": "execution", "close": "closure",
    },
    {"close"},
    {"intake": 3, "assessment": 18, "decision": 20, "execution": 36, "closure": 12},
))

_register(ProcessSpec(
    "procurement",
    (
        ("purchase_request", "manager_approval", "purchase_order", "goods_receipt", "invoice", "payment", "close"),
        ("purchase_request", "manager_approval", "reject", "close"),
        ("purchase_request", "manager_approval", "purchase_order", "supplier_change", "purchase_order", "goods_receipt", "invoice", "payment", "close"),
        ("purchase_request", "manager_approval", "purchase_order", "invoice", "goods_receipt", "payment", "close"),
    ),
    {
        "purchase_request": "intake", "manager_approval": "assessment", "reject": "decision",
        "purchase_order": "decision", "supplier_change": "decision", "goods_receipt": "execution",
        "invoice": "execution", "payment": "execution", "close": "closure",
    },
    {"close"},
    {"intake": 6, "assessment": 24, "decision": 36, "execution": 72, "closure": 24},
))

_register(ProcessSpec(
    "traffic",
    (
        ("fine_created", "notification", "payment", "close"),
        ("fine_created", "notification", "reminder", "payment", "close"),
        ("fine_created", "notification", "appeal", "review", "dismiss", "close"),
        ("fine_created", "notification", "appeal", "review", "confirm", "payment", "close"),
    ),
    {
        "fine_created": "intake", "notification": "assessment", "reminder": "assessment",
        "appeal": "decision", "review": "decision", "dismiss": "execution", "confirm": "execution",
        "payment": "execution", "close": "closure",
    },
    {"close"},
    {"intake": 12, "assessment": 120, "decision": 96, "execution": 168, "closure": 24},
))


DEFAULT_COMPATIBILITY: Dict[str, Set[str]] = {
    "intake": {"intake", "assessment"},
    "assessment": {"intake", "assessment", "decision"},
    "decision": {"assessment", "decision", "execution"},
    "execution": {"decision", "execution", "closure"},
    "closure": {"execution", "closure"},
}


def generate_cross_domain(
    seed: int,
    entities_per_domain: int = 100,
    mean_cases_per_entity: float = 3.2,
    horizon_days: float = 180.0,
    anchor_coverage: float = 0.50,
    boundary_recall: float = 0.88,
    false_boundary_rate: float = 0.02,
    duplicate_rate: float = 0.0,
    late_rate: float = 0.0,
    domains: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Generate deterministic longitudinal event streams from process templates.

    ``true_case_id`` is an evaluation label, not an algorithm input. Semantic
    anchors are opaque random tokens created independently of that label. Gap
    parameters are medians of log-normal distributions (log-scale sigma 0.45).
    ``availability_time`` models ingestion delay; correlation itself is based on
    complete event-time batches and is therefore intentionally order-invariant.
    """
    rng = np.random.default_rng(seed)
    rows: List[dict] = []
    eid_counter = 0
    selected_domains = tuple(domains) if domains is not None else tuple(SPECS)
    unknown = set(selected_domains) - set(SPECS)
    if unknown:
        raise ValueError(f"Unknown domains: {sorted(unknown)}")
    for domain in selected_domains:
        spec = SPECS[domain]
        for entity_i in range(entities_per_domain):
            entity = f"{domain}-E{entity_i:04d}"
            n_cases = max(2, int(rng.poisson(mean_cases_per_entity - 1.0) + 1))
            # clustered start centers deliberately create overlapping cases.
            centers = rng.uniform(0, horizon_days * 24, size=max(1, n_cases // 2))
            starts = np.array([rng.choice(centers) + rng.normal(0, 36) for _ in range(n_cases)])
            starts = np.clip(starts, 0, horizon_days * 24)
            for ci, start in enumerate(starts):
                true_case = f"{entity}-C{ci:03d}"
                variant = spec.variants[int(rng.integers(0, len(spec.variants)))]
                # Opaque episode token: it never embeds or exposes true_case_id.
                anchor_token = f"A-{int(rng.integers(0, 2**63, dtype=np.int64)):016x}"
                t = float(start)
                case_event_ids: List[str] = []
                for pos, activity in enumerate(variant):
                    family = spec.family[activity]
                    if pos > 0:
                        median = spec.gap_medians.get(family, 24.0)
                        t += float(rng.lognormal(np.log(max(median, 0.5)), 0.45))
                    event_id = f"EV{eid_counter:09d}"
                    eid_counter += 1
                    case_event_ids.append(event_id)
                    is_terminal = activity in spec.terminal
                    boundary = (is_terminal and rng.random() < boundary_recall) or (
                        not is_terminal and rng.random() < false_boundary_rate
                    )
                    anchor = anchor_token if rng.random() < anchor_coverage else None
                    delay = float(rng.exponential(24.0)) if rng.random() < late_rate else float(rng.exponential(0.25))
                    rows.append({
                        "event_id": event_id,
                        "entity_id": entity,
                        "true_case_id": true_case,
                        "activity": activity,
                        "family": family,
                        "event_time": t,
                        "availability_time": t + delay,
                        "anchor": anchor,
                        "duplicate_of": None,
                        "boundary": bool(boundary),
                        "domain": domain,
                        "source": _source_for(domain, activity, family),
                    })
                # Explicit duplicate replays reference their source event.
                for source_id in list(case_event_ids):
                    if rng.random() < duplicate_rate:
                        src = next(r for r in rows if r["event_id"] == source_id)
                        dup = dict(src)
                        dup["event_id"] = f"EV{eid_counter:09d}"
                        eid_counter += 1
                        dup["duplicate_of"] = source_id
                        dup["availability_time"] = src["availability_time"] + float(rng.uniform(1, 240))
                        dup["boundary"] = False
                        rows.append(dup)
    df = pd.DataFrame(rows)
    return df.sort_values(["availability_time", "event_id"], kind="mergesort").reset_index(drop=True)


def generate_mental_health(seed: int, **kwargs) -> pd.DataFrame:
    """Generate only the community mental-health workflow configuration."""
    return generate_cross_domain(seed=seed, domains=("healthcare",), **kwargs)


def _source_for(domain: str, activity: str, family: str) -> str:
    """Return a source-system label used only as provenance metadata."""
    if domain == "healthcare":
        if activity == "discharge":
            return "inpatient-discharge"
        if activity in {"telephone_contact", "outreach", "crisis_contact"}:
            return "contact-and-outreach"
        if activity in {"missed_appointment", "rebook", "attendance", "appointment"}:
            return "scheduling"
        if activity in {"medication_due", "administration", "monitoring"}:
            return "medication-register"
        return "community-ehr"
    return f"{domain}-{family}"
