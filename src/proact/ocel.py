from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import pandas as pd


def export_ocel2_json(events: pd.DataFrame, path: Path) -> None:
    """Export a compact OCEL 2.0-like JSON representation for artifact exchange.

    The schema follows the OCEL 2.0 conceptual structure (event types, object
    types, events, objects). It intentionally keeps only fields needed by the
    benchmark and is accompanied by the original CSV.
    """
    objects: Dict[str, dict] = {}
    for entity in events["entity_id"].astype(str).unique():
        objects[entity] = {"id": entity, "type": "entity", "attributes": []}
    for anchor in events["anchor"].dropna().astype(str).unique():
        objects[anchor] = {"id": anchor, "type": "semantic_anchor", "attributes": []}

    out_events = []
    for row in events.itertuples(index=False):
        rels = [{"objectId": str(row.entity_id), "qualifier": "subject"}]
        if pd.notna(row.anchor) and str(row.anchor):
            rels.append({"objectId": str(row.anchor), "qualifier": "anchor"})
        out_events.append({
            "id": str(row.event_id),
            "type": str(row.activity),
            "time": pd.to_datetime(float(row.event_time), unit="h", origin="unix", utc=True).isoformat(),
            "attributes": [
                {"name": "family", "value": str(row.family)},
                {"name": "source", "value": str(row.source)},
                {"name": "boundary", "value": bool(row.boundary)},
            ],
            "relationships": rels,
        })
    payload = {
        "objectTypes": [
            {"name": "entity", "attributes": []},
            {"name": "semantic_anchor", "attributes": []},
        ],
        "eventTypes": [
            {"name": str(a), "attributes": [{"name": "family", "type": "string"}]}
            for a in sorted(events["activity"].astype(str).unique())
        ],
        "objects": list(objects.values()),
        "events": out_events,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
