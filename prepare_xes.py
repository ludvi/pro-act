#!/usr/bin/env python3
"""Convert a local XES/XES.GZ event log into the benchmark CSV schema.

This script intentionally does not redistribute third-party logs. Download a
log from its official repository, then point this script at the local file.
The original case identifier is retained only as ground truth.
"""
from __future__ import annotations

import argparse
import gzip
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd


def value(node):
    return node.attrib.get("value")


def parse_xes(path: Path) -> pd.DataFrame:
    opener = gzip.open if path.suffix == ".gz" else open
    rows = []
    with opener(path, "rb") as fh:
        root = ET.parse(fh).getroot()
    ns = ""
    if root.tag.startswith("{"):
        ns = root.tag.split("}")[0] + "}"
    event_counter = 0
    for trace_i, trace in enumerate(root.findall(f"{ns}trace")):
        attrs = {n.attrib.get("key"): value(n) for n in trace if not n.tag.endswith("event")}
        case_id = attrs.get("concept:name", f"case-{trace_i}")
        for event in trace.findall(f"{ns}event"):
            eattrs = {n.attrib.get("key"): value(n) for n in event}
            activity = eattrs.get("concept:name", "unknown")
            timestamp = pd.to_datetime(eattrs.get("time:timestamp"), utc=True, errors="coerce")
            rows.append({
                "event_id": f"xes-{event_counter:09d}",
                "true_case_id": str(case_id),
                "activity": str(activity),
                "timestamp": timestamp,
                **{f"attr:{k}": v for k, v in eattrs.items() if k not in {"concept:name", "time:timestamp"}},
            })
            event_counter += 1
    df = pd.DataFrame(rows)
    if df["timestamp"].isna().any():
        raise ValueError("Some events lack a parseable time:timestamp attribute")
    return df.sort_values(["timestamp", "event_id"], kind="mergesort").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    df = parse_xes(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"wrote {len(df):,} events from {df.true_case_id.nunique():,} cases to {args.output}")


if __name__ == "__main__":
    main()
