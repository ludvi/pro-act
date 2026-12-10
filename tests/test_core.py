from __future__ import annotations

import pandas as pd
from sklearn.metrics import adjusted_rand_score

from proact_icpm.algorithms import proact_semantic
from proact_icpm.generators import DEFAULT_COMPATIBILITY


def _events():
    return pd.DataFrame([
        dict(event_id="e1", entity_id="p1", true_case_id="c1", activity="a", family="intake", event_time=0.0, availability_time=0.0, anchor="A1", duplicate_of=None, boundary=False, source="s", domain="x"),
        dict(event_id="e2", entity_id="p1", true_case_id="c1", activity="b", family="assessment", event_time=2.0, availability_time=2.0, anchor=None, duplicate_of=None, boundary=True, source="s", domain="x"),
        dict(event_id="e3", entity_id="p1", true_case_id="c2", activity="a", family="intake", event_time=3.0, availability_time=3.0, anchor="A2", duplicate_of=None, boundary=False, source="s", domain="x"),
        dict(event_id="e4", entity_id="p1", true_case_id="c2", activity="b", family="assessment", event_time=4.0, availability_time=4.0, anchor="A2", duplicate_of=None, boundary=True, source="s", domain="x"),
        dict(event_id="e5", entity_id="p1", true_case_id="c1", activity="b", family="assessment", event_time=2.0, availability_time=40.0, anchor=None, duplicate_of="e2", boundary=False, source="s", domain="x"),
    ])


def test_duplicate_link_is_idempotent():
    df = _events()
    pred = proact_semantic(df, DEFAULT_COMPATIBILITY)
    labels = dict(zip(df.event_id, pred))
    assert labels["e2"] == labels["e5"]


def test_terminal_boundary_separates_successive_cases():
    df = _events().iloc[:4].copy()
    pred = proact_semantic(df, DEFAULT_COMPATIBILITY)
    labels = dict(zip(df.event_id, pred))
    assert labels["e1"] == labels["e2"]
    assert labels["e3"] == labels["e4"]
    assert labels["e1"] != labels["e3"]


def test_terminal_boundary_does_not_close_parallel_episode():
    df = pd.DataFrame([
        dict(event_id="a1", entity_id="p1", activity="referral", family="intake", event_time=0.0, anchor="A1", duplicate_of=None, boundary=False),
        dict(event_id="b1", entity_id="p1", activity="telephone_contact", family="assessment", event_time=0.5, anchor="A2", duplicate_of=None, boundary=False),
        dict(event_id="a2", entity_id="p1", activity="close", family="closure", event_time=1.0, anchor="A1", duplicate_of=None, boundary=True),
        dict(event_id="b2", entity_id="p1", activity="administration", family="decision", event_time=2.0, anchor=None, duplicate_of=None, boundary=False),
    ])
    pred = proact_semantic(df, DEFAULT_COMPATIBILITY)
    labels = dict(zip(df.event_id, pred))
    assert labels["a1"] == labels["a2"]
    assert labels["b1"] == labels["b2"]
    assert labels["a1"] != labels["b1"]


def test_arrival_order_invariance():
    df = _events()
    p1 = proact_semantic(df, DEFAULT_COMPATIBILITY)
    shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)
    p2 = proact_semantic(shuffled, DEFAULT_COMPATIBILITY)
    map2 = dict(zip(shuffled.event_id, p2))
    aligned = df.event_id.map(map2)
    assert adjusted_rand_score(p1, aligned) == 1.0


def test_anchor_is_scoped_to_entity():
    import pandas as pd
    from proact_icpm.algorithms import proact_semantic, proact_hybrid, train_transition_model
    from proact_icpm.generators import DEFAULT_COMPATIBILITY, generate_cross_domain

    events = pd.DataFrame([
        dict(event_id="e1", entity_id="A", activity="intake", family="intake", event_time=0.0, anchor="shared", duplicate_of=None, boundary=False, true_case_id="A1"),
        dict(event_id="e2", entity_id="B", activity="intake", family="intake", event_time=0.0, anchor="shared", duplicate_of=None, boundary=False, true_case_id="B1"),
    ])
    sem = proact_semantic(events, DEFAULT_COMPATIBILITY)
    assert sem.iloc[0] != sem.iloc[1]

    dev = generate_cross_domain(123, entities_per_domain=2)
    model = train_transition_model(dev)
    hyb = proact_hybrid(events, DEFAULT_COMPATIBILITY, model)
    assert hyb.iloc[0] != hyb.iloc[1]


def test_correlation_does_not_require_hidden_case_id():
    from proact_icpm.algorithms import proact_hybrid, train_transition_model
    from proact_icpm.generators import generate_cross_domain

    dev = generate_cross_domain(321, entities_per_domain=2)
    model = train_transition_model(dev)
    observed = _events().drop(columns=["true_case_id"])

    sem = proact_semantic(observed, DEFAULT_COMPATIBILITY)
    hyb = proact_hybrid(observed, DEFAULT_COMPATIBILITY, model)
    assert len(sem) == len(observed)
    assert len(hyb) == len(observed)


def test_synthetic_anchors_are_opaque():
    from proact_icpm.generators import generate_cross_domain

    df = generate_cross_domain(777, entities_per_domain=2, anchor_coverage=1.0)
    assert not any(
        str(row.true_case_id) in str(row.anchor)
        for row in df.itertuples(index=False)
    )


def test_frozen_dfg_replay_is_perfect_on_its_own_reference_log():
    from proact_icpm.metrics import build_reference_dfg, dfg_replay_metrics

    df = _events().iloc[:4].copy()
    model = build_reference_dfg(df, label_col="true_case_id")
    score = dfg_replay_metrics(df, model, label_col="true_case_id")
    assert score["dfg_replay_fitness"] == 1.0
    assert score["dfg_model_coverage"] == 1.0
    assert score["dfg_conformance_f1"] == 1.0
