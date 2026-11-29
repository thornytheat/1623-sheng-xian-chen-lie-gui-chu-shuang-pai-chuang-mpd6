from dataclasses import replace

import pytest

from frostslot.cabinet_telemetry.contracts import Observation
from frostslot.coil_condition.contracts import Signal
from frostslot.fridge_replay.contracts import ScoreCard
from frostslot.store_regimes.contracts import Gate
from frostslot.trade_windows.contracts import Request
from frostslot.trade_windows.domain import project_request, resource_limit
from frostslot.trade_windows.service import allocate_requests
from frostslot.settings import FIELD_BOUNDS, GROUPS


def _card(*, estimate, prior, operative):
    record = Observation(
        "LOCK",
        GROUPS[0],
        12,
        12,
        1,
        30,
        {key: (lo + hi) / 2 for key, (lo, hi) in FIELD_BOUNDS.items()},
    )
    signal = Signal(record, (1.0, 1.0, 1.0, 1.0), (0.0, 0.0, 0.0, 0.0), (), GROUPS[0])
    return ScoreCard(signal, estimate, prior, None, None, operative)


def case(case_id="A", cohort="one", priority=8.0, unit=1, slot=37, status="candidate"):
    source = "incumbent" if status == "manual" else "trained"
    return Request(
        case_id,
        cohort,
        12,
        slot,
        cohort,
        unit,
        priority,
        None,
        None,
        priority,
        source,
        status,
        "BASE",
        (),
        "待复核",
    )


def test_prohibited_entries_never_spend():
    # TRAP-19
    prohibited = [
        case("C", status="manual"),
        case("B", status="held"),
        case("D", status="monitor"),
    ]
    attempt = allocate_requests([*prohibited, case("A")], 15)
    assert attempt.used == 1
    assert [row.case_id for row in attempt.decisions if row.status == "allocated"] == [
        "A"
    ]
    assert {r.status for r in attempt.decisions if r.case_id != "A"} == {
        "manual",
        "held",
        "monitor",
    }


def test_quota_cannot_fragment_one_case():
    batch = allocate_requests([case("A", unit=3), case("B", unit=2)], 1)
    assert batch.used == 0 and len(batch.decisions) == 2
    assert {r.units for r in batch.decisions} == {2, 3}
    assert all(row.status == "deferred" for row in batch.decisions)


def test_resource_caps_bound_even_when_total_remains():
    cases = [case(str(i), slot=2 * i) for i in range(20)]
    batch = allocate_requests(cases, 20)
    assert batch.resource_use.get("one", 0) == resource_limit(20)
    assert batch.used < batch.capacity


def test_invalid_quota_and_duplicate_case_are_rejected():
    for capacity in (-1, 101, 3.1, True):
        with pytest.raises(ValueError, match="额度"):
            allocate_requests([], capacity)
    with pytest.raises(ValueError, match="重复"):
        allocate_requests([case(), case(priority=0.3)], 9)


def test_equal_priorities_produce_same_plan_in_any_order():
    listings = [
        case("E", slot=55),
        case("A", slot=55),
        case("C", cohort="two", slot=55),
    ]
    assert allocate_requests(listings, 12) == allocate_requests(listings[::-1], 12)


def test_seeded_default_respects_all_resource_limits(report):
    body = report.body
    assert body["summary"]["proposed"] > 0
    assert sum(body["resource"].values()) == body["summary"]["used"]
    assert all(
        c <= resource_limit(body["summary"]["capacity"])
        for c in body["resource"].values()
    )
    permitted = {r["case_id"] for r in body["decisions"] if r["status"] == "allocated"}
    assert all(not body["row_evidence"][key]["trust_reasons"] for key in permitted)


def test_zero_capacity_preserves_existing_hard_lock():
    items = [case("A"), case("B", status="held")]
    batch = allocate_requests(items, 0)
    assert batch.used == 0
    assert [(row.case_id, row.status) for row in batch.decisions] == [
        ("A", "deferred"),
        ("B", "held"),
    ]


def test_held_request_uses_selected_estimator_not_the_unselected_trained_one():
    # 组当班选择基线（operative=prior），门限放行但单据被业务锁拦下：
    # 投影上的估值得分仍必须是当班基线，不能夹带未选中的新估法。
    card = _card(estimate=110.96, prior=65.32, operative=65.32)
    # 占用销售窗口触发 BUSINESS_LOCK，且关键测量齐全。
    locked_record = replace(
        card.signal.record,
        reported={**card.signal.record.reported, "occupancy": 90.0, "idle_window": 20.0},
    )
    locked = replace(card, signal=replace(card.signal, record=locked_record))
    request = project_request(locked, Gate(True, (), "trained"))
    assert request.status == "held" and request.reason == "BUSINESS_LOCK"
    assert request.estimate == pytest.approx(65.32, abs=1e-6)
    assert request.source == "trained"


def test_operative_score_drives_priority_and_units_when_trained_selected():
    card = _card(estimate=40.0, prior=20.0, operative=40.0)
    request = project_request(card, Gate(True, (), "trained"))
    assert request.estimate == pytest.approx(40.0)
    baseline_request = project_request(
        replace(card, operative=20.0), Gate(True, (), "trained")
    )
    assert baseline_request.estimate == pytest.approx(20.0)
    assert request.priority >= baseline_request.priority
