import pytest

from frostslot.engine import plan
from frostslot.recovery_neighbors.selection import REASON_DUAL_UNDERESTIMATE


def test_manual_estimator_group_never_occupies_a_station(report):
    body = report.body
    manual_groups = set(body["manual_estimator_groups"])
    assert manual_groups == {"仓卖一体"}
    allocated = [d for d in body["decisions"] if d["status"] == "allocated"]
    assert allocated and all(d["cohort"] not in manual_groups for d in allocated)
    for decision in body["decisions"]:
        if decision["cohort"] in manual_groups:
            assert decision["status"] in {"manual", "held", "monitor"}
            assert decision["source"] == "incumbent"
            if decision["status"] == "manual":
                assert REASON_DUAL_UNDERESTIMATE in decision["details"]


def test_window_estimate_uses_the_selected_estimator(report):
    body = report.body
    for decision in body["decisions"]:
        evidence = body["row_evidence"][decision["case_id"]]
        gate_passed = not evidence["trust_reasons"]
        if evidence["selected_estimator"] == "trained" and gate_passed:
            # 组选新估法且门限放行：排窗与业务锁计算都使用新估法。
            assert decision["estimate"] == pytest.approx(
                evidence["trained_estimate"], abs=1e-6
            )
        else:
            # 组留基线或门限不放行：一律取组内基线，业务锁单据也不例外。
            assert decision["estimate"] == pytest.approx(
                evidence["incumbent_estimate"], abs=1e-6
            )


def test_business_locks_still_block_before_any_station_is_spent(report):
    # 原有保护锁照旧：被业务锁拦下的单据保持 held，不进入候选，也不消耗额度。
    body = report.body
    held = [d for d in body["decisions"] if d["status"] == "held"]
    assert held
    assert all(d["reason"] in {"BUSINESS_LOCK", "WINDOW_TOO_SHORT", "CROSS_SHIFT"} for d in held)
    total_allocated = sum(d["units"] for d in body["decisions"] if d["status"] == "allocated")
    assert total_allocated == body["summary"]["used"] <= body["summary"]["capacity"]


def test_selection_evidence_is_part_of_the_replay_report(report):
    body = report.body
    selection = body["evaluation"]["estimator_selection"]
    assert body["estimator_selection"] == selection
    for group, entry in selection.items():
        assert entry["observed_support"] >= 1
        assert {"selected", "manual_review", "reasons", "trained_mae"} <= set(entry)
    # 行级证据带上该组当班估法，支持逐单回查。
    first = next(iter(body["row_evidence"].values()))
    assert first["selected_estimator"] in {"trained", "incumbent"}
    assert "estimator_reasons" in first
