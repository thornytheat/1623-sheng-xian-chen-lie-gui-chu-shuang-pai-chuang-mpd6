import pytest

from frostslot.fridge_replay.contracts import Paired
from frostslot.recovery_neighbors.selection import (
    INCUMBENT,
    MIN_HOLDOUT_SUPPORT,
    REASON_DUAL_UNDERESTIMATE,
    REASON_LOW_SUPPORT,
    REASON_UNDERESTIMATE_RISK,
    TRAINED,
    GroupVerdict,
    as_report,
    select_estimators,
)
from frostslot.settings import GROUPS


def _row(case_id, group, actual, predicted, incumbent, *, occurred=True):
    return Paired(case_id, group, actual, predicted, incumbent, occurred)


def test_thin_evidence_keeps_incumbent_even_if_new_estimator_looks_better():
    # 证据少时不允许换法，即便新估法平均误差更好，防止偏移样本掩盖低估。
    rows = [
        _row(f"g-{i}", GROUPS[0], actual=10.0, predicted=9.9, incumbent=1.0)
        for i in range(MIN_HOLDOUT_SUPPORT - 1)
    ]
    verdict = select_estimators(rows)[GROUPS[0]]
    assert verdict.selected == INCUMBENT
    assert verdict.reasons == (REASON_LOW_SUPPORT,)
    assert verdict.observed_support == MIN_HOLDOUT_SUPPORT - 1
    assert not verdict.manual_review


def test_missing_group_is_treated_as_insufficient_evidence():
    verdict = select_estimators([])[GROUPS[1]]
    assert verdict.selected == INCUMBENT
    assert verdict.observed_support == 0
    assert REASON_LOW_SUPPORT in verdict.reasons


def test_more_underestimates_blocks_switch_despite_lower_average_error():
    # 新估法平均绝对误差更低，但低估回执更多：不换。
    rows = []
    for i in range(10):
        # 新估法 7 笔低估、3 笔高估；基线只低估 2 笔但偏差更大。
        if i < 7:
            predicted, incumbent = 9.0, 12.0
        else:
            predicted, incumbent = 10.5, 6.0
        rows.append(
            _row(f"a-{i}", GROUPS[0], actual=10.0, predicted=predicted, incumbent=incumbent)
        )
    verdict = select_estimators(rows)[GROUPS[0]]
    assert verdict.selected == INCUMBENT
    assert verdict.reasons == (REASON_UNDERESTIMATE_RISK,)
    assert verdict.trained_underestimates == 7
    assert verdict.incumbent_underestimates == 3
    assert verdict.trained_mae < verdict.incumbent_mae


def test_switch_allowed_when_underestimates_not_worse_and_support_is_ample():
    rows = [
        _row(f"b-{i}", GROUPS[2], actual=10.0, predicted=10.5, incumbent=12.0)
        for i in range(10)
    ]
    verdict = select_estimators(rows)[GROUPS[2]]
    assert verdict.selected == TRAINED
    assert verdict.reasons == ()
    assert not verdict.manual_review


def test_equal_underestimate_counts_allow_switch():
    # 双方低估笔数相同且都不到一半：不触发双重低估，平手时允许换。
    rows = [
        _row(f"c-{i}", GROUPS[2], actual=10.0, predicted=9.0, incumbent=9.0)
        for i in range(4)
    ]
    rows += [
        _row(f"c-{i}", GROUPS[2], actual=8.0, predicted=10.0, incumbent=10.0)
        for i in range(4, 10)
    ]
    verdict = select_estimators(rows)[GROUPS[2]]
    assert verdict.selected == TRAINED
    assert verdict.trained_underestimates == verdict.incumbent_underestimates == 4


def test_dual_underestimate_majority_routes_group_to_manual_without_station():
    rows = [
        _row(f"d-{i}", GROUPS[3], actual=20.0, predicted=10.0, incumbent=12.0)
        for i in range(10)
    ]
    verdict = select_estimators(rows)[GROUPS[3]]
    assert verdict.manual_review
    assert verdict.selected == INCUMBENT
    assert verdict.reasons == (REASON_DUAL_UNDERESTIMATE,)
    assert verdict.both_underestimates == 10


def test_dual_underestimate_threshold_uses_at_least_half():
    # 恰好一半被两套估法同时低估，达到"至少一半"门槛。
    rows = [
        _row(f"e-{i}", GROUPS[3], actual=20.0, predicted=10.0, incumbent=12.0)
        for i in range(5)
    ]
    rows += [
        _row(f"f-{i}", GROUPS[3], actual=8.0, predicted=20.0, incumbent=22.0)
        for i in range(5)
    ]
    verdict = select_estimators(rows)[GROUPS[3]]
    assert verdict.manual_review
    assert REASON_DUAL_UNDERESTIMATE in verdict.reasons


def test_only_one_estimator_underestimating_does_not_trigger_manual():
    rows = [
        _row(f"h-{i}", GROUPS[3], actual=20.0, predicted=10.0, incumbent=25.0)
        for i in range(10)
    ]
    verdict = select_estimators(rows)[GROUPS[3]]
    assert not verdict.manual_review
    # 新估法低估更多，平均再好也不换，但这不是双重低估、不转人工。
    assert verdict.selected == INCUMBENT
    assert verdict.reasons == (REASON_UNDERESTIMATE_RISK,)


def test_censored_receipts_do_not_count_as_underestimation_evidence():
    rows = [
        _row(
            f"k-{i}",
            GROUPS[0],
            actual=0.0,
            predicted=1.0,
            incumbent=2.0,
            occurred=False,
        )
        for i in range(20)
    ]
    verdict = select_estimators(rows)[GROUPS[0]]
    assert verdict.observed_support == 0
    assert verdict.selected == INCUMBENT
    assert REASON_LOW_SUPPORT in verdict.reasons


def test_selector_only_uses_independent_holdout_receipts(learning):
    # 参与过拟合/校准的训练段与校准段回执不得进入换法证据。
    intake, fold, _, signals, _, model = learning
    from frostslot.fridge_replay.service import backcheck, paired

    assessment = backcheck(signals, intake, fold, model)
    holdout = paired(
        signals,
        intake,
        fold.calibrate_before,
        fold.validate_before,
        fold.snapshot - 1,
        model,
    )
    training_ids = set(model.training_cases)
    holdout_ids = {row.case_id for row in holdout}
    assert not (training_ids & holdout_ids)
    direct = select_estimators(holdout)
    assert assessment.estimator_verdicts == direct
    for verdict in assessment.estimator_verdicts.values():
        assert isinstance(verdict, GroupVerdict)
        assert verdict.observed_support <= len(holdout)


def test_report_is_json_safe_and_covers_every_group():
    verdicts = select_estimators([])
    report = as_report(verdicts)
    assert set(report) == set(GROUPS)
    for entry in report.values():
        assert entry["selected"] in {TRAINED, INCUMBENT}
        assert isinstance(entry["reasons"], list)
        assert entry["trained_mae"] is None and entry["incumbent_mae"] is None


def test_real_sample_marks_known_systematically_low_group_manual(learning):
    intake, fold, _, signals, _, model = learning
    from frostslot.fridge_replay.service import backcheck

    assessment = backcheck(signals, intake, fold, model)
    verdicts = assessment.estimator_verdicts
    manual = {group for group, v in verdicts.items() if v.manual_review}
    # 样本中仓卖一体两组估法均低估过半，必须转人工；其余组证据充足且选新估法。
    assert manual == {"仓卖一体"}
    for group, verdict in verdicts.items():
        assert verdict.observed_support >= MIN_HOLDOUT_SUPPORT
        if group not in manual:
            assert verdict.selected == TRAINED
