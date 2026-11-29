from collections import defaultdict
from dataclasses import dataclass
from statistics import mean

from ..fridge_replay.contracts import Paired
from ..settings import GROUPS

TRAINED = "trained"
INCUMBENT = "incumbent"

# 独立回放（holdout）中一组至少要有多少笔已观察回执，才允许据此换估法。
MIN_HOLDOUT_SUPPORT = 8

# 两套估法都把至少一半回执估低时，该组不再自动分派，转人工且不占工位。
UNDERESTIMATE_SHARE = 0.5

REASON_LOW_SUPPORT = "HOLDOUT_LOW_SUPPORT"
REASON_UNDERESTIMATE_RISK = "TRAINED_UNDERESTIMATES_MORE"
REASON_DUAL_UNDERESTIMATE = "BOTH_ESTIMATORS_UNDERESTIMATE"


@dataclass(frozen=True)
class GroupVerdict:
    group: str
    selected: str
    manual_review: bool
    observed_support: int
    trained_underestimates: int
    incumbent_underestimates: int
    both_underestimates: int
    trained_mae: float | None
    incumbent_mae: float | None
    reasons: tuple[str, ...]


def _group_rows(holdout: list[Paired]) -> dict[str, list[Paired]]:
    grouped: dict[str, list[Paired]] = defaultdict(list)
    for row in holdout:
        grouped[row.group].append(row)
    return grouped


def _verdict_for(group: str, rows: list[Paired]) -> GroupVerdict:
    observed = [row for row in rows if row.occurred]
    support = len(observed)
    trained_under = sum(row.predicted < row.actual for row in observed)
    incumbent_under = sum(row.incumbent < row.actual for row in observed)
    both_under = sum(
        row.predicted < row.actual and row.incumbent < row.actual for row in observed
    )
    trained_mae = (
        mean(abs(row.actual - row.predicted) for row in observed)
        if observed
        else None
    )
    incumbent_mae = (
        mean(abs(row.actual - row.incumbent) for row in observed)
        if observed
        else None
    )

    reasons: list[str] = []
    if support < MIN_HOLDOUT_SUPPORT:
        # 证据少到不足以判断能否换，留在当班基线，避免用偏移样本掩盖低估。
        reasons.append(REASON_LOW_SUPPORT)
        return GroupVerdict(
            group,
            INCUMBENT,
            False,
            support,
            trained_under,
            incumbent_under,
            both_under,
            trained_mae,
            incumbent_mae,
            tuple(reasons),
        )

    # 两套估法都低估至少一半回执：组内分布已不可信，整组转人工且不占工位。
    if (
        trained_under >= UNDERESTIMATE_SHARE * support
        and incumbent_under >= UNDERESTIMATE_SHARE * support
    ):
        reasons.append(REASON_DUAL_UNDERESTIMATE)
        return GroupVerdict(
            group,
            INCUMBENT,
            True,
            support,
            trained_under,
            incumbent_under,
            both_under,
            trained_mae,
            incumbent_mae,
            tuple(reasons),
        )

    # 新估法低估回执更多时，即使平均误差下降也不换：低估会让复温窗口排短。
    if trained_under > incumbent_under:
        reasons.append(REASON_UNDERESTIMATE_RISK)
        return GroupVerdict(
            group,
            INCUMBENT,
            False,
            support,
            trained_under,
            incumbent_under,
            both_under,
            trained_mae,
            incumbent_mae,
            tuple(reasons),
        )

    return GroupVerdict(
        group,
        TRAINED,
        False,
        support,
        trained_under,
        incumbent_under,
        both_under,
        trained_mae,
        incumbent_mae,
        (),
    )


def select_estimators(holdout: list[Paired]) -> dict[str, GroupVerdict]:
    """按门店组选定当班复温估法。

    只接受独立回放段回执：训练段与校准段的回执参与过拟合或校准，
    不计入这里的换法证据，避免数据泄漏。没有任何回放回执的组按证据不足处理。
    """
    grouped = _group_rows(holdout)
    return {group: _verdict_for(group, grouped.get(group, [])) for group in GROUPS}


def as_report(verdicts: dict[str, GroupVerdict]) -> dict:
    return {
        group: {
            "selected": verdict.selected,
            "manual_review": verdict.manual_review,
            "observed_support": verdict.observed_support,
            "trained_underestimates": verdict.trained_underestimates,
            "incumbent_underestimates": verdict.incumbent_underestimates,
            "both_underestimates": verdict.both_underestimates,
            "trained_mae": (
                round(verdict.trained_mae, 7)
                if verdict.trained_mae is not None
                else None
            ),
            "incumbent_mae": (
                round(verdict.incumbent_mae, 7)
                if verdict.incumbent_mae is not None
                else None
            ),
            "reasons": list(verdict.reasons),
        }
        for group, verdict in sorted(verdicts.items())
    }
