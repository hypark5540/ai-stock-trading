from __future__ import annotations

import numpy as np
import pandas as pd


def _allocate(
    scores: pd.DataFrame,
    *,
    max_gross: float,
    max_position: float,
    max_positions: int,
) -> pd.DataFrame:
    ranks = scores.rank(axis=1, ascending=False, method="first")
    selected = scores.where((scores > 0) & (ranks <= max_positions), 0.0)
    weights = pd.DataFrame(0.0, index=scores.index, columns=scores.columns)
    for day in scores.index:
        row = selected.loc[day]
        active = row[row > 0]
        if active.empty:
            continue
        proportional = active.div(active.sum()) * max_gross
        proportional = proportional.clip(upper=max_position)
        # Redistribute unused exposure only to names below the cap.
        for _ in range(max_positions):
            remaining = max_gross - float(proportional.sum())
            uncapped = proportional[proportional < max_position - 1e-12]
            if remaining <= 1e-12 or uncapped.empty:
                break
            increment = active.loc[uncapped.index].div(active.loc[uncapped.index].sum()) * remaining
            proportional.loc[uncapped.index] = (
                proportional.loc[uncapped.index] + increment
            ).clip(upper=max_position)
        weights.loc[day, proportional.index] = proportional
    return weights


def build_rule_ensemble(
    strategy_weights: dict[str, pd.DataFrame],
    *,
    max_gross: float = 0.90,
    max_position: float = 0.20,
    max_positions: int = 5,
) -> pd.DataFrame:
    if not strategy_weights:
        raise ValueError("At least one strategy is required")
    aligned = [frame.sort_index() for frame in strategy_weights.values()]
    common_index = aligned[0].index
    common_columns = aligned[0].columns
    for frame in aligned[1:]:
        common_index = common_index.union(frame.index)
        common_columns = common_columns.union(frame.columns)
    average = sum(
        frame.reindex(index=common_index, columns=common_columns).fillna(0.0)
        for frame in aligned
    ) / len(aligned)
    return _allocate(
        average,
        max_gross=max_gross,
        max_position=max_position,
        max_positions=max_positions,
    )


def rule_candidate_panel(strategy_weights: dict[str, pd.DataFrame]) -> pd.DataFrame:
    if not strategy_weights:
        raise ValueError("At least one strategy is required")
    positives = [(weights > 0).astype(float) for weights in strategy_weights.values()]
    aligned_index = positives[0].index
    aligned_columns = positives[0].columns
    for frame in positives[1:]:
        aligned_index = aligned_index.union(frame.index)
        aligned_columns = aligned_columns.union(frame.columns)
    vote_count = sum(
        frame.reindex(index=aligned_index, columns=aligned_columns).fillna(0.0)
        for frame in positives
    )
    vote_share = vote_count / len(positives)
    candidate = pd.DataFrame(
        {
            "rule_vote_count": vote_count.stack(future_stack=True),
            "candidate_score": vote_share.stack(future_stack=True),
        }
    )
    candidate.index = candidate.index.set_names(["date", "ticker"])
    return candidate


def ml_meta_weights(
    base_weights: pd.DataFrame,
    predictions: pd.DataFrame,
    *,
    probability_threshold: float,
    max_gross: float = 0.90,
    max_position: float = 0.20,
    max_positions: int = 5,
) -> pd.DataFrame:
    """Use ML only to filter and relatively reweight rule candidates.

    The allocator restores exposure up to its configured gross/cap limits whenever
    candidates survive, so probability confidence is not an absolute cash-allocation
    control.
    """

    probability = predictions["probability"].unstack("ticker").reindex(
        index=base_weights.index,
        columns=base_weights.columns,
    )
    confidence = ((probability - 0.5) * 2).clip(lower=0, upper=1)
    score = base_weights.mul(confidence).where(
        (base_weights > 0) & (probability >= probability_threshold),
        0.0,
    )
    raw = _allocate(
        score,
        max_gross=max_gross,
        max_position=max_position,
        max_positions=max_positions,
    )

    # Rebalance once per observed week and carry the close-time target until the next
    # weekly decision. The first observed trading day is used, avoiding knowledge of
    # whether a later day will become a holiday.
    periods = raw.index.to_period("W-FRI")
    rebalance = np.r_[True, periods[1:] != periods[:-1]]
    weekly = raw.where(pd.Series(rebalance, index=raw.index), np.nan).ffill().fillna(0.0)
    no_prediction = probability.notna().any(axis=1)
    return weekly.where(no_prediction, 0.0)
