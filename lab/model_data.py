from dataclasses import dataclass

import numpy as np

from .market_features import market_indicators

from .patterns import GEOMETRY_LABELS, TA_PATTERNS, analyze_patterns, candle_segments

LOOKBACK = 24
SEQUENCE = 12
FEATURE_VERSION = 1
BASE_COLUMNS = ("return_1", "return_4", "return_12", "body", "range", "volatility",
                "distance_from_mean", "relative_volume")
PATTERN_COLUMNS = (*GEOMETRY_LABELS, *(kind for kind, _ in TA_PATTERNS.values()), "chart_direction", "candle_direction")


class TrainingDataError(Exception):
    pass


@dataclass(frozen=True)
class Samples:
    basic: np.ndarray
    with_patterns: np.ndarray
    with_indicators: np.ndarray
    sequences: np.ndarray
    target: np.ndarray
    momentum: np.ndarray
    decision_at: np.ndarray
    outcome_at: np.ndarray


def feature_steps(segment, step, patterns):
    if len(segment) >= LOOKBACK + SEQUENCE:
        prices = np.asarray([[bar[key] for key in ("open", "high", "low", "close", "volume")] for bar in segment])
        open_, high, low, close, volume = prices.T
        changes = np.diff(np.log(close))
        markers = {}
        for hit in patterns:
            markers.setdefault(hit["confirmed_at"], []).append(hit)
        history = []
        for index in range(LOOKBACK, len(segment)):
            recent = close[index - LOOKBACK:index]
            avg_volume = volume[index - LOOKBACK:index].mean()
            row = [
                changes[index - 1], np.log(close[index] / close[index - 4]), np.log(close[index] / close[index - 12]),
                (close[index] - open_[index]) / open_[index], (high[index] - low[index]) / open_[index],
                changes[index - LOOKBACK:index].std(), np.log(close[index] / recent.mean()),
                volume[index] / avg_volume - 1 if avg_volume else 0,
            ]
            history.append(row)
            if len(history) < SEQUENCE:
                continue
            observed = segment[index]
            decision_at = observed["close_time"]
            recent_hits = [hit for offset in range(5) for hit in markers.get(decision_at - step * offset, ())]
            kinds = {hit["kind"] for hit in recent_hits}
            directions = {"up": 1, "down": -1, "neutral": 0}
            balances = [
                sum(directions[hit["direction"]] for hit in recent_hits if hit["category"] == category)
                for category in ("chart", "candle")
            ]
            yield index, row, [*row, *(int(name in kinds) for name in PATTERN_COLUMNS[:-2]), *balances], history[-SEQUENCE:]


def build_samples(bars, step: int, horizon: int) -> Samples:
    base_rows, pattern_rows, indicator_rows, sequences, target, last_direction, decision, outcome = ([] for _ in range(8))
    for segment in candle_segments(bars, step):
        if len(segment) < LOOKBACK + SEQUENCE + horizon:
            continue
        indicators = market_indicators(segment)
        for index, row, pattern_row, sequence in feature_steps(segment, step, analyze_patterns(segment, step)["items"]):
            if index + horizon >= len(segment):
                break
            base_rows.append(row)
            pattern_rows.append(pattern_row)
            indicator_rows.append([*pattern_row, *indicators[index]])
            sequences.append(sequence)
            close = segment[index]["close"]
            target.append(segment[index + horizon]["close"] > close)
            last_direction.append(close > segment[index - horizon]["close"])
            decision.append(segment[index]["close_time"])
            outcome.append(segment[index + horizon]["close_time"])
    return Samples(
        np.asarray(base_rows, dtype=np.float32), np.asarray(pattern_rows, dtype=np.float32),
        np.asarray(indicator_rows, dtype=np.float32),
        np.asarray(sequences, dtype=np.float32), np.asarray(target, dtype=np.int32),
        np.asarray(last_direction, dtype=np.int32), np.asarray(decision, dtype=np.int64),
        np.asarray(outcome, dtype=np.int64),
    )


def split_samples(samples: Samples):
    count = len(samples.target)
    if count < 180:
        raise TrainingDataError("Нужно не менее 180 примеров после прогрева и исключения пропусков. Увеличьте период.")
    val_cut, test_cut = int(.60 * count), int(.80 * count)
    index = np.arange(count)
    train = index[(index < val_cut) & (samples.outcome_at < samples.decision_at[val_cut])]
    validation = index[(index >= val_cut) & (index < test_cut) & (samples.outcome_at < samples.decision_at[test_cut])]
    test = index[test_cut:]
    if min(map(len, (train, validation, test))) < 20 or len(np.unique(samples.target[train])) != 2:
        raise TrainingDataError("Для обучения нужны оба класса и достаточно данных в каждом временном наборе.")
    return {"train": train, "validation": validation, "test": test}
