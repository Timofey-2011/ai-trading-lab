from math import tanh


WAIT_BARS = 3
LEARNING_RATE = 0.12
MIN_OVERRIDE_SCORE = 0.30


def exit_stats():
    return {"correct": 0, "wrong": 0, "ties": 0, "updates": 0,
            "overrides": 0, "override_correct": 0, "override_wrong": 0}


def exit_features(bars, vote):
    close = bars[-1]["close"]
    recent = bars[-6:]
    low = min(bar["low"] for bar in recent)
    high = max(bar["high"] for bar in recent)
    return [
        1.0,
        tanh(250 * (close / bars[-2]["close"] - 1)),
        tanh(100 * (close / recent[0]["close"] - 1)),
        2 * (close - low) / (high - low) - 1 if high > low else 0.0,
        (vote["down"] - vote["up"]) / 5,
    ]


def choose_exit(features, weights, baseline, *, cautious=False):
    baseline_score = 0.15 if baseline else -0.15
    score = baseline_score + sum(value * weight for value, weight in zip(features, weights))
    if cautious and abs(score) < MIN_OVERRIDE_SCORE:
        return baseline
    return score > 0


def review_exits(previous, index, net_proceeds, *, train):
    # Each example carries its original decision and is scored only once.
    weights = list(previous.get("weights", []))
    stats = exit_stats() | previous.get("stats", {})
    pending = []
    reviews = []
    for example in previous.get("pending", []):
        if example["due"] > index:
            pending.append(example)
            continue
        early = net_proceeds(example, example["due"] - WAIT_BARS)
        late = net_proceeds(example, example["due"])
        if example.get("override"):
            stats["overrides"] += 1
        if early == late:
            stats["ties"] += 1
            correct = None
        else:
            correct = example["sell"] == (early > late)
            stats["correct" if correct else "wrong"] += 1
            if example.get("override"):
                stats["override_correct" if correct else "override_wrong"] += 1
            if train and not correct:
                # Update in the direction of the observed better outcome.
                direction = 1 if early > late else -1
                features = example["features"]
                weights = [max(-1.0, min(1.0, weight + LEARNING_RATE * direction * value))
                           for weight, value in zip(weights or [0.0] * len(features), features)]
                stats["updates"] += 1
        reviews.append({"pair": example["pair"], "decision_at": example["decision_at"],
                        "sell": example["sell"], "early": early, "late": late, "correct": correct,
                        "override": example.get("override", False)})
    return {"weights": weights, "stats": stats, "pending": pending}, reviews
