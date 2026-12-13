from .day_exit import WAIT_BARS
from .patterns import GEOMETRY_LABELS, NEUTRAL, TA_PATTERNS


PATTERN_POLICIES = ("patterns_equal", "patterns_weighted")
PATTERN_KINDS = tuple(GEOMETRY_LABELS) + tuple(kind for kind, _ in TA_PATTERNS.values() if kind not in NEUTRAL)


def pattern_ballots(matches, results):
    seen = set()
    ballots = []
    for hit in sorted(matches, key=lambda match: match["age"]):
        key = (hit["kind"], hit["direction"])
        if key in seen:
            continue
        seen.add(key)
        correct, total = results.get(hit["kind"], (0, 0))
        weight = 2 * (correct + 4) / (total + 8)
        ballots.append({**hit, "weight": weight, "examples": total})
    return ballots


def group_vote(ballots, category):
    group = [hit for hit in ballots if hit["category"] == category]
    score = sum(hit["weight"] * (1 if hit["direction"] == "up" else -1) for hit in group)
    if not group or abs(score) < 0.15 * len(group):
        return "skip"
    return "up" if score > 0 else "down"


def exit_pattern_features(ballots):
    strengths = {}
    for hit in ballots:
        sign = 1 if hit["direction"] == "down" else -1
        strengths[hit["kind"]] = strengths.get(hit["kind"], 0) + sign / (1 + hit["age"])
    # Each category contributes at most one unit of absolute feature weight.
    chart_total = sum(abs(strengths.get(kind, 0)) for kind in GEOMETRY_LABELS)
    candle_total = sum(abs(value) for kind, value in strengths.items() if kind not in GEOMETRY_LABELS)
    return [strengths.get(kind, 0) / max(1, chart_total if kind in GEOMETRY_LABELS else candle_total)
            for kind in PATTERN_KINDS]


def review_pattern_votes(previous, index, opening):
    results = dict(previous.get("results", {}))
    pending = []
    for example in previous.get("pending", []):
        due = example["due"]
        if due > index:
            pending.append(example)
            continue
        initial = opening(example["pair"], due - WAIT_BARS)
        later = opening(example["pair"], due)
        if initial != later:
            correct, total = results.get(example["kind"], (0, 0))
            right = (later > initial) == (example["direction"] == "up")
            results[example["kind"]] = [correct + int(right), total + 1]
    return {"pending": pending, "results": results}
