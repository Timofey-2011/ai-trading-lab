"""Tabular Q-learning for coordinating entry and exit signals in the day replay."""

from random import Random
from typing import Literal


RLPolicy = Literal["rl", "rl_frozen", "rl_flow", "rl_flow_frozen"]
TRAINING_POLICIES = ("rl", "rl_flow")
FROZEN_POLICIES = ("rl_frozen", "rl_flow_frozen")
FLOW_POLICIES = ("rl_flow", "rl_flow_frozen")
RL_POLICIES = (*TRAINING_POLICIES, *FROZEN_POLICIES)
VERSION = 1
SEED = 42
ALPHA = 0.15
GAMMA = 0.95
EPSILON = 0.15

# Each action enables or suppresses the ensemble's entry and early exit signals.
ACTIONS = {
    "ensemble": (True, True),
    "timer": (True, False),
    "wait": (False, False),
    "exit_only": (False, True),
}


def new_checkpoint(previous=None):
    previous = previous or {}
    return {
        "version": VERSION,
        "q": previous.get("q", {}),
        "updates": previous.get("updates", 0),
        "day_updates": 0,
        "pending": None,
    }


def observe(votes, positions, equity, cash, index, count, slots):
    can_signal_exit = index < count - 2
    ready = set(positions)
    if can_signal_exit:
        ready = {pair for pair, position in positions.items() if position["expires"] > index}
    sells = can_signal_exit and any(votes[pair]["vote"] == "down" for pair in ready)
    buys = (can_signal_exit and cash >= 2 and equity >= 20
            and (len(ready) < slots or sells)
            and any(pair not in positions and vote["vote"] == "up" for pair, vote in votes.items()))
    actions = {}
    for action, (enter, exit_) in ACTIONS.items():
        # A signal exit can free a slot for a new entry at the same opening.
        has_room = len(ready) < slots or (exit_ and sells)
        effect = (enter and buys and has_room, exit_ and sells)
        actions.setdefault(effect, action)
    breadth = sum(vote["vote"] == "up" for vote in votes.values()) - sum(
        vote["vote"] == "down" for vote in votes.values()
    )
    regime = (breadth > 0) - (breadth < 0)
    net = sum(position["value"] - position["cost"] for position in positions.values())
    pnl = (net > 0) - (net < 0)
    key = f"{int(buys)}:{int(sells)}:{len(positions)}:{len(ready)}:{regime}:{pnl}"
    if buys:
        candidates = [vote for pair, vote in votes.items() if pair not in positions and vote["vote"] == "up"]
        bands = [vote["expected_net_band"] for vote in candidates if "expected_net_band" in vote]
        estimates = [vote["expected_net_bps"] for vote in candidates if "expected_net_bps" in vote]
        if bands:
            key = f"{key}:meta_rank:{max(bands)}"
        elif estimates:
            best = max(estimates)
            bucket = -1 if best < 0 else 0 if best < 10 else 1
            key = f"{key}:meta:{bucket}"
    return key, tuple(actions.values())


def decide(checkpoint, *, observation, equity, budget, train, day, index):
    """Learn from the preceding candle transition, then select the current action."""
    key, legal = observation
    q = checkpoint["q"]
    pending = checkpoint["pending"]
    reward = None
    updated = train and pending is not None
    if pending is not None:
        reward = 10_000 * (equity - pending["equity"]) / budget
    if updated:
        old_key, old_action = pending["key"], pending["action"]
        row = q.get(old_key, {})
        value = row.get(old_action, 0.0)
        target = reward + GAMMA * max((q.get(key, {}).get(action, 0.0) for action in legal), default=0.0)
        q = {**q, old_key: {**row, old_action: value + ALPHA * (target - value)}}
    action = None
    explored = False
    if legal:
        action = max(legal, key=lambda item: q.get(key, {}).get(item, 0.0))
        if train and len(legal) > 1:
            rng = Random(f"{SEED}:{day}:{index}")
            explored = rng.random() < EPSILON
            if explored:
                action = rng.choice(legal)
    state = {
        **checkpoint,
        "q": q,
        "updates": checkpoint["updates"] + int(updated),
        "day_updates": checkpoint["day_updates"] + int(updated),
        "pending": {"key": key, "action": action, "equity": equity} if action else None,
    }
    return state, {"action": action, "explored": explored, "reward_bps": reward}
