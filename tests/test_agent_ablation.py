from scripts.evaluate_agent_ablation import DISCOVERY, ROLES, TEST, selects_entry


def test_removing_vote_keeps_threshold_and_can_release_opposed_signals():
    def signal(*directions):
        return {"specialists": [{"vote": direction} for direction in directions]}

    weak_up = signal("up", "skip", "up", "skip", "skip")
    opposed = signal("up", "down", "up", "skip", "skip")
    assert selects_entry(weak_up, None)
    assert not selects_entry(weak_up, ROLES.index("trend"))
    assert not selects_entry(opposed, None)
    assert selects_entry(opposed, ROLES.index("candles"))
    assert max(DISCOVERY) < min(TEST)
