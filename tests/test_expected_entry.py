import numpy as np

from scripts.evaluate_expected_entry import TEST, TRAIN, VALIDATION, accepted_at, conservative_scores


def test_expected_entry_splits_are_disjoint_and_chronological():
    assert max(TRAIN) < min(VALIDATION)
    assert max(VALIDATION) < min(TEST)


def test_expected_entry_abstains_when_predictions_disagree_or_clear_no_buffer():
    class Model:
        def __init__(self, predictions):
            self.predictions = predictions

        def predict(self, features):
            return self.predictions

    models = [Model(predictions) for predictions in (
        [0.001, -0.003, 0.0004, 0.0],
        [0.001, 0.001, 0.0004, 0.0],
        [0.001, 0.005, 0.0004, 0.0],
    )]
    scores = conservative_scores(models, np.zeros((4, 1)))
    keys = [(index, "BTCUSDT") for index in range(4)]
    scored = dict(zip(keys, scores, strict=True))
    assert accepted_at(scored, 0) == {keys[0], keys[2]}
    assert accepted_at(scored, 5) == {keys[0]}
