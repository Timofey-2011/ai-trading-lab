from json import loads

import numpy as np

from .market_features import INDICATOR_COLUMNS
from .model_data import BASE_COLUMNS, PATTERN_COLUMNS
from .neural_model import SEED, fit_neural


def metrics(target, scores, threshold=.5):
    guesses = scores >= threshold
    actual = target.astype(bool)
    tp = int(np.sum(guesses & actual))
    tn = int(np.sum(~guesses & ~actual))
    fp = int(np.sum(guesses & ~actual))
    fn = int(np.sum(~guesses & actual))
    return {
        "accuracy": (tp + tn) / len(actual),
        "balanced_accuracy": ((tp / (tp + fn) + tn / (tn + fp)) / 2) if (tp + fn) and (tn + fp) else None,
        "confusion": [[tn, fp], [fn, tp]],
        "brier": float(np.mean((scores - target) ** 2)),
        "growth_precision": tp / (tp + fp) if tp + fp else None,
        "growth_calls": tp + fp,
        "growth_hits": tp,
    }


def run_models(samples, split, device, stage, checkpoint, check):
    import sklearn
    import xgboost as xgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    train, validation, test = (split[name] for name in ("train", "validation", "test"))
    target = samples.target

    def record(name, scores, params, library="builtin", used_device="cpu"):
        check()
        checkpoint(name, {**metrics(target[test], scores), "device": used_device, "library": library},
                   {"scores": scores.tolist(), "model": params})

    class StopRequested(xgb.callback.TrainingCallback):
        def after_iteration(self, model, epoch, evals_log):
            check()
            return False

    threshold = float(np.mean(target[train]))
    record("majority", np.full(len(test), threshold), {"mean_up": threshold})
    record("momentum", samples.momentum[test], {"rule": "previous_horizon_up"})

    stage("logistic")
    with threadpool_limits(limits=2):
        scale = StandardScaler().fit(samples.basic[train])
        classifier = LogisticRegression(alpha=4, max_iter=160, random_state=SEED)
        classifier.fit(scale.transform(samples.basic[train]), target[train])
        scores = classifier.predict_proba(scale.transform(samples.basic[test]))[:, 1]
    record("logistic", scores, {"features": BASE_COLUMNS, "mean": scale.mean_.tolist(),
           "scale": scale.scale_.tolist(), "coef": classifier.coef_.tolist(),
           "intercept": classifier.intercept_.tolist()}, f"scikit-learn {sklearn.__version__}")

    for name, features, columns in (
        ("xgb_basic", samples.basic, BASE_COLUMNS),
        ("xgb_patterns", samples.with_patterns, (*BASE_COLUMNS, *PATTERN_COLUMNS)),
        ("xgb_indicators", samples.with_indicators, (*BASE_COLUMNS, *PATTERN_COLUMNS, *INDICATOR_COLUMNS)),
    ):
        stage(name)
        classifier = xgb.XGBClassifier(
            n_estimators=64, max_depth=3, learning_rate=.05, tree_method="hist", n_jobs=2,
            random_state=SEED, eval_metric="logloss", early_stopping_rounds=8, callbacks=[StopRequested()],
        )
        classifier.fit(features[train], target[train], eval_set=[(features[validation], target[validation])], verbose=False)
        scores = classifier.predict_proba(features[test])[:, 1]
        artifact = {"features": columns, "best_iteration": classifier.best_iteration,
                    "booster": loads(classifier.get_booster().save_raw(raw_format="json"))}
        record(name, scores, artifact, f"XGBoost {xgb.__version__}")

    stage("cnn")
    scores, artifact, version, used_device, note = fit_neural(samples, split, device, check)
    record("cnn", scores, {"features": BASE_COLUMNS, **artifact}, f"PyTorch {version}", used_device)
    return note
