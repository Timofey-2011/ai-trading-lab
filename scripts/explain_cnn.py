"""Reproduce a saved CNN and explain held-out logits with Gradient SHAP."""

import argparse
import json
from pathlib import Path

import numpy as np

from lab.market import INTERVALS
from lab.model_data import FEATURE_VERSION, build_samples, split_samples
from lab.neural_model import SEED, network
from lab.store import Store
from scripts.evaluate_walk_forward import save_report


def explain(store, run, limit):
    import shap
    import torch

    with store.connect() as db:
        row = db.execute("SELECT config, dataset, artifacts, result FROM model_runs WHERE id = ? AND status = 'completed'",
                         (run,)).fetchone()
    if row is None:
        raise ValueError("Нужен завершённый прогон CNN.")
    config, dataset, artifacts, result = (json.loads(value) for value in row)
    if result["versions"]["features"] != FEATURE_VERSION:
        raise ValueError("Версия признаков сохранённого прогона отличается от установленной.")
    cnn = artifacts["cnn"]["model"]
    samples = build_samples(dataset["candles"], INTERVALS[config["interval"]], config["horizon"])
    split = split_samples(samples)
    rng = np.random.default_rng(SEED)
    train, test = split["train"], split["test"][:limit]
    background = rng.choice(train, min(len(train), 32), replace=False)
    if samples.decision_at[test].tolist() != artifacts["test_decisions"][:limit]:
        raise ValueError("Границы сохранённого теста не совпали с пересчитанными.")
    torch.set_num_threads(1)

    def tensor(indices):
        normalized = (samples.sequences[indices] - cnn["mean"]) / cnn["scale"]
        return torch.tensor(normalized.transpose(0, 2, 1).copy(), dtype=torch.float32)

    model = network(len(cnn["features"]))
    model.load_state_dict({key: torch.tensor(value, dtype=torch.float32) for key, value in cnn["weights"].items()})
    model.eval()
    inputs = tensor(test)
    with torch.inference_mode():
        scores = torch.sigmoid(model(inputs)[:, 0]).numpy()
    if not np.allclose(scores, artifacts["cnn"]["scores"][:limit], atol=1e-5):
        raise ValueError("Сохранённые прогнозы CNN не совпали с пересчитанными.")
    explainer = shap.GradientExplainer(model, tensor(background), batch_size=32)
    values = np.asarray(explainer.shap_values(inputs, nsamples=128, rseed=SEED)).reshape(inputs.shape)
    contributions = values.sum(axis=2)
    return {
        "run_id": run, "method": "gradient_shap_logit", "shap_version": shap.__version__,
        "background_train_size": len(background), "samples": [
            {"decision_at": int(at), "score": float(score),
             "feature_logit_contributions": dict(zip(cnn["features"], vector.tolist(), strict=True))}
            for at, score, vector in zip(samples.decision_at[test], scores, contributions, strict=True)
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=int)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--database", type=Path, default=Path(".local/lab.sqlite3"))
    parser.add_argument("--output", type=Path, default=Path(".local/cnn-shap.json"))
    args = parser.parse_args()
    if not 1 <= args.limit <= 40 or not args.database.is_file():
        parser.error("Choose 1–40 predictions and an existing database.")
    save_report(explain(Store(args.database), args.run, args.limit), args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
