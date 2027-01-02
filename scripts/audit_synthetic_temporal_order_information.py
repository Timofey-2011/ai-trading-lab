"""Controlled educational experiment: can aggregation erase temporal information?

Fixed design: 12 repetitions, 4,000 training and 12,000 test sequences each,
32 positions with exactly 16 events of either type in every sequence. In the
ordered condition class changes the probability of early versus late events,
while totals are identical. In the null control class is independent. A third
test randomly permutes event order after generation. Compare an aggregate-only
classifier with a fixed two-half representation and the entire sequence.
No market data, price labels, trading decisions or portfolio outcomes.
"""

from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

from scripts.evaluate_walk_forward import save_report


REPETITIONS = 12
LENGTH = 32
BIAS = .3


def sample(rng, n, signal, shuffled=False):
    outcome = rng.integers(0, 2, n).astype(bool)
    early_late = np.r_[np.ones(LENGTH//2), -np.ones(LENGTH//2)]
    latent = rng.normal(size=(n,LENGTH)) + signal*(2*outcome[:,None].astype(float)-1)*early_late
    selected = np.argpartition(latent,LENGTH//2,axis=1)[:,LENGTH//2:]
    sequence = np.zeros((n,LENGTH),dtype=np.int8)
    sequence[np.arange(n)[:,None],selected] = 1
    if shuffled:
        order = np.argsort(rng.random((n,LENGTH)),axis=1)
        sequence = np.take_along_axis(sequence,order,axis=1)
    return {"aggregate": sequence.sum(axis=1,keepdims=True),
            "two_halves": sequence.reshape(n,2,LENGTH//2).sum(axis=2),
            "ordered_sequence": sequence}, outcome


def score(y, probability):
    return {"balanced_accuracy": float(balanced_accuracy_score(y,probability>=.5)),
            "brier": float(np.mean((probability-y)**2))}


def main():
    rng=np.random.default_rng(20261230)
    trials=defaultdict(list)
    for _ in range(REPETITIONS):
        training,y=sample(rng,4000,BIAS)
        models={name:LogisticRegression(max_iter=300).fit(x,y) for name,x in training.items()}
        for condition,signal,shuffled in (("ordered",BIAS,False),("null",0.,False),("shuffled",BIAS,True)):
            testing,actual=sample(rng,12000,signal,shuffled)
            trials[condition].append({name:score(actual,models[name].predict_proba(x)[:,1]) for name,x in testing.items()})
    result={condition:{model:{metric:float(np.mean([row[model][metric] for row in rows])) for metric in values}
                       for model,values in rows[0].items()} for condition,rows in trials.items()}
    save_report({"design":__doc__,"results":result,"scope":"Artificial event sequences of identical totals. Demonstration of ordering-dependent information only; no evidence of a comparable market effect."},
                Path(".local/synthetic-temporal-order-information.json"))
    for condition,row in result.items():
        print(condition,row,flush=True)


if __name__=="__main__":
    main()
