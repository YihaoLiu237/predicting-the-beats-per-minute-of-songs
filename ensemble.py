"""Fixed blends compared on the same five folds as model_cv.py."""
import csv
from itertools import combinations

from model_cv import models
from feature_cv import groups
from train import DATA, ROOT, SEED, header, read
import numpy as np
from sklearn.model_selection import KFold


def main():
    train, test, sample = [DATA / f"{s}.csv" for s in ("train", "test", "sample_submission")]
    columns = header(sample)
    if (columns != ["id", "BeatsPerMinute"] or header(test)[0] != "id"
            or header(train) != header(test) + columns[1:]):
        raise ValueError("Unexpected columns")
    data, unseen, template = map(read, (train, test, sample))
    ids = template[:, 0]
    if (not np.array_equal(ids, unseen[:, 0]) or len(np.unique(ids)) != len(ids)
            or not np.isfinite(ids).all() or not np.equal(ids, np.floor(ids)).all()):
        raise ValueError("Invalid IDs or template order")
    X, y = data[:, 1:-1], data[:, -1]
    names = list(dict(models()))
    oof = np.full((len(y), len(names)), np.nan)
    fold = np.zeros(len(y), dtype=int)
    for k, (tr, val) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(X), 1):
        fold[val] = k
        features = np.column_stack([X, *groups(X, tr)["frequency"]])
        xt, xv = features[tr], features[val]
        for i, (_, model) in enumerate(models()):
            oof[val, i] = model.fit(xt, y[tr]).predict(xv)
        print("Fold", k, flush=True)
    if not np.isfinite(oof).all() or not fold.all():
        raise ValueError("Incomplete OOF predictions")
    np.savez(ROOT / "oof.npz", id=data[:, 0], fold=fold, target=y, names=names, predictions=oof)
    correlation = np.corrcoef(oof.T)
    print(names, correlation)
    with (ROOT / "prediction_correlations.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", *names])
        for name, row in zip(names, correlation):
            writer.writerow([name, *row])

    weights = dict(zip(names, np.eye(len(names))))
    for a, b in combinations(names, 2):
        weights[a + "+" + b] = (weights[a] + weights[b]) / 2
    weights["equal"] = np.full(4, 0.25)
    weights["weighted"] = np.array([0.35 if n in ("LightGBM", "HistGradientBoosting")
                                    else 0.15 for n in names])
    scores = {}
    for label, w in weights.items():
        errors = (oof @ w - y) ** 2
        scores[label] = np.array([np.sqrt(errors[fold == k].mean()) for k in range(1, 6)])
    ranking = sorted(scores, key=lambda label: scores[label].mean())
    with (ROOT / "ensemble_results.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scheme", *names, *[f"fold{k}" for k in range(1, 6)],
                         "mean_rmse", "gain_vs_lightgbm", "wins_vs_lightgbm"])
        for label in ranking:
            gain = scores["LightGBM"] - scores[label]
            writer.writerow([label, *weights[label], *scores[label], scores[label].mean(),
                             gain.mean(), sum(gain > 0)])
            print(label, scores[label].mean(), sum(gain > 0), flush=True)

    combined = np.vstack([X, unseen[:, 1:]])
    features = np.column_stack([combined, *groups(combined, np.arange(len(y)))["frequency"]])
    predictions = np.zeros(len(ids))
    for weight, (_, model) in zip(weights[ranking[0]], models()):
        if weight:
            model.fit(features[:len(y)], y)
            predictions += weight * model.predict(features[len(y):]).astype(float)
    output = ROOT / "submission_v2.csv"
    temp = output.with_suffix(".csv.tmp")
    np.savetxt(temp, np.column_stack([ids, predictions]), delimiter=",", fmt=["%d", "%.17g"],
               header=",".join(columns), comments="")
    saved = read(temp)
    if (saved.shape != template.shape or header(temp) != columns or not np.isfinite(saved).all()
            or not np.array_equal(saved[:, 0], ids) or not np.array_equal(saved[:, 1], predictions)):
        raise ValueError("Invalid submission")
    temp.replace(output)
    print("Verified", output, len(saved))


if __name__ == "__main__":
    main()
