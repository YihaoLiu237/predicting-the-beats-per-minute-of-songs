import csv
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" if (ROOT / "data").is_dir() else ROOT
SEED = 42


def header(path):
    with path.open() as f:
        return next(csv.reader(f))


def read(path):
    return np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)


def main():
    train, test, sample = [DATA / name for name in
                           ("train.csv", "test.csv", "sample_submission.csv")]
    missing = [str(p) for p in (train, test, sample) if not p.is_file()]
    if missing:
        raise FileNotFoundError(", ".join(missing))
    columns = header(sample)
    if (columns != ["id", "BeatsPerMinute"] or header(test)[0] != "id"
            or header(train) != header(test) + columns[1:]):
        raise ValueError("CSV headers differ from expected schema")

    data, unseen, template = map(read, (train, test, sample))
    ids = template[:, 0]
    if (not np.array_equal(ids, unseen[:, 0]) or len(np.unique(ids)) != len(ids)
            or not np.isfinite(ids).all() or not np.equal(ids, np.floor(ids)).all()):
        raise ValueError("Invalid IDs or test/template order mismatch")

    X, y = data[:, 1:-1], data[:, -1]
    xt, xv, yt, yv = train_test_split(X, y, test_size=0.2, random_state=SEED)
    print("Train / validation", len(yt), len(yv))
    print("Mean RMSE", root_mean_squared_error(yv, np.full_like(yv, yt.mean())))
    model = HistGradientBoostingRegressor(
        max_iter=80, max_leaf_nodes=15, learning_rate=0.08,
        early_stopping=False, random_state=SEED)
    model.fit(xt, yt)
    print("Model RMSE", root_mean_squared_error(yv, model.predict(xv)))

    predictions = model.fit(X, y).predict(unseen[:, 1:])
    if not np.isfinite(predictions).all():
        raise ValueError("Non-finite prediction")
    output = ROOT / "submission.csv"
    temp = output.with_suffix(".csv.tmp")
    np.savetxt(temp, np.column_stack((ids, predictions)), fmt=["%d", "%.17g"],
               delimiter=",", header=",".join(columns), comments="")
    saved = read(temp)
    if (header(temp) != columns or saved.shape != template.shape
            or not np.array_equal(saved[:, 0], ids)
            or not np.array_equal(saved[:, 1], predictions)):
        raise ValueError("Submission verification failed")
    temp.replace(output)
    print("Verified", len(saved), "rows", output)


if __name__ == "__main__":
    main()
