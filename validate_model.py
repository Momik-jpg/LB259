from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor


DATA_PATH = Path(__file__).parent / "data" / "co2_clean_1000.csv"
FEATURES = ("population", "gdp", "energy_per_capita", "methane")
TARGET = "co2"
RANDOM_STATE = 42


def load_data(data_path: Path = DATA_PATH) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features: list[list[float]] = []
    targets: list[float] = []
    countries: list[str] = []

    with data_path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = ("country", *FEATURES, TARGET)
        missing = [column for column in required if column not in (reader.fieldnames or ())]
        if missing:
            raise ValueError(f"Missing required CSV columns: {', '.join(missing)}")
        for row in reader:
            country = (row.get("country") or "").strip()
            if not country:
                continue
            try:
                values = [float(row[name]) for name in FEATURES]
                target = float(row[TARGET])
            except (KeyError, TypeError, ValueError):
                continue
            if not np.isfinite(values).all() or not np.isfinite(target):
                continue
            features.append(values)
            targets.append(target)
            countries.append(country)

    if len(set(countries)) < 6:
        raise ValueError("At least six countries are required for grouped validation.")
    return np.asarray(features), np.asarray(targets), np.asarray(countries)


def split_by_country(groups: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    all_indices = np.arange(len(groups))
    outer = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=RANDOM_STATE)
    development, test = next(outer.split(all_indices, groups=groups))

    inner = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=RANDOM_STATE)
    train_local, validation_local = next(inner.split(development, groups=groups[development]))
    return development[train_local], development[validation_local], test


def candidates() -> dict[str, object]:
    return {
        "linear": Pipeline([
            ("scale", StandardScaler()),
            ("model", LinearRegression()),
        ]),
        **{
            f"tree-depth-{depth}": DecisionTreeRegressor(
                max_depth=depth,
                min_samples_leaf=10,
                random_state=RANDOM_STATE,
            )
            for depth in (2, 4, 6)
        },
    }


def metrics(expected: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {
        "MAE": mean_absolute_error(expected, predicted),
        "RMSE": mean_squared_error(expected, predicted) ** 0.5,
        "R2": r2_score(expected, predicted),
    }


def country_mean_absolute_error(
    expected: np.ndarray, predicted: np.ndarray, countries: np.ndarray
) -> float:
    # Weight each held-out country equally, regardless of its number of years.
    return float(np.mean([
        mean_absolute_error(expected[countries == country], predicted[countries == country])
        for country in np.unique(countries)
    ]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate CO2 models on held-out countries.")
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="Input CSV (default: bundled demo sample)")
    args = parser.parse_args()
    try:
        x, y, countries = load_data(args.data)
    except (OSError, ValueError) as error:
        parser.exit(2, f"Input error: {error}\n")
    train, validation, test = split_by_country(countries)
    models = candidates()

    validation_scores: dict[str, float] = {}
    for name, model in models.items():
        model.fit(x[train], y[train])
        score = mean_absolute_error(y[validation], model.predict(x[validation]))
        validation_scores[name] = score
        print(f"validation {name:>12}: MAE={score:.3f}")

    selected_name = min(validation_scores, key=validation_scores.get)
    selected = models[selected_name]
    development = np.concatenate((train, validation))
    selected.fit(x[development], y[development])
    baseline = DummyRegressor(strategy="median").fit(x[development], y[development])

    print(f"\nselected model: {selected_name}")
    for label, indices in (("train", train), ("validation", validation), ("test", test)):
        print(f"{label} split: {len(indices)} rows, {len(set(countries[indices]))} countries")
    print(f"held-out countries: {', '.join(sorted(set(countries[test])))}")
    for label, model in (("selected", selected), ("median baseline", baseline)):
        predicted = model.predict(x[test])
        final_metrics = metrics(y[test], predicted)
        final_metrics["country-average MAE"] = country_mean_absolute_error(y[test], predicted, countries[test])
        for name, value in final_metrics.items():
            print(f"{label} test {name}: {value:.3f}")


if __name__ == "__main__":
    main()
