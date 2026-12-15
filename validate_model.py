from __future__ import annotations

import argparse
import codecs
import csv
from collections import Counter
from contextlib import contextmanager
import hashlib
import io
import json
import math
import platform
import re
import sys
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import sklearn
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
SENSITIVITY_SEEDS = (17, RANDOM_STATE, 84, 124, 201)
CSV_STYLES = {
    "standard": (",", "."),
    "semicolon-dot": (";", "."),
    "semicolon-comma": (";", ","),
}
CSV_NUMBER = {
    mark: re.compile(rf"[+-]?(?:[0-9]+(?:[{mark}][0-9]*)?|[{mark}][0-9]+)(?:[eE][+-]?[0-9]+)?")
    for mark in (".", ",")
}
# The tree implementation uses float32 features. Keep both data and targets in
# this conservative magnitude range so squared errors remain representable too.
MAX_MODEL_MAGNITUDE = float(np.finfo(np.float32).max)
MIN_NORMAL_SQUARE_ROOT = math.sqrt(np.finfo(np.float64).tiny)
RELATIVE_CENTERING_LIMIT = math.sqrt(np.finfo(np.float64).eps)
STRICT_EXCLUSION_EXAMPLES = 5


def parse_csv_number(value: str, decimal_mark: str) -> float:
    value = value.strip()
    if not CSV_NUMBER[decimal_mark].fullmatch(value):
        raise ValueError("Not a number in the selected CSV format")
    number = float(value if decimal_mark == "." else value.replace(",", "."))
    # A nonzero decimal that rounds all the way to zero is not an observed zero.
    mantissa = re.split("[eE]", value, maxsplit=1)[0] if number == 0.0 else ""
    if any(digit in "123456789" for digit in mantissa):
        raise ValueError("Nonzero number is too small to represent")
    return number

def normalize_country_label(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).split())


@dataclass(frozen=True)
class InputQuality:
    records_read: int
    records_used: int
    missing_country: int
    invalid_numeric: int
    invalid_row_shape: int
    source_sha256: str


def load_data(data_path: Path = DATA_PATH) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x, y, countries, _ = load_data_with_quality(data_path)
    return x, y, countries


@contextmanager
def open_csv_source(path: Path):
    # Keep byte order explicit so hashing the unmodified decoded lines gives
    # the exact source bytes, including any BOM and original line endings.
    encoding_error = "Save the CSV as UTF-8 (with or without a BOM), or as UTF-16 with a BOM."
    with path.open("rb") as binary:
        prefix = binary.read(4)
        binary.seek(0)
        if prefix.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
            raise ValueError(encoding_error)
        if prefix.startswith(codecs.BOM_UTF16_LE):
            encoding = "utf-16-le"
        elif prefix.startswith(codecs.BOM_UTF16_BE):
            encoding = "utf-16-be"
        else:
            encoding = "utf-8"
        with io.TextIOWrapper(binary, encoding=encoding, newline="") as source:
            try:
                yield source, encoding
            except UnicodeDecodeError as error:
                raise ValueError(encoding_error) from error


def load_data_with_quality(
    data_path: Path = DATA_PATH,
    *,
    csv_style: str = "standard",
    strict_input: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, InputQuality]:
    delimiter, decimal_mark = CSV_STYLES[csv_style]
    features: list[list[float]] = []
    targets: list[float] = []
    countries: list[str] = []
    country_labels: dict[str, str] = {}
    country_by_iso: dict[str, tuple[str, int, int]] = {}
    iso_by_country: dict[str, tuple[str, int, int]] = {}
    country_year_records: dict[tuple[str, int], tuple[int, int]] = {}
    records_read = missing_country = invalid_numeric = invalid_row_shape = 0

    source_digest = hashlib.sha256()
    physical_line = 0
    excluded_examples: list[str] = []

    def note_excluded(reason: str) -> None:
        if strict_input and len(excluded_examples) < STRICT_EXCLUSION_EXAMPLES:
            excluded_examples.append(f"record {records_read} ends at physical line {physical_line}: {reason}")

    def located_csv_error(error: csv.Error) -> csv.Error:
        # A single CSV record can span several lines. Report where the parser
        # detected the fault, rather than treating the record index as a line.
        return csv.Error(f"near physical line {physical_line}: {error}")

    with open_csv_source(data_path) as (source, encoding):
        def source_lines():
            nonlocal physical_line
            # Retain the exact source bytes (BOM and line endings included) in
            # the digest, but do not pass a leading BOM to the CSV parser.
            for physical_line, line in enumerate(source, start=1):
                source_digest.update(line.encode(encoding))
                yield line.removeprefix("\ufeff") if physical_line == 1 else line

        reader = csv.DictReader(source_lines(), delimiter=delimiter, strict=True)
        required = ("country", *FEATURES, TARGET)
        try:
            columns = reader.fieldnames or []
        except csv.Error as error:
            raise located_csv_error(error) from error
        missing = [column for column in required if column not in columns]
        if missing:
            raise ValueError(f"Missing required CSV columns: {', '.join(missing)}")
        duplicates = [column for column in required if columns.count(column) > 1]
        if duplicates:
            raise ValueError(f"Duplicate required CSV columns: {', '.join(duplicates)}")
        for column in ("iso_code", "year"):
            if columns.count(column) > 1:
                raise ValueError(f"Duplicate CSV column: {column}")
        has_year = "year" in columns

        def rows_with_location():
            try:
                yield from reader
            except csv.Error as error:
                raise located_csv_error(error) from error

        for row in rows_with_location():
            records_read += 1
            # DictReader puts excess fields under None and fills absent
            # fields with None. Neither is the same as an empty CSV cell.
            if None in row or any(value is None for value in row.values()):
                invalid_row_shape += 1
                note_excluded("wrong field count")
                continue
            country = normalize_country_label(row.get("country") or "")
            if not country:
                missing_country += 1
                note_excluded("missing country")
                continue
            try:
                values = [parse_csv_number(row[name], decimal_mark) for name in FEATURES]
                target = parse_csv_number(row[TARGET], decimal_mark)
            except (KeyError, TypeError, ValueError):
                invalid_numeric += 1
                note_excluded("invalid numeric values")
                continue
            if not np.isfinite(values).all() or not np.isfinite(target):
                invalid_numeric += 1
                note_excluded("invalid numeric values")
                continue
            if any(abs(value) > MAX_MODEL_MAGNITUDE for value in (*values, target)):
                raise ValueError(
                    f"CSV record {records_read} exceeds the supported numeric magnitude. "
                    "Rescale the input or check its units before validation."
                )
            key = country.casefold()
            normalized_code = normalize_country_label(row.get("iso_code") or "")
            code = normalized_code.upper()
            # OWID uses its own codes for regional aggregates and historical
            # entities. Mixing these into country holdouts can reintroduce the
            # held-out countries through aggregates. Kosovo is the explicit
            # individual-country exception documented by the provider.
            if code.startswith("OWID_") and code != "OWID_KOS":
                raise ValueError(
                    f"CSV record {records_read} has an unsupported OWID entity code {code!r}. "
                    "Use a country-only CSV without aggregates or historical entities."
                )
            # A code can reveal aliases hidden by label-only splitting. Do not
            # translate labels or change the existing split when mapping is consistent.
            missing_code = code in {"", "NAN", "UNK", "XXX"}
            iso_alpha3 = len(normalized_code) == 3 and normalized_code.isalpha()
            if not normalized_code.isascii() or not (missing_code or iso_alpha3 or code == "OWID_KOS"):
                raise ValueError(
                    f"CSV record {records_read} has an invalid iso_code. "
                    "Use three ASCII letters, OWID_KOS, or a documented missing-value placeholder. "
                    f"The record ends at physical line {physical_line}."
                )
            if not missing_code:
                for mapping, lookup, value, message in (
                    (country_by_iso, code, key, "Same ISO code has multiple country labels."),
                    (iso_by_country, key, code, "Same country label has multiple ISO codes."),
                ):
                    previous, first_record, first_line = mapping.setdefault(
                        lookup, (value, records_read, physical_line)
                    )
                    if previous != value:
                        raise ValueError(
                            f"{message} CSV records {first_record} and {records_read} "
                            f"end at physical lines {first_line} and {physical_line}. "
                            "Resolve the conflict before validation."
                        )
            if has_year:
                year_text = unicodedata.normalize("NFKC", row["year"]).strip()
                is_year_number = 1 <= len(year_text) <= 4 and year_text.isascii() and year_text.isdecimal()
                year = int(year_text) if is_year_number else 0
                if year == 0:
                    raise ValueError(
                        f"CSV record {records_read} has an invalid year; use a whole year from 1 to 9999. "
                        f"The record ends at physical line {physical_line}."
                    )
                previous_record, previous_line = country_year_records.setdefault(
                    (key, year), (records_read, physical_line)
                )
                if previous_record != records_read:
                    raise ValueError(
                        f"CSV records {previous_record} and {records_read} repeat the same country and year ({year}). "
                        "Keep one observation per country and year before validation. "
                        f"The records end at physical lines {previous_line} and {physical_line}."
                    )
            features.append(values)
            targets.append(target)
            countries.append(country_labels.setdefault(key, country))

    excluded = records_read - len(targets)
    if strict_input and excluded:
        locations = "\n".join(f"- {example}" for example in excluded_examples)
        remaining = excluded - len(excluded_examples)
        if remaining:
            noun = "record" if remaining == 1 else "records"
            locations += f"\n- {remaining} more excluded {noun}"
        raise ValueError(
            f"{excluded} of {records_read} CSV records were excluded "
            f"(missing country: {missing_country}, invalid numeric values: {invalid_numeric}, "
            f"wrong field count: {invalid_row_shape}). Fix the input before strict validation.\n"
            f"{locations}"
        )
    if len(set(countries)) < 6:
        raise ValueError("At least six countries are required for grouped validation.")
    quality = InputQuality(
        records_read, len(targets), missing_country, invalid_numeric, invalid_row_shape, source_digest.hexdigest()
    )
    return np.asarray(features), np.asarray(targets), np.asarray(countries), quality


def split_by_country(groups: np.ndarray, seed: int = RANDOM_STATE) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # GroupShuffleSplit orders unique group labels before applying the seed.
    # Keep the report's readable spelling out of that ordering.
    keys = np.array([normalize_country_label(group).casefold() for group in groups])
    all_indices = np.arange(len(keys))
    outer = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    development, test = next(outer.split(all_indices, groups=keys))

    inner = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    train_local, validation_local = next(inner.split(development, groups=keys[development]))
    return development[train_local], development[validation_local], test


def candidates(seed: int = RANDOM_STATE) -> dict[str, object]:
    return {
        "linear": Pipeline([
            ("scale", StandardScaler()),
            ("model", LinearRegression()),
        ]),
        **{
            f"tree-depth-{depth}": DecisionTreeRegressor(
                max_depth=depth,
                min_samples_leaf=10,
                random_state=seed,
            )
            for depth in (2, 4, 6)
        },
    }


def scaled_r2(offsets: np.ndarray, errors: np.ndarray, spread: float, error_scale: float) -> float | None:
    if error_scale == 0:
        return 1.0

    targets = offsets / spread
    unit_error = float(np.mean(np.square(errors / error_scale)))
    unit_variance = float(np.var(targets))
    # The scale ratio itself may overflow even though the normalized arrays
    # are well-conditioned. Keep that intermediate in log space.
    log_ratio = 2 * (math.log(error_scale) - math.log(spread)) + math.log(unit_error) - math.log(unit_variance)
    try:
        return 1.0 - math.exp(log_ratio)
    except OverflowError:
        return None


def metrics(expected: np.ndarray, predicted: np.ndarray) -> dict[str, float | None]:
    errors = expected.astype(np.float64, copy=False) - predicted
    error_scale = float(np.max(np.abs(errors)))
    if 0 < error_scale <= MIN_NORMAL_SQUARE_ROOT:
        rmse = error_scale * math.sqrt(float(np.mean(np.square(errors / error_scale))))
    else:
        rmse = mean_squared_error(expected, predicted) ** 0.5

    # A constant or single-row holdout has no meaningful R². Normalize tiny
    # spreads before squaring. Also center nearly equal large targets before
    # taking their mean: rounding the raw mean can distort their variance.
    r2 = None
    if expected.size >= 2:
        offsets = expected.astype(np.float64, copy=False) - expected[0]
        spread = float(np.max(np.abs(offsets)))
        stable_limit = max(MIN_NORMAL_SQUARE_ROOT, abs(float(expected[0])) * RELATIVE_CENTERING_LIMIT)
        if 0 < spread <= stable_limit:
            r2 = scaled_r2(offsets, errors, spread, error_scale)
        elif spread > 0:
            with np.errstate(over="ignore"):
                candidate = r2_score(expected, predicted)
            if math.isfinite(candidate):
                r2 = candidate

    return {
        "MAE": mean_absolute_error(expected, predicted),
        "RMSE": rmse,
        "R2": r2,
    }


def country_mean_absolute_error(
    expected: np.ndarray, predicted: np.ndarray, countries: np.ndarray
) -> float:
    # Weight each held-out country equally, regardless of its number of years.
    return float(np.mean([
        mean_absolute_error(expected[countries == country], predicted[countries == country])
        for country in np.unique(countries)
    ]))


def split_fingerprint(train: np.ndarray, validation: np.ndarray, test: np.ndarray) -> str:
    # The positions refer to valid rows after input cleaning. Membership, not
    # the order within each set, defines the partition.
    role_indices = {
        "train": sorted(train.tolist()),
        "validation": sorted(validation.tolist()),
        "test": sorted(test.tolist())
    }
    encoded = json.dumps(role_indices, separators=(",", ":"), sort_keys=True).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class CountryError:
    country: str
    rows: int
    selected_mae: float
    baseline_mae: float


def country_errors(
    expected: np.ndarray, selected: np.ndarray, baseline: np.ndarray, countries: np.ndarray
) -> tuple[CountryError, ...]:
    result = []
    for country in np.unique(countries):
        rows = countries == country
        result.append(CountryError(
            country=str(country),
            rows=int(np.count_nonzero(rows)),
            selected_mae=float(mean_absolute_error(expected[rows], selected[rows])),
            baseline_mae=float(mean_absolute_error(expected[rows], baseline[rows])),
        ))
    return tuple(result)


@dataclass(frozen=True)
class HoldoutResult:
    selected_model: str
    validation_scores: dict[str, float]
    splits: tuple[tuple[int, int], ...]
    test_countries: tuple[str, ...]
    countries_by_split: dict[str, dict[str, int]]
    split_sha256: str
    country_errors: tuple[CountryError, ...]
    selected_metrics: dict[str, float | None]
    baseline_metrics: dict[str, float | None]


def evaluate_holdout(
    x: np.ndarray,
    y: np.ndarray,
    countries: np.ndarray,
    seed: int = RANDOM_STATE,
    *,
    selection_metric: str = "row-mae",
) -> HoldoutResult:
    if selection_metric not in ("row-mae", "country-mae"):
        raise ValueError("Unknown model selection metric")
    train, validation, test = split_by_country(countries, seed)
    models = candidates(seed)
    validation_scores: dict[str, float] = {}

    for name, model in models.items():
        model.fit(x[train], y[train])
        predicted = model.predict(x[validation])
        if selection_metric == "country-mae":
            validation_scores[name] = country_mean_absolute_error(y[validation], predicted, countries[validation])
        else:
            validation_scores[name] = mean_absolute_error(y[validation], predicted)

    selected_name = min(validation_scores, key=validation_scores.get)
    development = np.concatenate((train, validation))
    selected = models[selected_name].fit(x[development], y[development])
    baseline = DummyRegressor(strategy="median").fit(x[development], y[development])

    def test_metrics(predictions: np.ndarray) -> dict[str, float | None]:
        result = metrics(y[test], predictions)
        result["country-average MAE"] = country_mean_absolute_error(y[test], predictions, countries[test])
        return result

    selected_predictions = selected.predict(x[test])
    baseline_predictions = baseline.predict(x[test])
    return HoldoutResult(
        selected_model=selected_name,
        validation_scores=validation_scores,
        splits=tuple((len(indices), len(set(countries[indices]))) for indices in (train, validation, test)),
        test_countries=tuple(sorted(set(countries[test]))),
        countries_by_split={
            role: dict(sorted(Counter(str(country) for country in countries[indices]).items()))
            for role, indices in (("train", train), ("validation", validation), ("test", test))
        },
        split_sha256=split_fingerprint(train, validation, test),
        country_errors=country_errors(y[test], selected_predictions, baseline_predictions, countries[test]),
        selected_metrics=test_metrics(selected_predictions),
        baseline_metrics=test_metrics(baseline_predictions),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate CO2 models on held-out countries.")
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="Input CSV (default: bundled demo sample)")
    parser.add_argument("--sensitivity", action="store_true", help="Compare five fixed country splits")
    parser.add_argument("--by-country", action="store_true", help="Show the default split’s test errors by country")
    parser.add_argument(
        "--selection-metric", choices=("row-mae", "country-mae"), default="row-mae",
        help="Weight each validation row (default) or each validation country equally for model selection",
    )
    parser.add_argument("--json", action="store_true", help="Write a machine-readable report to stdout")
    parser.add_argument("--strict-input", action="store_true", help="Fail before training if any CSV data record was excluded")
    parser.add_argument(
        "--csv-style", choices=CSV_STYLES, default="standard",
        help="Select separators explicitly for spreadsheet exports (default: comma-delimited, decimal dot)"
    )
    args = parser.parse_args()
    try:
        x, y, countries, quality = load_data_with_quality(
            args.data, csv_style=args.csv_style, strict_input=args.strict_input
        )
    except csv.Error as error:
        parser.exit(2, f"CSV structure error: {error}\n")
    except (OSError, ValueError) as error:
        parser.exit(2, f"Input error: {error}\n")

    def evaluate(seed: int) -> HoldoutResult:
        return evaluate_holdout(x, y, countries, seed, selection_metric=args.selection_metric)

    report = evaluate(RANDOM_STATE)
    sensitivity = [
        (seed, report if seed == RANDOM_STATE else evaluate(seed))
        for seed in SENSITIVITY_SEEDS
    ] if args.sensitivity else []
    if args.json:
        payload = {
            "schema_version": 1,
            "runtime_versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scikit-learn": sklearn.__version__,
            },
            "features": FEATURES,
            "target": TARGET,
            "input_quality": asdict(quality),
            "default_holdout": {"seed": RANDOM_STATE, **asdict(report)},
            "sensitivity": [{"seed": seed, **asdict(result)} for seed, result in sensitivity],
        }
        if args.selection_metric != "row-mae":
            payload["selection_metric"] = args.selection_metric
        print(json.dumps(payload, indent=2, allow_nan=False))
        return

    # Keep the caller's text encoding and escape only characters it cannot represent.
    if isinstance(sys.stdout, io.TextIOWrapper) and sys.stdout.errors == "strict":
        sys.stdout.reconfigure(errors="backslashreplace")

    print(f"CSV source SHA-256: {quality.source_sha256}")
    print(f"CSV records used: {quality.records_used}/{quality.records_read}"
          f" (missing country: {quality.missing_country}, invalid numeric values: {quality.invalid_numeric},"
          f" wrong field count: {quality.invalid_row_shape})")
    score_label = "MAE"
    if args.selection_metric == "country-mae":
        score_label = "country-average MAE"
        print("Model selection weights each validation country equally.")
    for name, score in report.validation_scores.items():
        print(f"validation {name:>12}: {score_label}={score:.3f}")

    print(f"\nselected model: {report.selected_model}")
    for label, (rows, country_count) in zip(("train", "validation", "test"), report.splits):
        print(f"{label} split: {rows} rows, {country_count} countries")
    print(f"held-out countries: {', '.join(report.test_countries)}")
    for label, final_metrics in (("selected", report.selected_metrics), ("median baseline", report.baseline_metrics)):
        for name, value in final_metrics.items():
            display = "n/a (undefined)" if value is None else f"{value:.3f}"
            print(f"{label} test {name}: {display}")

    if args.by_country:
        print("\nDefault holdout by country:")
        print("country | test rows | selected MAE | baseline MAE")
        for country in report.country_errors:
            print(f"{country.country} | {country.rows} | {country.selected_mae:.3f} | {country.baseline_mae:.3f}")

    if args.sensitivity:
        print("\nSensitivity to the split (overlapping holdouts; not confidence intervals):")
        print("seed | selected model | test MAE | baseline MAE | test countries")
        for seed, result in sensitivity:
            print(
                f"{seed:>4} | {result.selected_model:>14} | {result.selected_metrics['MAE']:>8.3f}"
                f" | {result.baseline_metrics['MAE']:>12.3f} | {len(result.test_countries)}"
            )


if __name__ == "__main__":
    main()
