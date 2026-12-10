import codecs
import csv
from collections import Counter
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import sklearn

from validate_model import FEATURES, TARGET, country_mean_absolute_error, evaluate_holdout, load_data, load_data_with_quality, metrics, split_by_country, split_fingerprint


class DataLoadingTests(unittest.TestCase):
    def load_rows(self, rows, include_country=True, encoding="utf-8", include_iso=False, include_year=False):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.csv"
            fields = [*FEATURES, TARGET]
            if include_country:
                fields.insert(0, "country")
            if include_iso:
                fields.insert(1, "iso_code")
            if include_year:
                fields.append("year")
            with path.open("w", encoding=encoding, newline="") as output:
                writer = csv.DictWriter(output, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            return load_data(path)

    @staticmethod
    def valid_rows():
        return [
            {"country": f"Country {index}", **{name: index + 1 for name in FEATURES}, TARGET: index + 2}
            for index in range(6)
        ]

    def test_utf16_exports_preserve_data_and_exact_byte_fingerprint(self):
        content = (
            "country;population;gdp;energy_per_capita;methane;co2\r\n"
            '"Land Ä\nNord";1,5;2;3;4;5\r'
            + "".join(f"Land {index};{index + 1};2;3;4;5\r\n" for index in range(5))
        )
        exports = {
            "UTF-8": content.encode("utf-8"),
            "UTF-8 BOM": codecs.BOM_UTF8 + content.encode("utf-8"),
            "UTF-16 LE": codecs.BOM_UTF16_LE + content.encode("utf-16-le"),
            "UTF-16 BE": codecs.BOM_UTF16_BE + content.encode("utf-16-be"),
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.csv"
            reference = None
            for style, original in exports.items():
                with self.subTest(style=style):
                    path.write_bytes(original)
                    x, y, groups, quality = load_data_with_quality(path, csv_style="semicolon-comma", strict_input=True)
                    self.assertEqual(groups[0], "Land Ä Nord")
                    self.assertEqual(x[0, 0], 1.5)
                    self.assertEqual((quality.records_read, quality.records_used), (6, 6))
                    self.assertEqual(quality.source_sha256, hashlib.sha256(original).hexdigest())
                    self.assertEqual(path.read_bytes(), original)
                    result = (x.tolist(), y.tolist(), groups.tolist())
                    if reference is None:
                        reference = result
                    self.assertEqual(result, reference)

    def test_cli_unsupported_encoding_has_an_actionable_error_without_a_report(self):
        content = "country,population,gdp,energy_per_capita,methane,co2\nÄ,1,2,3,4,5\n"
        for original in (
            codecs.BOM_UTF32_LE + content.encode("utf-32-le"),
            codecs.BOM_UTF32_BE + content.encode("utf-32-be"),
            content.encode("cp1252"),
            codecs.BOM_UTF16_LE + content.encode("utf-16-le") + b"\x01",
        ):
            with self.subTest(prefix=original[:4]), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "sample.csv"
                path.write_bytes(original)
                result = subprocess.run(
                    [sys.executable, "validate_model.py", "--data", str(path), "--json"],
                    cwd=Path(__file__).parent, text=True, encoding="utf-8", capture_output=True, timeout=25,
                )
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")
                self.assertIn("Save the CSV as UTF-8", result.stderr)
                self.assertNotIn("Traceback", result.stderr)

    def test_text_report_survives_country_names_outside_the_output_encoding(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "countries.csv"
            rows = [
                {"country": f"日本 {index}", **{name: index + 1 for name in FEATURES}, TARGET: index + 2}
                for index in range(12)
            ]
            with path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=["country", *FEATURES, TARGET])
                writer.writeheader()
                writer.writerows(rows)

            command = [
                sys.executable, str(Path(__file__).with_name("validate_model.py")),
                "--data", str(path), "--by-country",
            ]
            for encoding, label in (("cp1252", r"\u65e5\u672c"), ("utf-8", "日本")):
                with self.subTest(encoding=encoding):
                    result = subprocess.run(
                        command, env={**os.environ, "PYTHONIOENCODING": f"{encoding}:strict"},
                        capture_output=True, encoding=encoding, timeout=25,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stderr, "")
                    self.assertIn(f"held-out countries: {label}", result.stdout)
                    self.assertIn("Default holdout by country:", result.stdout)
                    self.assertIn(f"\n{label}", result.stdout)

    def test_unrepresentable_nonzero_numbers_are_not_silently_kept_as_zero(self):
        for style, delimiter, bad_number, zero in (
            ("standard", ",", "1.5e-600", "-0.0E-600"),
            ("semicolon-comma", ";", "-1,5E-600", "-0,0e-600"),
        ):
            with self.subTest(style=style), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "sample.csv"
                rows = self.valid_rows()
                rows[0][FEATURES[0]] = zero
                rows.extend((
                    {**rows[0], "country": "Bad feature", FEATURES[0]: bad_number},
                    {**rows[0], "country": "Bad target", TARGET: bad_number},
                ))
                with path.open("w", encoding="utf-8", newline="") as output:
                    writer = csv.DictWriter(output, fieldnames=("country", *FEATURES, TARGET), delimiter=delimiter)
                    writer.writeheader()
                    writer.writerows(rows)
                x, _, countries, quality = load_data_with_quality(path, csv_style=style)
                self.assertEqual(len(countries), 6)
                self.assertEqual(x[0, 0], 0.0)
                self.assertEqual((quality.records_read, quality.records_used, quality.invalid_numeric), (8, 6, 2))

    def test_same_iso_cannot_form_two_heldout_groups(self):
        rows = self.valid_rows()
        rows[0].update(country="Demo\nCountry", iso_code="DEU")
        rows.append({**rows[0], "country": "Deutschland", "iso_code": " deu "})
        with self.assertRaisesRegex(
            ValueError,
            "Same ISO code has multiple country labels.*CSV records 1 and 7 end at physical lines 3 and 9",
        ):
            self.load_rows(rows, include_iso=True)

    def test_single_country_label_cannot_merge_multiple_iso_codes(self):
        rows = self.valid_rows()
        rows[0].update(country="Sample\nRepublic", iso_code="DEU")
        rows.append({**rows[0], "country": " sample republic ", "iso_code": "bel"})
        with self.assertRaisesRegex(
            ValueError,
            "Same country label has multiple ISO codes.*CSV records 1 and 7 end at physical lines 3 and 9",
        ):
            self.load_rows(rows, include_iso=True)

    def test_compatible_iso_spelling_and_missing_codes_remain_in_input(self):
        rows = self.valid_rows()
        rows[0].update(country="Belgium", iso_code="BEL")
        rows.append({**rows[0], "country": " BELGIUM ", "iso_code": " ｂｅｌ "})
        for code in ("", " NAN ", "unk", "XXX"):
            rows.append({**rows[0], "country": "Belgium", "iso_code": code})
        x, _, countries = self.load_rows(rows, include_iso=True)
        self.assertEqual(len(x), 11)
        self.assertEqual(6, list(countries).count("Belgium"))

    def test_malformed_country_codes_are_reported_before_model_validation(self):
        for code in ("CH-1", "D E U", "aß"):
            with self.subTest(code=code):
                rows = self.valid_rows()
                rows[0].update(country="Germany", iso_code="DEU")
                rows.append({**rows[0], "country": "Synthetic second label", "iso_code": code})
                with self.assertRaisesRegex(
                    ValueError, r"CSV record 7 has an invalid iso_code.*physical line 8"
                ):
                    self.load_rows(rows, include_iso=True)

    def test_provider_aggregate_or_historical_code_cannot_be_a_country_group(self):
        for country, code in (("World", " owid_wrl "), ("High income", "OWID_HIC"),
                              ("Soviet Union", "OWID_USS")):
            with self.subTest(code=code):
                rows = self.valid_rows()
                rows.append({**rows[0], "country": country, "iso_code": code})
                with self.assertRaisesRegex(ValueError, f"CSV record 7.*{code.strip().upper()}"):
                    self.load_rows(rows, include_iso=True)

    def test_owid_kosovo_keeps_its_country_group_and_checks_aliases(self):
        rows = self.valid_rows()
        rows[0].update(country="Kosovo", iso_code="owid_kos")
        rows.append({**rows[0], "country": " KOSOVO ", "iso_code": "OWID_KOS"})
        _, _, groups = self.load_rows(rows, include_iso=True)
        self.assertEqual(list(groups).count("Kosovo"), 2)

        rows[-1]["country"] = "Fictional alternate label"
        with self.assertRaisesRegex(ValueError, "Same ISO code has multiple country labels"):
            self.load_rows(rows, include_iso=True)

    def test_duplicate_optional_iso_header_is_not_ambiguous(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ambiguous.csv"
            path.write_text("country,iso_code,iso_code,population,gdp,energy_per_capita,methane,co2\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate CSV column: iso_code"):
                load_data(path)

    def test_duplicate_country_years_are_not_counted_as_separate_observations(self):
        rows = [{**row, "year": 2020} for row in self.valid_rows()]
        rows.append({**rows[0], "country": " ＣＯＵＮＴＲＹ  0 ", "year": " ２０２０ ", TARGET: 999})
        with self.assertRaisesRegex(ValueError, r"CSV records 1 and 7 repeat the same country and year \(2020\)"):
            self.load_rows(rows, include_year=True)

    def test_csv_year_fixes_point_to_physical_lines_after_multiline_cells(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "multiline.csv"
            for second_year, diagnostic in (
                ("2020", "The records end at physical lines 3 and 6"),
                ("2020.5", "The record ends at physical line 6"),
            ):
                with self.subTest(second_year=second_year):
                    with path.open("w", encoding="utf-8", newline="") as out:
                        writer = csv.writer(out)
                        writer.writerow(("country", "year", *FEATURES, TARGET, "note"))
                        writer.writerow(("Fixture Land", "2020", *([1] * len(FEATURES)), 2,
                                         "first line\nfirst continuation"))
                        out.write("\r\n")
                        writer.writerow(("Fixture Land", second_year, *([1] * len(FEATURES)), 2,
                                         "second line\nsecond continuation"))
                    original = path.read_bytes()
                    with self.assertRaisesRegex(ValueError, diagnostic):
                        load_data(path)
                    self.assertEqual(path.read_bytes(), original)

    def test_other_years_and_countries_remain_separate_observations(self):
        rows = [{**row, "year": 2020} for row in self.valid_rows()]
        rows.append({**rows[0], "year": 2021})
        x, _, countries = self.load_rows(rows, include_year=True)
        self.assertEqual(len(x), 7)
        self.assertEqual(len(set(countries)), 6)

    def test_duplicate_year_column_is_not_ambiguous(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ambiguous.csv"
            with path.open("w", encoding="utf-8", newline="") as output:
                csv.writer(output).writerow(("country", "year", "year", *FEATURES, TARGET))
            with self.assertRaisesRegex(ValueError, "Duplicate CSV column: year"):
                load_data(path)

    def test_provided_year_column_requires_a_real_year(self):
        for bad_year in ("", "nan", "20.5", "2e3", "0"):
            with self.subTest(bad_year=bad_year):
                rows = [{**row, "year": 2020} for row in self.valid_rows()]
                rows[0]["year"] = bad_year
                with self.assertRaisesRegex(ValueError, "CSV record 1 has an invalid year"):
                    self.load_rows(rows, include_year=True)

    def test_semicolon_delimited_spreadsheet_exports_use_the_explicit_decimal_mark(self):
        fields = ["country", *FEATURES, TARGET]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "export.csv"
            for selected, value in (("semicolon-comma", "1,25E+1"), ("semicolon-dot", "1.25E+1")):
                with self.subTest(selected=selected):
                    with path.open("w", encoding="utf-8-sig", newline="") as output:
                        writer = csv.writer(output, delimiter=";")
                        writer.writerow(fields)
                        for index in range(6):
                            writer.writerow([f"Country; {index}", *([value] * (len(FEATURES) + 1))])
                        if selected == "semicolon-comma":
                            writer.writerow(["Ambiguous number", "1.234,50", value, value, value, value])
                    before = path.read_bytes()
                    x, y, countries, quality = load_data_with_quality(path, csv_style=selected)
                    np.testing.assert_array_equal(x, np.full((6, len(FEATURES)), 12.5))
                    np.testing.assert_array_equal(y, np.full(6, 12.5))
                    self.assertEqual(countries[0], "Country; 0")
                    self.assertEqual(quality.invalid_numeric, int(selected == "semicolon-comma"))
                    self.assertEqual(quality.source_sha256, hashlib.sha256(before).hexdigest())
                    self.assertEqual(path.read_bytes(), before)
            with self.assertRaisesRegex(ValueError, "Missing required CSV columns"):
                load_data(path)

    def test_numeric_csv_fields_reject_code_literals_and_non_ascii_digits_in_each_style(self):
        fields = ["country", *FEATURES, TARGET]
        formats = (
            ("standard", ",", " +.5e1 ", "2."),
            ("semicolon-dot", ";", " +.5e1 ", "2."),
            ("semicolon-comma", ";", " +,5e1 ", "2,"),
        )
        malformed = ("1_000", "１２", "١٢")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "numbers.csv"
            for style, delimiter, population, target in formats:
                with self.subTest(style=style):
                    with path.open("w", encoding="utf-8", newline="") as output:
                        writer = csv.writer(output, delimiter=delimiter)
                        writer.writerow(fields)
                        for index in range(6):
                            writer.writerow([f"Country {index}", population, 1, 2, 3, target])
                        for index, value in enumerate(malformed):
                            writer.writerow([f"Invalid {index}", value, 1, 2, 3, target])

                    x, y, countries, quality = load_data_with_quality(path, csv_style=style)
                    self.assertEqual(quality.records_read, 9)
                    self.assertEqual(quality.records_used, 6)
                    self.assertEqual(quality.invalid_numeric, 3)
                    np.testing.assert_array_equal(x[:, 0], np.full(6, 5.0))
                    np.testing.assert_array_equal(y, np.full(6, 2.0))
                    self.assertEqual(list(countries), [f"Country {index}" for index in range(6)])

    def test_missing_country_rows_do_not_form_a_validation_group(self):
        rows = self.valid_rows()
        for country in ("", "   ", None):
            rows.append({**rows[0], "country": country, TARGET: 999})
        x, y, countries = self.load_rows(rows)
        self.assertEqual(x.shape, (6, len(FEATURES)))
        self.assertEqual(len(y), 6)
        self.assertNotIn(999, y)
        self.assertEqual(len(set(countries)), 6)

    def test_utf8_bom_export_matches_plain_utf8(self):
        rows = self.valid_rows()
        plain = self.load_rows(rows)
        exported = self.load_rows(rows, encoding="utf-8-sig")
        for expected, actual in zip(plain, exported):
            np.testing.assert_array_equal(actual, expected)

    def test_country_whitespace_does_not_create_extra_groups(self):
        rows = self.valid_rows()[:5]
        rows.append({**rows[0], "country": " Country 0 "})
        with self.assertRaisesRegex(ValueError, "At least six countries"):
            self.load_rows(rows)

    def test_country_spelling_variants_do_not_create_extra_groups(self):
        rows = self.valid_rows()[:5]
        rows.append({**rows[0], "country": "ＣＯＵＮＴＲＹ\u00a0  0"})
        with self.assertRaisesRegex(ValueError, "At least six countries"):
            self.load_rows(rows)

    def test_variants_keep_one_group_and_a_readable_country_label(self):
        rows = self.valid_rows()
        rows[0]["country"] = "Côte d’Ivoire"
        rows.append({**rows[0], "country": "co\u0302te  d’ivoire"})
        _, _, countries = self.load_rows(rows)
        self.assertEqual(countries[0], "Côte d’Ivoire")
        self.assertEqual(countries[0], countries[-1])

    def test_duplicate_required_header_is_not_silently_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ambiguous.csv"
            path.write_text("country,population,gdp,energy_per_capita,methane,co2,co2\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate required CSV columns: co2"):
                load_data(path)

    def test_missing_country_column_has_a_clear_validation_error(self):
        rows = [{key: value for key, value in row.items() if key != "country"} for row in self.valid_rows()]
        with self.assertRaisesRegex(ValueError, "Missing required CSV columns: country"):
            self.load_rows(rows, include_country=False)

    def test_reports_all_missing_headers_before_reading_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.csv"
            path.write_text("country,co2\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Missing required CSV columns: population, gdp, energy_per_capita, methane"):
                load_data(path)

    def test_invalid_and_non_finite_numbers_are_excluded(self):
        rows = self.valid_rows()
        for value in ("not-a-number", "nan", "inf"):
            rows.append({**rows[0], FEATURES[0]: value})
            rows.append({**rows[0], TARGET: value})
        x, y, _ = self.load_rows(rows)
        self.assertEqual(len(y), 6)
        self.assertTrue(np.isfinite(x).all())
        self.assertTrue(np.isfinite(y).all())


class CountrySplitTests(unittest.TestCase):
    def test_split_fingerprint_depends_on_membership_and_role_but_not_order(self):
        train = np.array([1, 3, 5], dtype=np.int64)
        validation = np.array([2, 4])
        test = np.array([0, 6])
        expected = hashlib.sha256(b'{"test":[0,6],"train":[1,3,5],"validation":[2,4]}').hexdigest()

        self.assertEqual(expected, split_fingerprint(train, validation, test))
        self.assertEqual(expected, split_fingerprint(train[::-1].astype(np.int32), validation[::-1], test[::-1]))
        self.assertNotEqual(expected, split_fingerprint(train, test, validation))

    def test_splits_are_disjoint_complete_and_reproducible(self):
        groups = np.repeat([f"Country {index}" for index in range(12)], 4)
        first = split_by_country(groups)
        second = split_by_country(groups)
        all_indices = np.concatenate(first)
        self.assertEqual(len(np.unique(all_indices)), len(groups))
        np.testing.assert_array_equal(np.sort(all_indices), np.arange(len(groups)))
        country_sets = [set(groups[indices]) for indices in first]
        for i in range(3):
            self.assertTrue(country_sets[i])
            np.testing.assert_array_equal(first[i], second[i])
            for j in range(i + 1, 3):
                self.assertTrue(country_sets[i].isdisjoint(country_sets[j]))


    def test_display_spelling_does_not_change_seeded_country_membership(self):
        groups = np.repeat(["Alba", "Bolivia", "Canada", "Denmark", "Ecuador", "France",
                            "Ghana", "Hungary", "India", "Japan", "Kenya", "Latvia"], 4)
        renamed = np.array([
            {"Bolivia": "bolivia", "Canada": "ＣＡＮＡＤＡ", "Ecuador": " ecuador "}.get(group, group)
            for group in groups
        ])
        for seed in (17, 42, 84):
            for original, changed in zip(split_by_country(groups, seed), split_by_country(renamed, seed)):
                np.testing.assert_array_equal(original, changed)

    def test_alt_seed_produces_distinct_and_reproducible_country_holdouts(self):
        groups = np.repeat([f"Country {index}" for index in range(12)], 6)
        default_test_groups = set(groups[split_by_country(groups)[2]])
        alt = split_by_country(groups, seed=17)
        self.assertNotEqual(default_test_groups, set(groups[alt[2]]))
        for indices, repeated in zip(alt, split_by_country(groups, seed=17)):
            np.testing.assert_array_equal(indices, repeated)
        self.assertFalse(set(groups[alt[0]]) & set(groups[alt[2]]))
        self.assertFalse(set(groups[alt[1]]) & set(groups[alt[2]]))

    def test_baseline_median_is_fitted_without_held_out_targets(self):
        groups = np.repeat([f"Country {index}" for index in range(12)], 4)
        train, validation, test = split_by_country(groups)
        x = np.arange(len(groups), dtype=float).reshape(-1, 1)
        y = np.zeros(len(groups))
        y[np.concatenate((train, validation))] = 1
        y[test] = 100

        result = evaluate_holdout(x, y, groups)

        self.assertEqual(result.baseline_metrics["MAE"], 99.0)
        self.assertEqual(set(result.test_countries), set(groups[test]))


class ReportTests(unittest.TestCase):
    def test_json_exposes_disjoint_country_assignments_and_counts_for_every_split(self):
        script = Path(__file__).with_name("validate_model.py")
        result = subprocess.run(
            [sys.executable, str(script), "--sensitivity", "--json"],
            check=True, capture_output=True, encoding="utf-8", timeout=25,
        )
        payload = json.loads(result.stdout)
        _, _, countries = load_data()
        for holdout in (payload["default_holdout"], *payload["sensitivity"]):
            with self.subTest(seed=holdout["seed"]):
                members = holdout["countries_by_split"]
                self.assertEqual(list(members), ["train", "validation", "test"])
                seen = set()
                for role, indices, (rows, groups) in zip(
                    members, split_by_country(countries, holdout["seed"]), holdout["splits"],
                    strict=True,
                ):
                    self.assertEqual(members[role], Counter(countries[indices]))
                    self.assertTrue(seen.isdisjoint(members[role]))
                    seen.update(members[role])
                    self.assertEqual(len(members[role]), groups)
                    self.assertEqual(sum(members[role].values()), rows)
                self.assertEqual(seen, set(countries))
                self.assertEqual(members["test"], {
                    row["country"]: row["rows"] for row in holdout["country_errors"]
                })

    def test_country_breakdown_aggregates_to_claimed_metrics_on_every_holdout(self):
        script = Path(__file__).with_name("validate_model.py")
        result = subprocess.run(
            [sys.executable, str(script), "--sensitivity", "--json"],
            check=True, capture_output=True, encoding="utf-8", timeout=25,
        )
        report = json.loads(result.stdout)
        for holdout in (report["default_holdout"], *report["sensitivity"]):
            rows = holdout["country_errors"]
            self.assertEqual([row["country"] for row in rows], holdout["test_countries"])
            self.assertEqual(sum(row["rows"] for row in rows), holdout["splits"][2][0])
            self.assertTrue(all(row["rows"] > 0 for row in rows))
            for column, metrics_key in (("selected_mae", "selected_metrics"), ("baseline_mae", "baseline_metrics")):
                self.assertAlmostEqual(
                    sum(row[column] for row in rows) / len(rows),
                    holdout[metrics_key]["country-average MAE"],
                )
                self.assertAlmostEqual(
                    sum(row[column] * row["rows"] for row in rows) / sum(row["rows"] for row in rows),
                    holdout[metrics_key]["MAE"],
                )

    def test_country_breakdown_is_opt_in_for_human_readable_output(self):
        script = Path(__file__).with_name("validate_model.py")
        def run(*flags):
            return subprocess.run(
                [sys.executable, str(script), *flags],
                check=True, capture_output=True, encoding="utf-8", timeout=25,
            ).stdout
        plain = run()
        detailed = run("--by-country")
        self.assertNotIn("country | test rows | selected MAE | baseline MAE", plain)
        self.assertTrue(detailed.startswith(plain))
        self.assertIn("country | test rows | selected MAE | baseline MAE", detailed)

    def test_large_finite_values_are_reported_without_a_model_traceback(self):
        script = Path(__file__).with_name("validate_model.py")
        for column in (FEATURES[0], TARGET):
            with self.subTest(column=column), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "extreme.csv"
                rows = [{**row, column: "1e100"} for row in DataLoadingTests.valid_rows()]
                with path.open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=["country", *FEATURES, TARGET])
                    writer.writeheader()
                    writer.writerows(rows)
                run = subprocess.run(
                    [sys.executable, str(script), "--data", str(path), "--json"],
                    capture_output=True, encoding="utf-8", timeout=25,
                )
                self.assertEqual(2, run.returncode)
                self.assertEqual("", run.stdout)
                self.assertIn("Rescale the input", run.stderr)
                self.assertNotIn("Traceback", run.stderr)
                self.assertNotIn(str(path), run.stderr)

    def test_json_counts_each_excluded_row_once_without_leaking_values(self):
        rows = DataLoadingTests.valid_rows()
        rows[0]["country"] = "Country\r\n0"  # Exercise CSV quoting and raw record endings.
        invalid = [
            {**rows[0], "country": " ", TARGET: "not-a-number"},
            {**rows[1], FEATURES[0]: "private-local-value"},
            {**rows[2], TARGET: "inf"},
        ]
        script = Path(__file__).with_name("validate_model.py")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.csv"
            with path.open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.DictWriter(stream, fieldnames=["country", *FEATURES, TARGET])
                writer.writeheader()
                writer.writerows(rows + invalid)
                stream.write("Country 3,1,2,3,4,5,6\r\n")
                stream.write("Country 4,1,2,3,4\r\n")
            source_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
            result = subprocess.run(
                [sys.executable, str(script), "--data", str(path), "--json"],
                check=True, capture_output=True, text=True, timeout=25,
            )
            strict = subprocess.run(
                [sys.executable, str(script), "--data", str(path), "--json", "--strict-input"],
                capture_output=True, text=True, timeout=25,
            )
            self.assertEqual(strict.returncode, 2)
            self.assertEqual(strict.stdout, "")
            self.assertIn("5 of 11 CSV records were excluded", strict.stderr)
            self.assertIn("missing country: 1, invalid numeric values: 2, wrong field count: 2", strict.stderr)
            self.assertIn("record 7 ends at physical line 9: missing country", strict.stderr)
            self.assertIn("record 8 ends at physical line 10: invalid numeric values", strict.stderr)
            self.assertIn("record 11 ends at physical line 13: wrong field count", strict.stderr)
            self.assertNotIn("private-local-value", strict.stderr)
        data = json.loads(result.stdout)
        self.assertEqual(data["input_quality"], {
            "records_read": 11, "records_used": 6, "missing_country": 1, "invalid_numeric": 2,
            "invalid_row_shape": 2,
            "source_sha256": source_sha256,
        })
        self.assertEqual(sum(split[0] for split in data["default_holdout"]["splits"]), 6)
        self.assertNotIn("private-local-value", result.stdout)
        self.assertNotIn(str(path), result.stdout)

    def test_strict_input_explains_exclusions_even_below_country_minimum(self):
        script = Path(__file__).with_name("validate_model.py")
        rows = DataLoadingTests.valid_rows()[:5]
        rows[0]["country"] = "Country\r\n0"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "private-fixture-name.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["country", *FEATURES, TARGET])
                writer.writeheader()
                writer.writerows(rows)
                writer.writerows({**rows[1], TARGET: "private-local-value"} for _ in range(8))

            def call(*options):
                return subprocess.run(
                    [sys.executable, str(script), "--data", str(path), "--json", *options],
                    capture_output=True, encoding="utf-8", timeout=25,
                )

            default = call()
            self.assertEqual(default.returncode, 2)
            self.assertIn("At least six countries", default.stderr)
            strict = call("--strict-input")
            self.assertEqual(strict.returncode, 2)
            self.assertEqual(strict.stdout, "")
            self.assertIn("8 of 13 CSV records were excluded", strict.stderr)
            self.assertIn("record 6 ends at physical line 8: invalid numeric values", strict.stderr)
            self.assertIn("record 10 ends at physical line 12: invalid numeric values", strict.stderr)
            self.assertNotIn("physical line 13", strict.stderr)
            self.assertIn("3 more excluded records", strict.stderr)
            self.assertNotIn("private-local-value", strict.stderr)
            self.assertNotIn(str(path), strict.stderr)

    def test_cli_rejects_invalid_csv_quoting_without_printing_a_partial_report(self):
        script = Path(__file__).with_name("validate_model.py")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "unclosed.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["country", *FEATURES, TARGET])
                writer.writeheader()
                writer.writerows(DataLoadingTests.valid_rows())
                stream.write('"Unclosed private synthetic value')
            result = subprocess.run(
                [sys.executable, str(script), "--data", str(path), "--json"],
                capture_output=True, text=True, timeout=25,
            )
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertIn("CSV", result.stderr)
        self.assertNotIn("private synthetic value", result.stderr)

    def test_cli_csv_errors_report_the_physical_line_not_the_record_number(self):
        header = ",".join(("country", *FEATURES, TARGET))
        cases = {
            "multiline-body": (header + '\r\n"Country\r\nOne",1,2,3,4,5\r\n"Unclosed\r\nvalue', 5),
            "invalid-header": ('"country"x,' + header, 1),
        }
        script = Path(__file__).with_name("validate_model.py")
        for name, (payload, physical_line) in cases.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "input.csv"
                path.write_bytes(payload.encode("utf-8"))
                result = subprocess.run(
                    [sys.executable, str(script), "--data", str(path), "--json"],
                    capture_output=True, encoding="utf-8", timeout=25,
                )
                self.assertEqual(2, result.returncode)
                self.assertEqual("", result.stdout)
                self.assertIn(f"physical line {physical_line}:", result.stderr)
                self.assertNotIn(str(path), result.stderr)
                self.assertNotIn("Unclosed", result.stderr)

    def test_json_cli_reports_the_same_default_holdout_among_all_sensitivity_seeds(self):
        script = Path(__file__).with_name("validate_model.py")
        result = subprocess.run(
            [sys.executable, str(script), "--sensitivity", "--json"],
            check=True, capture_output=True, text=True, timeout=25,
        )
        data = json.loads(result.stdout)
        self.assertEqual(data["schema_version"], 1)
        self.assertEqual(data["runtime_versions"], {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
        })
        for fold_report in data["sensitivity"]:
            self.assertRegex(fold_report["split_sha256"], r"^[0-9a-f]{64}$")
        self.assertGreater(len({result["split_sha256"] for result in data["sensitivity"]}), 1)
        self.assertEqual(data["features"], list(FEATURES))
        self.assertEqual(data["target"], TARGET)
        self.assertEqual([report["seed"] for report in data["sensitivity"]], [17, 42, 84, 124, 201])
        default = data["default_holdout"]
        self.assertEqual(default, data["sensitivity"][1])
        self.assertEqual(len(default["test_countries"]), 6)
        self.assertIn("MAE", default["baseline_metrics"])
        self.assertNotIn(str(script.parent), result.stdout)


    def test_constant_holdouts_report_undefined_r2_without_invalid_json(self):
        script = Path(__file__).with_name("validate_model.py")
        rows = [{**row, TARGET: 20} for row in DataLoadingTests.valid_rows()]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "constant.csv"
            with path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=["country", *FEATURES, TARGET])
                writer.writeheader()
                writer.writerows(rows)
            args = [sys.executable, str(script), "--data", str(path), "--sensitivity"]
            result = subprocess.run(args + ["--json"], check=True, capture_output=True, text=True, timeout=25)
            human = subprocess.run(args, check=True, capture_output=True, text=True, timeout=25)

        payload = json.loads(result.stdout)
        for report in (payload["default_holdout"], *payload["sensitivity"]):
            for mode in ("selected_metrics", "baseline_metrics"):
                self.assertIsNone(report[mode]["R2"])
                self.assertAlmostEqual(report[mode]["MAE"], 0.0)
        self.assertIn("test R2: n/a", human.stdout)


    def test_cli_r2_is_stable_for_nearly_equal_large_holdout_targets(self):
        script = Path(__file__).with_name("validate_model.py")
        rows = DataLoadingTests.valid_rows()
        targets = [row["country"] for row in rows]
        _, _, heldout = split_by_country(np.array(targets))
        self.assertEqual(len(heldout), 2)
        base = 1e19
        for row in rows:
            row[TARGET] = base
        rows[heldout[0]][TARGET] = float(np.nextafter(base, np.inf))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nearly-constant.csv"
            with path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=["country", *FEATURES, TARGET])
                writer.writeheader()
                writer.writerows(rows)
            report = subprocess.run(
                [sys.executable, str(script), "--data", str(path), "--json"],
                check=True, capture_output=True, text=True, timeout=25,
            )
        baseline = json.loads(report.stdout)["default_holdout"]["baseline_metrics"]
        self.assertEqual(baseline["MAE"], 1024.0)
        self.assertAlmostEqual(baseline["R2"], -1.0, places=12)


class CountryMetricsTests(unittest.TestCase):
    def test_small_distinct_targets_do_not_get_perfect_metrics_from_underflow(self):
        unit = 1e-180
        expected = np.array([unit, 2 * unit])
        predictions = np.zeros(2)
        result = metrics(expected, predictions)
        self.assertAlmostEqual(result["RMSE"] / unit, np.sqrt(2.5), places=12)
        self.assertAlmostEqual(result["R2"], -9.0, places=10)
        self.assertEqual(metrics(expected, expected)["R2"], 1.0)

    def test_large_common_offset_preserves_r2_under_row_reordering(self):
        base = 1e19
        next_value = np.nextafter(base, np.inf)
        for values in ([base, next_value], [next_value, base]):
            expected = np.array(values)
            with self.subTest(values=values):
                self.assertAlmostEqual(metrics(expected, np.full(2, base))["R2"], -1.0, places=12)
                self.assertEqual(metrics(expected, expected)["R2"], 1.0)

    def test_r2_outside_float_range_is_reported_as_undefined(self):
        expected = np.array([1e-180, 2e-180])
        result = metrics(expected, np.array([100.0, 100.0]))
        self.assertEqual(result["RMSE"], 100.0)
        self.assertIsNone(result["R2"])

    def test_r2_only_exists_for_a_non_constant_holdout(self):
        for expected, predicted in (([3], [3]), ([3, 3], [3, 4]), ([3, 3], [3, 3])):
            with self.subTest(expected=expected, predicted=predicted):
                result = metrics(np.array(expected), np.array(predicted))
                self.assertIsNone(result["R2"])
                self.assertTrue(np.isfinite(result["MAE"]))
        self.assertEqual(metrics(np.array([1, 2]), np.array([1, 2]))["R2"], 1.0)

    def test_country_mean_does_not_overweight_a_country_with_more_rows(self):
        expected = np.array([10., 0., 0., 0.])
        predicted = np.zeros(4)
        countries = np.array(["A", "B", "B", "B"])
        self.assertEqual(country_mean_absolute_error(expected, predicted, countries), 5.0)



class SelectionMetricTests(unittest.TestCase):
    def test_selection_can_give_each_validation_country_equal_weight(self):
        class FixedModel:
            def __init__(self, equal_countries):
                self.equal_countries = equal_countries

            def fit(self, x, y):
                return self

            def predict(self, x):
                if self.equal_countries:
                    return np.where(x[:, 0] == 0, 4.0, 10.0)
                return np.zeros(len(x))

        x = np.array([[0], [0], [0], [0], [1], [0], [1]])
        y = np.array([0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 10.0])
        names = np.array(["Training", "Many", "Many", "Many", "One", "Test X", "Test Y"])
        split = (np.array([0]), np.array([1, 2, 3, 4]), np.array([5, 6]))
        candidates = {"better-per-row": FixedModel(False), "better-per-country": FixedModel(True)}

        with patch("validate_model.split_by_country", return_value=split):
            with patch("validate_model.candidates", return_value=candidates):
                rows = evaluate_holdout(x, y, names)
                countries = evaluate_holdout(x, y, names, selection_metric="country-mae")

        self.assertEqual(rows.selected_model, "better-per-row")
        self.assertEqual(rows.validation_scores, {"better-per-row": 2.5, "better-per-country": 3.0})
        self.assertEqual(countries.selected_model, "better-per-country")
        self.assertEqual(countries.validation_scores, {"better-per-row": 5.0, "better-per-country": 2.0})
        self.assertEqual(rows.split_sha256, countries.split_sha256)

    def test_cli_declares_opt_in_metric_without_changing_the_partitions(self):
        script = Path(__file__).with_name("validate_model.py")
        command = [sys.executable, str(script), "--json", "--sensitivity"]
        default = subprocess.check_output(command, text=True)
        explicit_rows = subprocess.check_output(command + ["--selection-metric", "row-mae"], text=True)
        self.assertEqual(explicit_rows, default)
        country = json.loads(subprocess.check_output(
            command + ["--selection-metric", "country-mae"], text=True
        ))
        rows = json.loads(default)
        self.assertEqual(country["selection_metric"], "country-mae")
        self.assertEqual(country["input_quality"], rows["input_quality"])
        self.assertEqual(
            [x["split_sha256"] for x in country["sensitivity"]],
            [x["split_sha256"] for x in rows["sensitivity"]],
        )


if __name__ == "__main__":
    unittest.main()
