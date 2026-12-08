import codecs
import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

from tools.render_sensitivity import render


def example_report():
    return {
        "schema_version": 1,
        "target": "co2",
        "sensitivity": [
            {"seed": seed, "selected_metrics": {"MAE": float(seed)},
             "baseline_metrics": {"MAE": float(seed + 2)}}
            for seed in (84, 201, 17, 124, 42)
        ],
    }


class SensitivityChartTests(unittest.TestCase):
    def test_normal_report_produces_xml_and_stable_seed_order(self):
        root = ElementTree.fromstring(render(example_report()))
        description = root.find("{http://www.w3.org/2000/svg}desc").text
        positions = [description.index(f"Seed {seed}:") for seed in (17, 42, 84, 124, 201)]
        self.assertEqual(positions, sorted(positions))

    def test_long_seed_and_value_have_room_within_the_chart(self):
        report = example_report()
        entry = report["sensitivity"][0]
        entry["seed"] = 2**32 - 1
        entry["selected_metrics"]["MAE"] = 1_000_000_000
        root = ElementTree.fromstring(render(report))
        namespace = {"svg": "http://www.w3.org/2000/svg"}
        texts = {node.text: node for node in root.findall(".//svg:text", namespace)}
        start = float(root.find(".//svg:line", namespace).get("x1"))
        width = float(root.get("width"))
        seed = texts[str(entry["seed"])]
        value = texts["1000000000,000"]
        with self.subTest(label="seed"):
            self.assertGreaterEqual(start - float(seed.get("x")), 100)
        with self.subTest(label="MAE"):
            self.assertGreaterEqual(width - float(value.get("x")), 120)

    def test_very_large_finite_errors_fit_the_chart(self):
        report = example_report()
        for entry in report["sensitivity"]:
            entry["selected_metrics"]["MAE"] = sys.float_info.max / 2
            entry["baseline_metrics"]["MAE"] = sys.float_info.max
        root = ElementTree.fromstring(render(report))
        ns = {"svg": "http://www.w3.org/2000/svg"}
        texts = root.findall(".//svg:text", ns)
        ticks = [node.text for node in texts if node.get("text-anchor") == "middle"]
        self.assertEqual(len(set(ticks)), 5)
        self.assertEqual(ticks[0], "0")
        self.assertIn("e+308", ticks[-1])
        bars = root.findall(".//svg:rect[@fill='#667486']", ns)[1:]
        self.assertEqual(len(bars), 5)
        self.assertTrue(all(300 < float(bar.get("width")) < 640 for bar in bars))

    def test_alternate_csv_sensitivity_report_can_be_rendered(self):
        root = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "large-errors.csv"
            report_path = Path(directory) / "report.json"
            chart_path = Path(directory) / "chart.svg"
            rows = (f"{country},1,1,1,1,{index * 10**10}" for index, country in enumerate("ABCDEF"))
            csv_path.write_text("country,population,gdp,energy_per_capita,methane,co2\n"
                                + "\n".join(rows) + "\n", encoding="utf-8")
            validation = subprocess.run(
                [sys.executable, str(root / "validate_model.py"), "--data", str(csv_path),
                 "--sensitivity", "--json"],
                capture_output=True, check=False, timeout=30,
            )
            self.assertEqual(validation.returncode, 0, validation.stderr)
            report = json.loads(validation.stdout)
            self.assertTrue(all(run["baseline_metrics"]["MAE"] > 10**9 for run in report["sensitivity"]))
            report_path.write_bytes(validation.stdout)
            chart = subprocess.run(
                [sys.executable, str(root / "tools/render_sensitivity.py"), str(report_path), str(chart_path)],
                capture_output=True, check=False, timeout=15,
            )
            self.assertEqual(chart.returncode, 0, chart.stderr)
            svg = ElementTree.parse(chart_path).getroot()
            self.assertTrue(any("e+10" in (node.text or "") for node in svg.iter()))

    def test_sub_unit_errors_keep_distinct_readable_values_and_visible_bars(self):
        report = example_report()
        for run in report["sensitivity"]:
            run["selected_metrics"]["MAE"] = 2e-7
            run["baseline_metrics"]["MAE"] = 8e-7
        root = ElementTree.fromstring(render(report))
        ns = {"svg": "http://www.w3.org/2000/svg"}
        label = root.find("svg:desc", ns).text
        self.assertIn("Modell 2e-07, Median 8e-07.", label)
        bars = root.findall(".//svg:rect[@fill='#667486']", ns)[1:]
        self.assertEqual(len(bars), 5)
        self.assertTrue(all(float(bar.get("width")) > 300 for bar in bars))

    def test_small_positive_errors_are_not_labelled_zero_on_a_large_axis(self):
        report = example_report()
        run = report["sensitivity"][0]
        run["selected_metrics"]["MAE"] = 0.0004
        run["baseline_metrics"]["MAE"] = 0.0002
        root = ElementTree.fromstring(render(report))
        ns = {"svg": "http://www.w3.org/2000/svg"}
        labels = [node.text for node in root.findall(".//svg:text", ns)]
        description = root.find("svg:desc", ns).text
        self.assertIn("0,0004", labels)
        self.assertIn("0,0002", labels)
        self.assertIn("Seed 84: Modell 0.0004, Median 0.0002. Median besser.", description)

    def test_smallest_positive_error_keeps_finite_coordinates_and_zero_tick(self):
        report = example_report()
        for run in report["sensitivity"]:
            run["selected_metrics"]["MAE"] = 0
            run["baseline_metrics"]["MAE"] = 5e-324
        root = ElementTree.fromstring(render(report))
        ns = {"svg": "http://www.w3.org/2000/svg"}
        self.assertTrue(any(node.text == "0" and node.get("y") == "122"
                            for node in root.findall(".//svg:text", ns)))
        bars = root.findall(".//svg:rect[@fill='#667486']", ns)[1:]
        self.assertTrue(all(300 < float(bar.get("width")) < 640 for bar in bars))

    def test_five_rows_do_not_stand_for_five_splits_with_a_duplicate_seed(self):
        report = example_report()
        report["sensitivity"][-1]["seed"] = report["sensitivity"][0]["seed"]
        with self.assertRaisesRegex(ValueError, "Duplicate seed"):
            render(report)

    def test_seed_and_error_values_have_the_expected_numeric_types(self):
        for field, values in {
            "seed": ("42", True, -1, 2**32),
            "MAE": ("12", False, None, float("nan"), float("inf"), -1, 10**400),
        }.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    report = copy.deepcopy(example_report())
                    entry = report["sensitivity"][0]
                    if field == "seed":
                        entry[field] = value
                    else:
                        entry["selected_metrics"][field] = value
                    with self.assertRaisesRegex(ValueError, "seed|MAE"):
                        render(report)

    def test_cli_refuses_to_overwrite_its_source_report(self):
        for alias_kind in ("same path", "hard link"):
            with self.subTest(alias_kind=alias_kind), tempfile.TemporaryDirectory() as directory:
                input_path = Path(directory) / "report.json"
                original = json.dumps(example_report()).encode("utf-8")
                input_path.write_bytes(original)
                output_path = input_path
                if alias_kind == "hard link":
                    output_path = Path(directory) / "chart.svg"
                    output_path.hardlink_to(input_path)
                result = subprocess.run(
                    [sys.executable, str(Path(__file__).parent / "tools" / "render_sensitivity.py"),
                     str(input_path), str(output_path)],
                    capture_output=True, text=True, check=False, timeout=15,
                )
                self.assertEqual(input_path.read_bytes(), original)
                self.assertEqual(output_path.read_bytes(), original)
                self.assertEqual(result.returncode, 2)
                self.assertIn("different files", result.stderr)

    @unittest.skipUnless(sys.platform == "linux", "uses the Linux process file-size limit")
    def test_cli_leaves_the_previous_chart_intact_when_a_write_stops_partway(self):
        script = Path(__file__).parent / "tools" / "render_sensitivity.py"
        setup = (
            "import resource, runpy, signal; "
            "signal.signal(signal.SIGXFSZ, signal.SIG_IGN); "
            "resource.setrlimit(resource.RLIMIT_FSIZE, (512, 512)); "
            f"runpy.run_path({str(script)!r}, run_name='__main__')"
        )
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            input_path = folder / "report.json"
            output_path = folder / "chart.svg"
            source = json.dumps(example_report()).encode("utf-8")
            original = b'<svg xmlns="http://www.w3.org/2000/svg"><title>previous</title></svg>'
            input_path.write_bytes(source)
            output_path.write_bytes(original)
            self.assertGreater(len(render(example_report()).encode("utf-8")), 512)

            result = subprocess.run(
                [sys.executable, "-c", setup, str(input_path), str(output_path)],
                capture_output=True, text=True, check=False, timeout=15,
            )

            self.assertEqual(result.returncode, 2, result.stdout)
            self.assertIn("Chart error", result.stderr)
            self.assertNotIn("Traceback", result.stderr)
            self.assertEqual(input_path.read_bytes(), source)
            self.assertEqual(output_path.read_bytes(), original)
            self.assertEqual(sorted(path.name for path in folder.iterdir()), ["chart.svg", "report.json"])

    @unittest.skipUnless(sys.platform == "linux", "uses POSIX link and file permissions")
    def test_cli_replaces_the_chart_target_without_removing_its_symlink(self):
        script = Path(__file__).parent / "tools" / "render_sensitivity.py"
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            input_path = folder / "report.json"
            output_path = folder / "chart.svg"
            real_chart = folder / "published.svg"
            input_path.write_text(json.dumps(example_report()), encoding="utf-8")
            real_chart.write_bytes(b"previous chart")
            real_chart.chmod(0o640)
            output_path.symlink_to(real_chart.name)

            result = subprocess.run(
                [sys.executable, str(script), str(input_path), str(output_path)],
                capture_output=True, text=True, check=False, timeout=15,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(output_path.is_symlink())
            self.assertEqual(output_path.readlink(), Path(real_chart.name))
            self.assertEqual(real_chart.read_bytes(), render(example_report()).encode("utf-8"))
            self.assertEqual(real_chart.stat().st_mode & 0o777, 0o640)
            self.assertEqual(sorted(path.name for path in folder.iterdir()), ["chart.svg", "published.svg", "report.json"])

    def test_cli_rejects_duplicate_fields_without_replacing_an_existing_chart(self):
        valid = json.dumps(example_report())
        inputs = (
            valid.replace('"target": "co2"', '"target": "co2", "target": "co2"', 1),
            valid.replace('"MAE": 84.0', '"MAE": 800.0, "MAE": 84.0', 1),
        )
        for text in inputs:
            with self.subTest(text=text[:80]), tempfile.TemporaryDirectory() as directory:
                self.assertNotEqual(text, valid)
                input_path = Path(directory) / "report.json"
                output_path = Path(directory) / "chart.svg"
                input_path.write_text(text, encoding="utf-8-sig")
                output_path.write_bytes(b"previous chart")

                result = subprocess.run(
                    [sys.executable, str(Path(__file__).parent / "tools" / "render_sensitivity.py"),
                     str(input_path), str(output_path)],
                    capture_output=True, text=True, check=False, timeout=15,
                )
                self.assertEqual(result.returncode, 2, result.stdout)
                self.assertIn("Duplicate JSON field", result.stderr)
                self.assertNotIn("Traceback", result.stderr)
                self.assertEqual(output_path.read_bytes(), b"previous chart")

    def test_cli_renders_bom_tagged_utf16_reports_from_windows_redirects(self):
        report = example_report()
        report["fixture_note"] = "Länderaufteilung"
        source = json.dumps(report, ensure_ascii=False, indent=2).replace("\n", "\r\n")
        expected = render(report).encode("utf-8")
        script = Path(__file__).parent / "tools" / "render_sensitivity.py"
        for bom, encoding in ((codecs.BOM_UTF16_LE, "utf-16-le"), (codecs.BOM_UTF16_BE, "utf-16-be")):
            with self.subTest(encoding=encoding), tempfile.TemporaryDirectory() as directory:
                input_path = Path(directory) / "holdout.json"
                output_path = Path(directory) / "chart.svg"
                before = bom + source.encode(encoding)
                input_path.write_bytes(before)
                process = subprocess.run(
                    [sys.executable, str(script), str(input_path), str(output_path)],
                    capture_output=True, text=True, check=False, timeout=15,
                )
                self.assertEqual(process.returncode, 0, process.stderr)
                self.assertEqual(input_path.read_bytes(), before)
                self.assertEqual(output_path.read_bytes(), expected)

    def test_cli_reports_bad_input_without_replacing_the_output(self):
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "report.json"
            output_path = Path(directory) / "chart.svg"
            report = example_report()
            report["sensitivity"][0]["baseline_metrics"] = {}
            input_path.write_text(json.dumps(report), encoding="utf-8")
            output_path.write_bytes(b"previous chart")

            result = subprocess.run(
                [sys.executable, str(Path(__file__).parent / "tools" / "render_sensitivity.py"),
                 str(input_path), str(output_path)],
                capture_output=True, text=True, check=False, timeout=15,
            )

            self.assertEqual(result.returncode, 2)
            self.assertIn("MAE", result.stderr)
            self.assertNotIn("Traceback", result.stderr)
            self.assertEqual(output_path.read_bytes(), b"previous chart")

    def test_chart_distinguishes_model_selection_metric_from_test_metric(self):
        report = example_report()
        row_chart = render(report)
        report["selection_metric"] = "row-mae"
        self.assertEqual(render(report), row_chart)
        report["selection_metric"] = "country-mae"
        country_chart = render(report)
        namespace = {"svg": "http://www.w3.org/2000/svg"}
        for chart, expected in (
            (row_chart, "Modellwahl: Validierungs-MAE je Zeile"),
            (country_chart, "Modellwahl: Validierungs-MAE je Land (gleich gewichtet)"),
        ):
            root = ElementTree.fromstring(chart)
            self.assertIn(expected, [x.text for x in root.findall(".//svg:text", namespace)])
            self.assertIn(expected, root.find("svg:desc", namespace).text)
            self.assertIn("Test-MAE je Zeile", root.find("svg:desc", namespace).text)

    def test_unknown_selection_method_is_not_silently_labelled_as_default(self):
        for unexpected in (None, True, "other", []):
            with self.subTest(unexpected=unexpected):
                report = example_report()
                report["selection_metric"] = unexpected
                with self.assertRaisesRegex(ValueError, "selection_metric"):
                    render(report)

    def test_median_advantage_is_labelled_without_relying_on_colour(self):
        report = example_report()
        first, second, third = report["sensitivity"][:3]
        first["selected_metrics"]["MAE"] = 12.10
        first["baseline_metrics"]["MAE"] = 12.0999
        second["selected_metrics"]["MAE"] = second["baseline_metrics"]["MAE"]
        third["baseline_metrics"]["MAE"] = third["selected_metrics"]["MAE"] - 1
        root = ElementTree.fromstring(render(report))
        ns = {"svg": "http://www.w3.org/2000/svg"}
        labels = root.findall(".//svg:text", ns)
        self.assertEqual(sum(node.text == "Median besser" for node in labels), 1)
        self.assertEqual(sum(node.text == "Median besser*" for node in labels), 1)
        footnote = next(node for node in labels if (node.text or "").startswith("* "))
        self.assertIn("Gleiche gerundete Anzeige", footnote.text)
        self.assertIn("ungerundet tiefer", footnote.text)
        self.assertLess(int(footnote.attrib["y"]), int(root.attrib["height"]))
        description = root.find("svg:desc", ns).text
        self.assertIn("Seed 84: Modell 12.100, Median 12.100. Median vor Rundung besser.", description)
        self.assertNotIn("Seed 201: Modell 203.000, Median 203.000. Median vor Rundung besser.", description)
