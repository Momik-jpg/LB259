"""Render the five CO2 country holdouts from a validate_model.py JSON report."""

import argparse
import codecs
import json
import math
import os
import stat
import tempfile
from decimal import Decimal
from pathlib import Path


def sensitivity_points(report):
    if not isinstance(report, dict) or type(report.get("schema_version")) is not int:
        raise ValueError("Expected a CO2 schema-version-1 report with five sensitivity splits.")
    runs = report.get("sensitivity")
    if report["schema_version"] != 1 or report.get("target") != "co2" or not isinstance(runs, list) or len(runs) != 5:
        raise ValueError("Expected a CO2 schema-version-1 report with five sensitivity splits.")

    def read_mae(run, name, seed):
        metrics = run.get(name)
        value = metrics.get("MAE") if isinstance(metrics, dict) else None
        if type(value) in (int, float) and value >= 0:
            try:
                if math.isfinite(value):
                    return value
            except OverflowError:
                pass  # An integer in JSON may exceed the floating-point range.
        raise ValueError(f"Seed {seed}: {name} MAE must be a finite non-negative number.")

    points = []
    seen = set()
    for index, run in enumerate(runs, start=1):
        seed = run.get("seed") if isinstance(run, dict) else None
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError(f"Split {index}: seed must be a non-negative 32-bit integer.")
        if seed in seen:
            raise ValueError(f"Duplicate seed {seed}; each split must appear only once.")
        seen.add(seed)
        points.append((seed, read_mae(run, "selected_metrics", seed), read_mae(run, "baseline_metrics", seed)))
    return sorted(points)


def render(report):
    points = sensitivity_points(report)
    metric = report.get("selection_metric", "row-mae")
    if metric == "row-mae":
        selection = "Modellwahl: Validierungs-MAE je Zeile"
    elif metric == "country-mae":
        selection = "Modellwahl: Validierungs-MAE je Land (gleich gewichtet)"
    else:
        raise ValueError("Unsupported selection_metric: expected row-mae or country-mae.")
    maximum = max(max(model, median) for _, model, median in points)
    compact_scale = 0 < maximum < 1 or maximum > 1e9
    if compact_scale:
        limit = maximum
    else:
        step = max(1, math.ceil(maximum / 4))
        limit = step * 4

    def value_label(value):
        # A small positive MAE must remain distinct from zero even if other
        # runs require an ordinary, much larger axis.
        return f"{value:.3g}" if compact_scale or 0 < value < 0.001 else f"{value:.3f}"

    def describe(seed, model, median):
        model_label, median_label = value_label(model), value_label(median)
        outcome = ""
        if median < model:
            outcome = " Median vor Rundung besser." if median_label == model_label else " Median besser."
        return f"Seed {seed}: Modell {model_label}, Median {median_label}.{outcome}"

    def tick_label(index):
        if index == 0:
            return "0"
        if compact_scale:
            return f"{Decimal(str(maximum)) * index / 4:.3g}".replace(".", ",")
        return str(index * step)

    width = 640
    seed_digits = max(len(str(seed)) for seed, _, _ in points)
    value_characters = max(len(value_label(value)) for _, model, median in points for value in (model, median))
    # Leave room for the seed and the number after the longest bar, even
    # for the largest values accepted by the report schema.
    left = max(104, 25 + 10 * seed_digits)
    right = max(102, 16 + 9 * value_characters)
    span = width - left - right
    content_height = 170 + 56 * len(points)
    rounded_wins = {seed for seed, model, median in points
                    if median < model and value_label(median) == value_label(model)}
    height = content_height + (18 if rounded_wins else 0)
    rows = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        'role="img" aria-labelledby="title description">',
        '<title id="title">Modell und Median in fünf Länderaufteilungen</title>',
        f'<desc id="description">Test-MAE je Zeile. Kürzer ist besser. {selection}. '
        + " ".join(describe(seed, model, median) for seed, model, median in points)
        + "</desc>",
        f'<rect width="{width}" height="{height}" rx="15" fill="#f5f7fc"/>',
        '<g font-family="Arial, sans-serif" fill="#17273c">',
        '<text x="25" y="37" font-size="24" font-weight="700">Wie stabil ist der Modellvorteil?</text>',
        '<text x="25" y="63" font-size="15">Test-MAE je Zeile · kürzer ist besser</text>',
        '<rect x="25" y="82" width="15" height="12" rx="2" fill="#115caa"/>',
        '<text x="48" y="93" font-size="15">Gewähltes Modell</text>',
        '<rect x="220" y="82" width="15" height="12" rx="2" fill="#667486"/>',
        '<text x="243" y="93" font-size="15">Konstanter Median</text>',
        '<text x="25" y="122" font-size="14" font-weight="700">Seed</text>',
    ]
    for i in range(5):
        x = left + span * i / 4
        rows.append(f'<line x1="{x:g}" x2="{x:g}" y1="128" y2="{content_height - 53}" stroke="#d5deeb"/>')
        rows.append(f'<text x="{x:g}" y="122" text-anchor="middle" font-size="12">{tick_label(i)}</text>')

    for i, (seed, model, median) in enumerate(points):
        y = 135 + i * 56
        if median < model:
            rows.append(f'<rect x="16" y="{y - 4}" width="608" height="46" rx="6" fill="#fff0cd"/>')
        rows.append(f'<text x="25" y="{y + 23}" font-size="15" font-weight="700">{seed}</text>')
        if median < model:
            label = "Median besser*" if seed in rounded_wins else "Median besser"
            rows.append(f'<text x="25" y="{y + 39}" font-size="10" font-weight="700">{label}</text>')
        for value, dy, colour in ((model, 0, "#115caa"), (median, 19, "#667486")):
            bar = span * (value / limit) if compact_scale else span * value / limit
            label = value_label(value).replace(".", ",")
            rows.append(f'<rect x="{left}" y="{y + dy}" width="{bar:.2f}" height="14" rx="2" fill="{colour}"/>')
            rows.append(f'<text x="{left + bar + 8:.2f}" y="{y + dy + 12}" font-size="13">{label}</text>')

    rows.extend([
        f'<text x="25" y="{content_height - 31}" font-size="13">{selection}</text>',
        f'<text x="25" y="{content_height - 13}" font-size="13">Beschriftet: Median besser. Die Testländer überlappen.</text>',
    ])
    if rounded_wins:
        rows.append(f'<text x="25" y="{height - 13}" font-size="13">* Gleiche gerundete Anzeige; der Median liegt ungerundet tiefer.</text>')
    rows.extend(["</g>", "</svg>"])
    return "\n".join(rows) + "\n"


def unique_report_fields(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError("Duplicate JSON field in the report.")
        fields[key] = value
    return fields


def write_chart(output: Path, chart: bytes) -> None:
    # Preserve an output symlink and stage beside its target, on the same volume.
    target = output.resolve()
    mode = None
    try:
        with target.open("r+b") as existing:
            # Keep the previous write-permission check without truncating the chart.
            mode = stat.S_IMODE(os.fstat(existing.fileno()).st_mode) & 0o777
    except FileNotFoundError:
        pass

    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=".lb259-chart-", suffix=".tmp", dir=target.parent, delete=False
        ) as staged:
            temporary = Path(staged.name)
            staged.write(chart)
        if mode is not None and os.name != "nt":
            temporary.chmod(mode)
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        raw = args.report.read_bytes()
        # Windows PowerShell 5.1 redirects text as UTF-16LE with a BOM.
        encoding = "utf-16" if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)) else "utf-8-sig"
        result = render(json.loads(raw.decode(encoding), object_pairs_hook=unique_report_fields))
        try:
            same_file = args.output.samefile(args.report)
        except FileNotFoundError:
            same_file = False  # A chart may be generated for the first time.
        if same_file:
            raise ValueError("Report and chart output must be different files.")
        write_chart(args.output, result.encode("utf-8"))
    except (OSError, ValueError) as error:
        parser.exit(2, f"Chart error: {error}\n")


if __name__ == "__main__":
    main()
