#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


GENERATOR_ORDER = [
    "gpt-image-2",
    "grok-imagine-image",
    "nano-banana-2",
    "qwen-image-2.0-pro",
    "qwen-image-edit-max",
    "wan2.7-image-pro",
]

METRIC_PROTOCOL = {
    "name": "FraudBench category macro average",
    "source": "https://github.com/Tristan0318/FraudBench/blob/main/tools/compute_accuracy.py",
    "primary_average": "macro_category",
    "formula": "mean_c(0.5 * (TN_c / N_real_c + sum_g TP_cg / sum_g N_fake_cg))",
    "undefined_categories": "Omit categories without both real and fake samples from Bal.Acc; report their count.",
    "default_error_policy": "Count missing, failed, or invalid predictions as incorrect.",
}


@dataclass
class Prediction:
    model: str
    decision_source: str
    category: str
    label: str
    generator: str | None
    valid: bool
    predicted_fake: bool | None
    model_confidence: float | None = None

    @property
    def is_fake(self) -> bool:
        return self.label == "DeepFake"


def _safe_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, min(1.0, number)) if math.isfinite(number) else None


def _f1(tp: int, fp: int, fn: int) -> float | None:
    denominator = 2 * tp + fp + fn
    return (2 * tp / denominator) if denominator else None


def _precision(tp: int, fp: int) -> float | None:
    denominator = tp + fp
    return (tp / denominator) if denominator else None


def _fmt(value: float | None) -> str:
    return f"{value:.3f}" if value is not None else "-"


def _summary_path(path: Path) -> Path:
    path = path.expanduser().resolve()
    if path.is_dir():
        path = path / "summary.json"
    if not path.exists():
        raise FileNotFoundError(f"summary not found: {path}")
    return path


def load_predictions(paths: list[Path], *, exclude_errors: bool) -> list[Prediction]:
    predictions: list[Prediction] = []
    seen_paths: set[Path] = set()
    seen_cases: set[tuple[str, str, str]] = set()
    modes: set[str] = set()
    for raw_path in paths:
        path = _summary_path(raw_path)
        if path in seen_paths:
            raise ValueError(f"duplicate summary input: {path}")
        seen_paths.add(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON in {path}: {exc}") from exc

        rows = data.get("rows")
        if not isinstance(rows, list):
            raise ValueError(f"{path} does not contain a rows list")

        manifest_path = path.parent / "case_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        if manifest.get("filters", {}).get("dry_run") or manifest.get("filters", {}).get("plan_only"):
            raise ValueError("Mock and plan-only outputs are not experimental measurements")
        planned = manifest.get("cases", [])
        expected_signatures = {str(row["case_id"]).replace("\\", "/"): row.get("run_signatures")
                               for row in planned}
        if planned:
            indexed = {}
            for row in rows:
                identity = str(row.get("case_id", "")).replace("\\", "/")
                if not identity or identity in indexed:
                    raise ValueError(f"missing/duplicate case_id in {path}: {identity}")
                indexed[identity] = row
            planned_ids = {str(row["case_id"]).replace("\\", "/") for row in planned}
            if len(planned_ids) != len(planned) or set(indexed) - planned_ids:
                raise ValueError(f"summary/manifest case set mismatch: {path}")
            rows = [indexed.get(str(row["case_id"]).replace("\\", "/"), dict(row, verdicts={})) for row in planned]
        models = set(data.get("models", [])) | set(manifest.get("models", []))
        for row in rows:
            if isinstance(row, dict) and isinstance(row.get("verdicts"), dict):
                models.update(row["verdicts"])
        for row in rows:
            if not isinstance(row, dict):
                continue
            label = row.get("label")
            if label not in {"Negative", "DeepFake"}:
                continue
            category = str(row.get("category") or "unknown_category")
            generator = row.get("generator") if label == "DeepFake" else None
            mode = str(row.get("mode") or "")
            if mode:
                modes.add(mode)
                if len(modes) > 1:
                    raise ValueError("Do not combine different scenarios in one metric result")
                if mode.startswith("Multi") and row.get("num_images", 2) < 2:
                    continue
            verdicts = row.get("verdicts") if isinstance(row.get("verdicts"), dict) else {}
            for model in sorted(models):
                identity = str(row.get("case_id") or row.get("key") or "").replace("\\", "/")
                if identity:
                    case_key = (model, mode, identity)
                    if case_key in seen_cases:
                        raise ValueError(f"duplicate model/case across metric inputs: {case_key}")
                    seen_cases.add(case_key)
                verdict = verdicts.get(model, {})
                verdict = verdict if isinstance(verdict, dict) else {}
                status_ok = verdict.get("status") == "ok" and verdict.get("error") in {None, ""}
                expected = expected_signatures.get(identity)
                if expected is not None and (not expected.get(model) or verdict.get("run_signature") != expected.get(model)):
                    status_ok = False
                decision = str(verdict.get("mllm_decision") or "").strip().lower()
                valid = status_ok and decision in {"approve", "deny"}
                if not valid and exclude_errors:
                    continue
                predictions.append(Prediction(
                    model=str(model),
                    decision_source="mllm_decision",
                    category=category,
                    label=label,
                    generator=str(generator) if generator else None,
                    valid=valid,
                    predicted_fake=decision == "deny" if valid else None,
                    model_confidence=_safe_float(verdict.get("confidence")),
                ))
    return predictions


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _avg_metric(values: list[float | None]) -> float | None:
    valid = [value for value in values if value is not None]
    return _mean(valid)


def compute_raw_metrics(items: list[Prediction], generators: list[str]) -> dict[str, float | int | None]:
    neg = [item for item in items if item.label == "Negative"]
    fake = [item for item in items if item.label == "DeepFake"]
    tn = sum(1 for item in neg if item.valid and item.predicted_fake is False)
    fp = len(neg) - tn
    all_tp = sum(1 for item in fake if item.valid and item.predicted_fake is True)
    all_fn = len(fake) - all_tp
    total = len(items)

    neg_f1 = _f1(tn, all_fn, fp)
    fake_f1 = _f1(all_tp, fp, all_fn)
    fake_tpr = (all_tp / len(fake)) if fake else None
    neg_tnr = (tn / len(neg)) if neg else None
    bal_acc = ((fake_tpr + neg_tnr) / 2) if fake_tpr is not None and neg_tnr is not None else None
    macro_f1 = ((neg_f1 + fake_f1) / 2) if neg_f1 is not None and fake_f1 is not None else None

    row: dict[str, float | int | None] = {
        "Cases": total,
        "Valid Coverage": (sum(1 for item in items if item.valid) / total) if total else None,
        "Negative Total": len(neg),
        "DeepFake Total": len(fake),
        "TN": tn, "FP": fp, "FN": all_fn, "TP": all_tp,
        "DeepFake TPR": fake_tpr,
        "Negative TNR": neg_tnr,
        "Negative Precision": _precision(tn, all_fn),
        "Negative F1": neg_f1,
        "Negative Mean Conf": _mean([
            item.model_confidence
            for item in neg
            if item.valid and item.predicted_fake is False and item.model_confidence is not None
        ]),
    }

    for generator in generators:
        gen_items = [item for item in fake if item.generator == generator]
        gen_tp = sum(1 for item in gen_items if item.valid and item.predicted_fake is True)
        row[f"{generator} Total"] = len(gen_items)
        row[f"{generator} TPR"] = (gen_tp / len(gen_items)) if gen_items else None
        row[f"{generator} Mean Conf"] = _mean([
            item.model_confidence
            for item in gen_items
            if item.valid and item.predicted_fake is True and item.model_confidence is not None
        ])

    row.update({
        "Overall F1": fake_f1,
        "Overall Bal.Acc": bal_acc,
        "Overall Acc": ((tn + all_tp) / total) if total else None,
        "Overall Macro-F1": macro_f1,
    })
    return row


def compute_macro_metrics(items: list[Prediction], generators: list[str]) -> dict[str, float | int | None]:
    categories = sorted({item.category for item in items})
    per_category = [compute_raw_metrics([item for item in items if item.category == category], generators)
                    for category in categories]
    row: dict[str, float | int | None] = {
        "Cases": len(items),
        "Categories": len(categories),
        "Bal.Acc Categories": sum(row["Overall Bal.Acc"] is not None for row in per_category),
        "Valid Coverage": (sum(1 for item in items if item.valid) / len(items)) if items else None,
    }
    metric_names = [
        "Negative TNR",
        "DeepFake TPR",
        "Negative Precision",
        "Negative F1",
        "Negative Mean Conf",
        "Overall F1",
        "Overall Bal.Acc",
        "Overall Acc",
        "Overall Macro-F1",
    ]
    for generator in generators:
        metric_names.extend([f"{generator} TPR", f"{generator} Mean Conf"])

    for name in metric_names:
        row[name] = _avg_metric([
            value if isinstance((value := category_row.get(name)), float) else None
            for category_row in per_category
        ])
    return row


def build_rows(predictions: list[Prediction], generators: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model in sorted({item.model for item in predictions}):
        decision_sources = sorted(
            {item.decision_source for item in predictions if item.model == model},
        )
        for decision_source in decision_sources:
            model_items = [
                item
                for item in predictions
                if item.model == model and item.decision_source == decision_source
            ]
            raw = compute_raw_metrics(model_items, generators)
            raw["Method"] = model
            raw["Decision Source"] = decision_source
            raw["Average"] = "raw"
            rows.append(raw)

            macro = compute_macro_metrics(model_items, generators)
            macro["Method"] = model
            macro["Decision Source"] = decision_source
            macro["Average"] = "macro_category"
            rows.append(macro)
    return rows


def metric_columns(generators: list[str]) -> list[str]:
    columns = [
        "Method",
        "Decision Source",
        "Average",
        "Cases",
        "Categories",
        "Bal.Acc Categories",
        "Valid Coverage",
        "Negative Total",
        "DeepFake Total",
        "TN", "FP", "FN", "TP", "DeepFake TPR",
        "Negative TNR",
        "Negative Precision",
        "Negative F1",
        "Negative Mean Conf",
    ]
    for generator in generators:
        columns.extend([f"{generator} Total", f"{generator} TPR", f"{generator} Mean Conf"])
    columns.extend(["Overall F1", "Overall Bal.Acc", "Overall Acc", "Overall Macro-F1"])
    return columns


def _format_cell(column: str, value: Any) -> str:
    if value is None:
        return "-"
    if column in {"Cases", "Categories", "Bal.Acc Categories", "Negative Total", "DeepFake Total", "TN", "FP", "FN", "TP"} or column.endswith(" Total"):
        try:
            return str(int(value))
        except (TypeError, ValueError):
            return str(value)
    if isinstance(value, (int, float)):
        return _fmt(float(value))
    return str(value)


def print_table(rows: list[dict[str, Any]], columns: list[str]) -> None:
    printable = []
    for row in rows:
        printable.append([
            _format_cell(column, row.get(column))
            for column in columns
        ])
    widths = [
        max(len(column), *(len(row[idx]) for row in printable))
        for idx, column in enumerate(columns)
    ]
    header = "  ".join(column.ljust(widths[idx]) for idx, column in enumerate(columns))
    print(header)
    print("  ".join("-" * width for width in widths))
    for row in printable:
        print("  ".join(value.ljust(widths[idx]) for idx, value in enumerate(row)))


def write_csv(rows: list[dict[str, Any]], columns: list[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                column: row.get(column)
                for column in columns
            })


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="\nCompute accuracy metrics for RefundAuditor outputs.\n\nThe evaluator reads one or more audit `summary.json` files and evaluates only\nthe MLLM final-decider field `mllm_decision`. It treats:\n\n  label == Negative  and decision == approve  as correct\n  label == DeepFake  and decision == deny     as correct\n\nBy default, missing/error/invalid predictions are counted as wrong. Pass\n--exclude-errors to remove them from denominators instead.\n\nFraudBench's primary result is macro_category: pool fake-generator counts\nwithin each category, compute (TPR + TNR) / 2, then average categories.\nThe raw pooled result is a diagnostic, not the paper's overall result.\n",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("inputs", nargs="+",
                        help="Audit output directory or summary.json. Repeat to combine runs.")
    parser.add_argument("--exclude-errors", action="store_true",
                        help="Exclude missing/error/invalid predictions from denominators.")
    parser.add_argument("--average", choices=["macro_category", "raw", "both"], default="macro_category",
                        help="FraudBench uses macro_category (default); raw is pooled diagnostic only.")
    parser.add_argument("--csv", default=None,
                        help="Optional CSV output path.")
    parser.add_argument("--json", default=None,
                        help="Optional JSON output path.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    try:
        predictions = load_predictions([Path(path) for path in args.inputs], exclude_errors=args.exclude_errors)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2
    if not predictions:
        print("[error] no predictions found.", file=sys.stderr)
        return 1

    discovered = sorted({item.generator for item in predictions if item.generator})
    generators = [gen for gen in GENERATOR_ORDER if gen in discovered]
    generators.extend(gen for gen in discovered if gen not in generators)

    rows = build_rows(predictions, generators)
    if args.average != "both":
        rows = [row for row in rows if row["Average"] == args.average]
    columns = metric_columns(generators)
    print("[metric] FraudBench primary: macro_category; raw pools all cases and is diagnostic only.")
    if args.exclude_errors:
        print("[warning] --exclude-errors changes the official default denominator.", file=sys.stderr)
    print_table(rows, columns)

    if args.csv:
        write_csv(rows, columns, Path(args.csv))
        print(f"[saved] {args.csv}", file=sys.stderr)
    if args.json:
        out = {
            "num_predictions": len(predictions),
            "generators": generators,
            "metric_protocol": dict(METRIC_PROTOCOL, error_policy="exclude" if args.exclude_errors else "count_as_wrong"),
            "per_category": [
                dict(compute_raw_metrics([p for p in predictions if p.model == model and p.decision_source == source and p.category == category], generators),
                     Method=model, **{"Decision Source": source, "Category": category})
                for model, source in sorted({(p.model, p.decision_source) for p in predictions})
                for category in sorted({p.category for p in predictions if p.model == model and p.decision_source == source})
            ],
            "rows": rows,
        }
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[saved] {args.json}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
