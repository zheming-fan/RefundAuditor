import json
import math
from collections import Counter
from pathlib import Path

from ..version import AGENT_FRAMEWORK


def load_inference_config(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    required = {"model", "temperature", "top_p", "thinking", "max_output_tokens", "seed",
                "image_max_side", "image_jpeg_quality", "max_recheck_rounds",
                "max_questions_per_round", "agent_framework"}
    if not isinstance(data, dict) or set(data) != required:
        raise ValueError("Inference configuration must contain exactly the documented settings")
    if data["agent_framework"] != AGENT_FRAMEWORK:
        raise ValueError(f"Configuration requires agent_framework={AGENT_FRAMEWORK}")
    if not isinstance(data["model"], str) or not data["model"].strip():
        raise ValueError("model must be a nonempty string")
    if not isinstance(data["thinking"], str) or data["thinking"] not in {"auto", "on", "off"}:
        raise ValueError("thinking must be auto, on or off")
    for key in ("max_output_tokens", "seed", "image_max_side", "image_jpeg_quality",
                "max_recheck_rounds", "max_questions_per_round"):
        if type(data[key]) is not int or data[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    if not 1 <= data["image_jpeg_quality"] <= 100 or data["max_questions_per_round"] < 1:
        raise ValueError("JPEG quality must be 1..100 and question limit positive")
    for key, lower, upper in (("temperature", 0, 2), ("top_p", 0, 1)):
        value = data[key]
        if type(value) not in (int, float) or not math.isfinite(value) or not lower <= value <= upper:
            raise ValueError(f"{key} must be finite and in [{lower}, {upper}]")
    if data["top_p"] == 0:
        raise ValueError("top_p must be positive")
    return data


def dataset_inventory(cases, *, require_paper_counts=False):
    labels = {label: {"cases": 0, "images": 0} for label in ("Negative", "DeepFake")}
    generators = {}
    for case in cases:
        if case.label not in labels:
            raise ValueError("Unexpected label in FraudBench inventory")
        labels[case.label]["cases"] += 1
        labels[case.label]["images"] += case.num_images
        if case.label == "DeepFake":
            group = generators.setdefault(case.generator, {"cases": 0, "images": 0})
            group["cases"] += 1
            group["images"] += case.num_images
    result = {"categories": dict(sorted(Counter(case.category for case in cases).items())),
              "labels": labels, "generators": generators,
              "cases": len(cases), "images": sum(case.num_images for case in cases)}
    matches = (len(result["categories"]) == 29 and labels["Negative"] == {"cases": 400, "images": 1012}
               and labels["DeepFake"] == {"cases": 2532, "images": 5928}
               and len(generators) == 6
               and all(group == {"cases": 422, "images": 988} for group in generators.values()))
    result["matches_paper_counts"] = matches
    result["scope"] = "unfiltered review groups; per-setting filters are recorded separately"
    if require_paper_counts and not matches:
        raise ValueError("Dataset does not match the paper's 29 categories, 2932 cases and 6940 images: "
                         + json.dumps(result, ensure_ascii=False))
    return result
