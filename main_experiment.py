from __future__ import annotations

import argparse
import json
import math
import platform
import random
import sys
from pathlib import Path
from importlib.metadata import PackageNotFoundError, version

from refund_auditor.cli import main as run_audit, expand_dataset_inputs
from refund_auditor.pipeline.case_builder import build_cases
from refund_auditor.pipeline.configuration import load_inference_config, dataset_inventory
from refund_auditor.module.realtime_expert import DEFAULT_EXPERT_ENDPOINT
from refund_auditor.pipeline.util import atomic_write_json

ROOT = Path(__file__).resolve().parent
SCENARIOS = {
    "single_no_review": [],
    "single_with_review": ["--with-review", "--matched-review-only"],
    "multi_no_review": ["--review-mode", "--min-images", "2"],
    "multi_with_review": ["--review-mode", "--min-images", "2",
                          "--with-review", "--matched-review-only"],
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Run the four FraudBench settings with the inference configuration.')
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--scenario", choices=["all", *SCENARIOS], default="all")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/inference.json")
    parser.add_argument("--require-paper-dataset", action="store_true", help="Require the unfiltered FraudBench v1 counts reported in the paper")
    parser.add_argument("--api-model", default=None, help="OpenAI-compatible model ID")
    parser.add_argument("--api-base-url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    parser.add_argument("--api-key-env", default="MLLM_API_KEY")
    parser.add_argument("--expert-endpoint", default=DEFAULT_EXPERT_ENDPOINT,
                        help="Local AIGI HTTP inference URL (default: %(default)s)")
    parser.add_argument("--expert-api-key-env", default="AIGI_API_KEY")
    parser.add_argument("--expert-timeout", type=float, default=120)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0, help="Smoke run only; 0 runs the full set")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        config = load_inference_config(args.config)
    except (ValueError, OSError) as exc:
        raise SystemExit(f"Invalid configuration: {exc}") from exc
    if args.api_model:
        config["model"] = args.api_model
    if not args.api_base_url.startswith(("http://", "https://")):
        raise SystemExit("api-base-url must be an HTTP(S) URL")
    random.seed(config["seed"])
    if args.concurrency < 1 or args.limit < 0:
        raise SystemExit("concurrency must be positive and limit nonnegative")
    if not math.isfinite(args.expert_timeout) or args.expert_timeout <= 0:
        raise SystemExit("expert-timeout must be finite and positive")
    if not args.plan_only and not args.expert_endpoint:
        raise SystemExit("Online inference requires --expert-endpoint")
    try:
        inventory = dataset_inventory(build_cases(expand_dataset_inputs(args.dataset_root, None),
                                      review_mode=True, with_review=True),
                                      require_paper_counts=args.require_paper_dataset)
    except (ValueError, argparse.ArgumentTypeError) as exc:
        raise SystemExit(str(exc)) from exc
    scenarios = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    records = []
    for scenario in scenarios:
        output = Path(args.output).expanduser().resolve() / scenario
        record = {"configuration": config, "scenario": scenario,
                  "dataset_root": str(Path(args.dataset_root).expanduser().resolve()),
                  "expert_endpoint": args.expert_endpoint,
                  "expert_api_key_env": args.expert_api_key_env,
                  "expert_timeout": args.expert_timeout, "limit": args.limit,
                  "api_base_url": args.api_base_url, "api_key_env": args.api_key_env,
                  "dataset_inventory": inventory,
                  "require_paper_dataset": args.require_paper_dataset}
        record_path = output / "experiment_config.json"
        if record_path.exists() and not args.no_resume:
            previous = json.loads(record_path.read_text(encoding="utf-8"))
            if previous != record:
                raise SystemExit("Output contains another configuration; use a new output directory")
        records.append((scenario, output, record_path, record))
    output_root = Path(args.output).expanduser().resolve()
    atomic_write_json(output_root / "dataset_inventory.json", inventory)
    try:
        pillow_version = version("Pillow")
    except PackageNotFoundError:
        pillow_version = None
    atomic_write_json(output_root / "runtime_environment.json", {
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": {"Pillow": pillow_version},
        "note": "Environment of the latest invocation; model and source identities are in per-case run signatures.",
    })
    exit_code = 0
    for scenario, output, record_path, record in records:
        atomic_write_json(record_path, record)
        command = ["--dataset-root", args.dataset_root, "--output", str(output),
                   "--api-model", config["model"],
                   "--api-base-url", args.api_base_url, "--api-key-env", args.api_key_env,
                   "--thinking", config["thinking"],
                   "--temperature", str(config["temperature"]), "--top-p", str(config["top_p"]),
                   "--max-recheck-rounds", str(config["max_recheck_rounds"]),
                   "--max-questions-per-round", str(config["max_questions_per_round"]),
                   "--max-output-tokens", str(config["max_output_tokens"]),
                   "--image-max-side", str(config["image_max_side"]),
                   "--image-jpeg-quality", str(config["image_jpeg_quality"]),
                   "--sample-seed", str(config["seed"]),
                   "--concurrency", str(args.concurrency), "--limit", str(args.limit),
                   *SCENARIOS[scenario]]
        if args.plan_only:
            command.append("--plan-only")
        else:
            command += ["--expert-endpoint", args.expert_endpoint,
                        "--expert-api-key-env", args.expert_api_key_env,
                        "--expert-timeout", str(args.expert_timeout)]
        if args.no_resume:
            command.append("--no-resume")
        try:
            result = run_audit(command)
        except Exception as exc:
            print(f"[error] {scenario}: {exc}", file=sys.stderr)
            result = 3
        exit_code = exit_code or result
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
