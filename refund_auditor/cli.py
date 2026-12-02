from __future__ import annotations
import argparse
import os
import math
import random
import sys
import time
import traceback
from dataclasses import asdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from .pipeline.checkpoint import checkpoint_signatures
from .version import AGENT_FRAMEWORK, PROMPT_VERSION
from .pipeline.manifests import load_case_manifest
from .module.realtime_expert import DEFAULT_EXPERT_ENDPOINT
from .pipeline.case_builder import build_cases, parse_input_arg
from .pipeline.model_client import HttpJsonModelClient, MockModelClient
from .pipeline.model_registry import MODEL_BY_NAME, MODELS
from .pipeline.runner import AuditPipeline
from .pipeline.store import AuditStore
from .pipeline.types import AuditCase, ModelSpec
from .pipeline.util import atomic_write_json, now_iso

def env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    try:
        return int(value)
    except ValueError:
        return default

def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Command-line entry point for the RefundAuditor method.', formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', action='append', default=None, help='Input path as LABEL=PATH or PATH. Repeat for Negative and DeepFake.')
    parser.add_argument('--dataset-root', default=None, help="FraudBench root directory. Expands every category's Negative and DeepFake folders.")
    parser.add_argument('--case-manifest', help='Explicit cases with image paths and review texts; excludes dataset/input discovery.')
    parser.add_argument('--category', action='append', default=None, help='Limit --dataset-root expansion to one category. Repeat to include multiple categories.')
    parser.add_argument('--output', required=True, help='Root directory for audit results.')
    parser.add_argument('--models', nargs='+', choices=sorted(MODEL_BY_NAME), default=None, help='Model names to run. Default: all registered models.')
    parser.add_argument('--api-model', help='Custom OpenAI-compatible model ID')
    parser.add_argument('--api-base-url', help='OpenAI-compatible API base URL, ending in /v1')
    parser.add_argument('--api-key-env', default='MLLM_API_KEY')
    parser.add_argument('--concurrency', type=int, default=2, help='Maximum case-level concurrency per selected model.')
    parser.add_argument('--single-image-api-key-envs', nargs='+', default=None, metavar='ENV', help='SingleImage only: use 1-5 environment variables containing API keys and distribute HTTP attempts across them by thread-safe round-robin.')
    parser.add_argument('--no-resume', action='store_true', help='Recompute reports even when a previous successful report exists.')
    parser.add_argument('--review-mode', action='store_true', help='Group images by review folder.')
    parser.add_argument('--with-review', action='store_true', help='Load and use matched review text.')
    parser.add_argument('--max-recheck-rounds', type=int, default=3)
    parser.add_argument('--max-questions-per-round', type=int, default=2)
    parser.add_argument('--expert-endpoint', default=DEFAULT_EXPERT_ENDPOINT,
                        help='Local AIGI HTTP inference URL (default: %(default)s)')
    parser.add_argument('--expert-api-key-env', default='AIGI_API_KEY')
    parser.add_argument('--expert-timeout', type=float, default=120)
    parser.add_argument('--dry-run', action='store_true', help='Use deterministic mock module outputs; no API keys or network calls required.')
    parser.add_argument('--plan-only', action='store_true', help='Build selected cases and write case_manifest.json/summary.json without model calls.')
    parser.add_argument('--limit', type=int, default=0, help='Process only the first N cases.')
    parser.add_argument('--limit-per-category', type=int, default=0, help='Process at most N cases per category after other filters.')
    parser.add_argument('--min-images', type=int, default=0, help='Keep only cases with at least N images.')
    parser.add_argument('--matched-review-only', action='store_true', help='Keep only cases with matched review text.')
    parser.add_argument('--sample-seed', type=int, default=None, help='Deterministically shuffle cases within each category/bucket before sampling.')
    parser.add_argument('--request-timeout', type=int, default=300, help='HTTP request timeout in seconds.')
    parser.add_argument('--stream', action='store_true', help='Use streaming responses for OpenAI-compatible APIs and print API replies live.')
    parser.add_argument('--thinking', choices=['auto', 'on', 'off'], default='off', help='Control Qwen/DashScope thinking mode: auto keeps provider default; on/off sets enable_thinking.')
    parser.add_argument('--temperature', type=float, default=0.0)
    parser.add_argument('--top-p', type=float, default=0.8)
    parser.add_argument('--image-max-side', type=int, default=env_int('IMAGE_MAX_SIDE', 512), help='Resize API-bound images so the longest side is at most N pixels. Use 0 to disable.')
    parser.add_argument('--image-jpeg-quality', type=int, default=env_int('IMAGE_JPEG_QUALITY', 85), help='JPEG quality for resized API-bound images.')
    parser.add_argument('--max-output-tokens', type=int, default=env_int('MAX_OUTPUT_TOKENS', 16384), help='Set max_tokens/maxOutputTokens for model replies. Use 0 to disable.')
    parser.add_argument('--summary-every', type=int, default=10, help='Flush summary.json after every N completed pairs. Use 0 to flush only at the end.')
    args = parser.parse_args(argv)
    if bool(args.api_model) != bool(args.api_base_url):
        parser.error('--api-model and --api-base-url must be supplied together')
    if args.api_base_url and not args.api_base_url.startswith(('http://', 'https://')):
        parser.error('--api-base-url must be an HTTP(S) URL')
    for name in ('concurrency', 'request_timeout', 'max_questions_per_round'):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    for name in ('limit', 'limit_per_category', 'min_images', 'image_max_side',
                 'max_output_tokens', 'summary_every', 'max_recheck_rounds'):
        if getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be nonnegative")
    if not math.isfinite(args.expert_timeout) or args.expert_timeout <= 0:
        parser.error('--expert-timeout must be finite and positive')
    if not 1 <= args.image_jpeg_quality <= 100:
        parser.error('--image-jpeg-quality must be between 1 and 100')
    if args.dry_run and args.plan_only:
        parser.error('--dry-run and --plan-only are mutually exclusive')
    if args.case_manifest and (args.dataset_root or args.input or args.category):
        parser.error('--case-manifest cannot be combined with dataset/input discovery')
    if not math.isfinite(args.temperature) or not 0 <= args.temperature <= 2:
        parser.error('--temperature must be finite and in [0, 2]')
    if not math.isfinite(args.top_p) or not 0 < args.top_p <= 1:
        parser.error('--top-p must be finite and in (0, 1]')
    args.expert_identity = None
    return args

def expand_dataset_inputs(dataset_root: str | None, categories: list[str] | None) -> list[tuple[str | None, Path]]:
    if not dataset_root:
        return []
    root = Path(dataset_root).expanduser().resolve()
    if not root.exists():
        raise argparse.ArgumentTypeError(f'dataset root does not exist: {root}')
    if not root.is_dir():
        raise argparse.ArgumentTypeError(f'dataset root is not a directory: {root}')
    selected = {item.strip() for item in categories or [] if item.strip()}
    category_dirs = [path for path in sorted(root.iterdir(), key=lambda p: p.name.lower()) if path.is_dir() and (not path.name.startswith('.'))]
    available = {path.name for path in category_dirs}
    if selected:
        missing = sorted(selected - available)
        if missing:
            raise argparse.ArgumentTypeError(f"dataset categories not found under {root}: {', '.join(missing)}")
        category_dirs = [path for path in category_dirs if path.name in selected]
    inputs: list[tuple[str | None, Path]] = []
    for category_dir in category_dirs:
        for label in ('Negative', 'DeepFake'):
            path = category_dir / label
            if path.is_dir():
                inputs.append((label, path.resolve()))
    if not inputs:
        target = 'selected categories' if selected else str(root)
        raise argparse.ArgumentTypeError(f'no Negative/DeepFake folders found in {target}')
    return inputs

def select_models(names: list[str] | None) -> list[ModelSpec]:
    if names:
        return [MODEL_BY_NAME[name] for name in dict.fromkeys(names)]
    return list(MODELS)

def missing_env_vars(models: list[ModelSpec]) -> list[str]:
    return sorted({model.key_env for model in models if not os.getenv(model.key_env)})

def resolve_single_image_api_keys(env_names: list[str] | None) -> list[str]:
    names = [str(name).strip() for name in env_names or [] if str(name).strip()]
    if len(names) > 5:
        raise ValueError('--single-image-api-key-envs accepts at most 5 environment variables')
    if len(names) != len(set(names)):
        raise ValueError('--single-image-api-key-envs contains duplicate environment-variable names')
    missing = [name for name in names if not (os.getenv(name) or '').strip()]
    if missing:
        raise ValueError(f"missing single-image API key env var(s): {', '.join(missing)}")
    keys = [(os.getenv(name) or '').strip() for name in names]
    if len(keys) != len(set(keys)):
        raise ValueError('single-image API key environment variables must contain distinct keys')
    return keys

def format_seconds(seconds: float) -> str:
    seconds = max(0, int(seconds))
    minutes, sec = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f'{hours:d}h{minutes:02d}m{sec:02d}s'
    if minutes:
        return f'{minutes:d}m{sec:02d}s'
    return f'{sec:d}s'

def progress_text(*, done: int, total: int, ok: int, fail: int, skipped: int, started: float, avg_latency_ms: float=0.0, width: int=40) -> str:
    completed = done + skipped
    pct = completed / total if total else 1.0
    filled = min(width, max(0, int(round(width * pct))))
    bar = '#' * filled + '-' * (width - filled)
    elapsed = time.time() - started
    rate = done / elapsed if done > 0 and elapsed > 0 else 0.0
    remaining = max(0, total - completed)
    eta = remaining / rate if rate else 0
    return f"[{bar}] {completed}/{total} {pct * 100:5.1f}% ok={ok} fail={fail} skipped={skipped} avg_case={(format_seconds(avg_latency_ms / 1000) if avg_latency_ms else 'n/a')} elapsed={format_seconds(elapsed)} eta={format_seconds(eta)}"

def print_progress(**kwargs) -> None:
    print('\r' + progress_text(**kwargs), end='', flush=True)

def case_progress_name(case: AuditCase) -> str:
    parts = [case.category or 'unknown_category', case.bucket, case.display_name]
    return ' | '.join((part for part in parts if part))

def summarize_case_selection(cases: list[AuditCase]) -> dict[str, Any]:
    return {'num_cases': len(cases), 'num_images': sum((case.num_images for case in cases)), 'num_categories': len({case.category or 'unknown' for case in cases}), 'by_category': _count_values([case.category for case in cases]), 'by_label': _count_values([case.label for case in cases]), 'by_bucket': _count_values([case.bucket for case in cases]), 'by_review_text_state': _count_values([case.review_text_state for case in cases]), 'by_image_group_state': _count_values([case.image_group_state for case in cases])}

def append_selection_trace(trace: list[dict[str, Any]] | None, stage: str, cases: list[AuditCase]) -> None:
    if trace is None:
        return
    trace.append({'stage': stage, **summarize_case_selection(cases)})

def apply_case_filters(cases: list[AuditCase], args: argparse.Namespace, trace: list[dict[str, Any]] | None=None) -> list[AuditCase]:
    if args.min_images > 0:
        before = len(cases)
        cases = [case for case in cases if case.num_images >= args.min_images]
        print(f'[info] --min-images {args.min_images}: kept {len(cases)}/{before} cases.', flush=True)
        append_selection_trace(trace, 'min_images', cases)
    if args.matched_review_only:
        before = len(cases)
        cases = [case for case in cases if case.review_text_state == 'matched']
        print(f'[info] --matched-review-only: kept {len(cases)}/{before} cases.', flush=True)
        append_selection_trace(trace, 'matched_review_only', cases)
    if args.limit_per_category > 0:
        before = len(cases)
        grouped: dict[str, dict[str, list[AuditCase]]] = {}
        category_order: list[str] = []
        for case in cases:
            category = case.category or 'unknown_category'
            if category not in grouped:
                grouped[category] = {}
                category_order.append(category)
            grouped[category].setdefault(case.bucket, []).append(case)
        if args.sample_seed is not None:
            for category, buckets in grouped.items():
                for bucket, bucket_cases in buckets.items():
                    rng = random.Random(f'{args.sample_seed}:{category}:{bucket}')
                    rng.shuffle(bucket_cases)
        selected: list[AuditCase] = []
        for category in category_order:
            buckets = grouped[category]
            negative_buckets = [bucket for bucket in buckets if bucket == 'Negative']
            deepfake_buckets = sorted((bucket for bucket in buckets if bucket != 'Negative'))
            if args.sample_seed is not None:
                generator_rng = random.Random(f'{args.sample_seed}:{category}:deepfake_bucket_order')
                generator_rng.shuffle(deepfake_buckets)
            bucket_order = negative_buckets + deepfake_buckets
            added_for_category = 0
            round_index = 0
            while added_for_category < args.limit_per_category:
                added_this_round = False
                for bucket in bucket_order:
                    bucket_cases = buckets[bucket]
                    if round_index >= len(bucket_cases):
                        continue
                    selected.append(bucket_cases[round_index])
                    added_for_category += 1
                    added_this_round = True
                    if added_for_category >= args.limit_per_category:
                        break
                if not added_this_round:
                    break
                round_index += 1
        cases = selected
        print(f'[info] --limit-per-category {args.limit_per_category}: kept {len(cases)}/{before} cases across {len(grouped)} categories using bucket-balanced sampling' + (' with seeded DeepFake generator selection' if args.sample_seed is not None else '') + (f' with sample_seed={args.sample_seed}.' if args.sample_seed is not None else '.'), flush=True)
        append_selection_trace(trace, 'limit_per_category', cases)
    elif args.sample_seed is not None:
        rng = random.Random(str(args.sample_seed))
        cases = list(cases)
        rng.shuffle(cases)
        print(f'[info] --sample-seed {args.sample_seed}: shuffled {len(cases)} cases.', flush=True)
    if args.limit > 0:
        before = len(cases)
        cases = cases[:args.limit]
        print(f'[info] --limit {args.limit}: kept {len(cases)}/{before} cases.', flush=True)
        append_selection_trace(trace, 'limit', cases)
    return cases

def _count_values(values: list[str | None]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        key = value or 'unknown'
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))

def _case_manifest_row(case: AuditCase) -> dict[str, Any]:
    return {**case.to_json(), 'num_images': case.num_images,
            'image_rels': [image.rel for image in case.images],
            'image_paths': [str(image.path) for image in case.images]}

def write_case_manifest(*, output_dir: Path, cases: list[AuditCase], models: list[ModelSpec], args: argparse.Namespace, selection_trace: list[dict[str, Any]] | None=None, signatures: dict | None=None) -> Path:
    by_category_bucket: dict[str, dict[str, int]] = {}
    for case in cases:
        category = case.category or 'unknown'
        bucket_counts = by_category_bucket.setdefault(category, {})
        bucket_counts[case.bucket] = bucket_counts.get(case.bucket, 0) + 1
    payload = {'generated_at': now_iso(), 'num_cases': len(cases), 'num_images': sum((case.num_images for case in cases)), 'models': [model.name for model in models], 'filters': {'review_mode': args.review_mode, 'with_review': args.with_review, 'matched_review_only': args.matched_review_only, 'min_images': args.min_images, 'limit_per_category': args.limit_per_category, 'sample_seed': args.sample_seed, 'limit': args.limit, 'with_visual_expert': True, 'image_max_side': args.image_max_side, 'image_jpeg_quality': args.image_jpeg_quality, 'max_output_tokens': args.max_output_tokens, 'single_image_api_key_count': len(getattr(args, 'single_image_api_key_envs', None) or []), 'dry_run': args.dry_run, 'plan_only': args.plan_only}, 'counts': {'by_category': _count_values([case.category for case in cases]), 'by_label': _count_values([case.label for case in cases]), 'by_bucket': _count_values([case.bucket for case in cases]), 'by_review_text_state': _count_values([case.review_text_state for case in cases]), 'by_image_group_state': _count_values([case.image_group_state for case in cases]), 'by_category_bucket': {category: dict(sorted(bucket_counts.items())) for category, bucket_counts in sorted(by_category_bucket.items())}}, 'selection_trace': selection_trace or [{'stage': 'selected', **summarize_case_selection(cases)}], 'cases': [_case_manifest_row(case) for case in cases]}
    path = output_dir / 'case_manifest.json'
    payload['agent_framework'] = AGENT_FRAMEWORK
    payload['model_specs'] = [asdict(model) for model in models]
    payload['execution'] = {name: getattr(args, name) for name in (
        'max_recheck_rounds', 'max_questions_per_round', 'temperature',
        'top_p', 'thinking', 'image_max_side', 'image_jpeg_quality', 'max_output_tokens')}
    payload['execution']['expert_identity'] = args.expert_identity
    payload['execution']['prompt_version'] = PROMPT_VERSION
    payload['execution']['review_policy'] = 'shared_all' if args.with_review else 'none'
    for row in payload['cases']:
        row['enabled_modules'] = ['visual_expert', 'extractor', 'mllm_authenticity', 'authenticity_evidence']
        row['enabled_modules'].extend(['verifier', 'targeted_supplement', 'verifier_update'])
        row['enabled_modules'].append('final_decider')
        row['expected_outputs'] = {'needs_extractor': True, 'needs_verifier': True,
                                   'needs_recheck_update': True, 'needs_final_decision': True}
        if signatures is not None:
            row['run_signatures'] = {model.name: signatures[(row['case_id'], model.name)] for model in models}
    if args.case_manifest:
        from .pipeline.checkpoint import file_digest
        payload['input_manifest'] = {'path': str(Path(args.case_manifest).resolve()),
                                     'sha256': file_digest(Path(args.case_manifest))}
    atomic_write_json(path, payload)
    return path

def run_one(*, case: AuditCase, model: ModelSpec, pipeline: AuditPipeline, client, store: AuditStore, run_signature: str | None = None, expert_identity: dict | None = None) -> tuple[AuditCase, ModelSpec, dict]:
    try:
        report = pipeline.run_case(case, model, client)
    except Exception as exc:
        traceback.print_exc()
        report = {'case': case.to_json(), 'model': {'name': model.name, 'provider': model.provider, 'model_id': model.model_id}, 'modules': {}, 'evidence_ledger': [], 'final_report': {}, 'error': f'worker crashed: {type(exc).__name__}: {exc}', 'latency_ms': 0}
    if run_signature is not None:
        report["run_signature"] = run_signature
    report["expert_identity"] = expert_identity
    if expert_identity and expert_identity.get('status') == 'unavailable':
        report.setdefault('stage_errors', []).append({'module': 'expert_identity', 'error': expert_identity['error']})
        report['degraded'] = True
    store.write_report(case, model, report)
    return (case, model, report)

def run(args: argparse.Namespace) -> int:
    if args.category and (not args.dataset_root):
        print('[error] --category requires --dataset-root', file=sys.stderr)
        return 2
    try:
        inputs = [parse_input_arg(item) for item in args.input or []]
        dataset_inputs = expand_dataset_inputs(args.dataset_root, args.category)
    except argparse.ArgumentTypeError as exc:
        print(f'[error] {exc}', file=sys.stderr)
        return 2
    if dataset_inputs:
        inputs.extend(dataset_inputs)
        categories = sorted({path.parent.name for _label, path in dataset_inputs})
        print(f'[info] expanded --dataset-root to {len(dataset_inputs)} label roots across {len(categories)} categories.', flush=True)
    if not inputs and not args.case_manifest:
        print('[error] provide --input, --dataset-root or --case-manifest.', file=sys.stderr)
        return 2
    deduped_inputs: list[tuple[str | None, Path]] = []
    seen_inputs: set[tuple[str | None, Path]] = set()
    for item in inputs:
        if item in seen_inputs:
            continue
        seen_inputs.add(item)
        deduped_inputs.append(item)
    inputs = deduped_inputs
    models = select_models(args.models)
    if args.api_model:
        models = [ModelSpec(args.api_model, 'openai_compat', args.api_model,
                            args.api_key_env, args.api_base_url.rstrip('/'))]
    single_image_key_envs = list(args.single_image_api_key_envs or [])
    if len(single_image_key_envs) > 5:
        print('[error] --single-image-api-key-envs accepts at most 5 environment variables', file=sys.stderr)
        return 2
    if len(single_image_key_envs) != len(set(single_image_key_envs)):
        print('[error] --single-image-api-key-envs contains duplicate environment-variable names', file=sys.stderr)
        return 2
    if single_image_key_envs and args.review_mode:
        print('[error] --single-image-api-key-envs is only valid without --review-mode', file=sys.stderr)
        return 2
    if single_image_key_envs and len(models) != 1:
        print('[error] --single-image-api-key-envs requires exactly one selected model', file=sys.stderr)
        return 2
    if single_image_key_envs:
        model = models[0]
        if model.provider != 'openai_compat' or 'dashscope' not in (model.endpoint or '').lower():
            print('[error] --single-image-api-key-envs requires one DashScope OpenAI-compatible model', file=sys.stderr)
            return 2
    single_image_api_keys: list[str] = []
    if not args.dry_run and (not args.plan_only):
        if single_image_key_envs:
            try:
                single_image_api_keys = resolve_single_image_api_keys(single_image_key_envs)
            except ValueError as exc:
                print(f'[error] {exc}', file=sys.stderr)
                return 2
        else:
            missing = missing_env_vars(models)
            if missing:
                print(f"[error] missing env var(s): {', '.join(missing)}", file=sys.stderr)
                return 2
    if (not args.expert_endpoint) and (not args.plan_only) and (not args.dry_run):
        print('[error] online inference requires --expert-endpoint', file=sys.stderr)
        return 2
    try:
        cases = (load_case_manifest(args.case_manifest, review_mode=args.review_mode,
                                    with_review=args.with_review) if args.case_manifest else
                 build_cases(inputs, review_mode=args.review_mode, with_review=args.with_review))
    except (ValueError, OSError) as exc:
        print(f'[error] cannot load cases: {exc}', file=sys.stderr)
        return 2
    selection_trace: list[dict[str, Any]] = []
    append_selection_trace(selection_trace, 'built', cases)
    cases = apply_case_filters(cases, args, trace=selection_trace)
    append_selection_trace(selection_trace, 'selected', cases)
    if not cases:
        print('[error] no audit cases found.', file=sys.stderr)
        return 1
    if args.with_review:
        with_text = sum((1 for case in cases if case.review_text_state == 'matched'))
        print(f'[info] {with_text}/{len(cases)} cases have matched review text.', flush=True)
    from .module.realtime_expert import MockAIGIExpert, OnlineAIGIExpert
    detector = (MockAIGIExpert() if args.plan_only or args.dry_run else
                OnlineAIGIExpert(args.expert_endpoint, args.expert_api_key_env, args.expert_timeout))
    if not args.plan_only and not args.dry_run:
        try:
            args.expert_identity = detector.describe()
        except Exception as exc:
            args.expert_identity = {'status': 'unavailable', 'error': str(exc)}
            args.no_resume = True
            print(f'[warn] expert identity unavailable; continuing without checkpoint reuse: {exc}', file=sys.stderr)
    pipeline = AuditPipeline(with_review=args.with_review, visual_expert_detector=detector,
                             max_recheck_rounds=args.max_recheck_rounds,
                             max_questions_per_round=args.max_questions_per_round)
    if args.stream and args.concurrency > 1 and (not (args.dry_run or args.plan_only)):
        print('[warn] --stream with --concurrency > 1 may interleave API replies in the console; use --concurrency 1 for readable streaming logs.', flush=True)
    client = MockModelClient() if args.dry_run or args.plan_only else HttpJsonModelClient(timeout=args.request_timeout, stream=args.stream, thinking=args.thinking, temperature=args.temperature, top_p=args.top_p, image_max_side=args.image_max_side, image_jpeg_quality=args.image_jpeg_quality, max_output_tokens=args.max_output_tokens, api_keys=single_image_api_keys)
    output_dir = Path(args.output).expanduser().resolve()
    signatures = {} if args.plan_only else checkpoint_signatures(cases, models, args)
    try:
        store = AuditStore(output_dir, models, cases, expected_signatures=signatures,
                           agent_framework=AGENT_FRAMEWORK, plan_only=args.plan_only,
                           ignore_existing=args.no_resume)
    except ValueError as exc:
        print(f'[error] {exc}', file=sys.stderr)
        return 2
    manifest_path = write_case_manifest(output_dir=output_dir, cases=cases, models=models, args=args, selection_trace=selection_trace,
                                        signatures=None if args.plan_only else signatures)
    print(f'[manifest] case manifest: {manifest_path}', flush=True)
    summary_path = store.flush_summary()
    if args.plan_only:
        print(f'[plan-only] wrote selected-case summary without model calls: {summary_path}', flush=True)
        return 0
    tasks: list[tuple[AuditCase, ModelSpec]] = []
    skipped = 0
    resume = not args.no_resume
    for case in cases:
        for model in models:
            if resume and store.is_done(case, model, agent_framework=AGENT_FRAMEWORK, run_signature=signatures[(case.case_id, model.name)]):
                skipped += 1
            else:
                tasks.append((case, model))
    total_pairs = len(cases) * len(models)
    print(f'framework={AGENT_FRAMEWORK}', flush=True)
    print('[resume] checkpoint resume is ' + ('enabled; successful existing reports are skipped.' if resume else 'disabled by --no-resume; all reports will be recomputed.'), flush=True)
    if not tasks:
        path = store.flush_summary()
        print(f'[done] nothing to do. Summary: {path}', flush=True)
        return 0
    max_workers = max(1, args.concurrency * len(models))
    done = ok = fail = 0
    total_latency_ms = 0
    started = time.time()
    print_progress(done=done, total=total_pairs, ok=ok, fail=fail, skipped=skipped, started=started)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(run_one, case=case, model=model, pipeline=pipeline, client=client, store=store, run_signature=signatures[(case.case_id, model.name)], expert_identity=args.expert_identity): (case, model) for case, model in tasks}
        for future in as_completed(futures):
            case, model = futures[future]
            try:
                _, _, report = future.result()
            except Exception as exc:
                report = {'error': f'future failed: {type(exc).__name__}: {exc}', 'latency_ms': 0}
            done += 1
            latency_ms = int(report.get('latency_ms', 0) or 0)
            total_latency_ms += latency_ms
            avg_latency_ms = total_latency_ms / done if done else 0.0
            if report.get('error'):
                fail += 1
                status = 'ERR'
            else:
                ok += 1
                status = 'WARN' if report.get('degraded') else 'OK'
            elapsed = time.time() - started
            rate = done / elapsed if elapsed else 0.0
            eta = (len(tasks) - done) / rate if rate else 0.0
            print('\r' + ' ' * 140 + '\r', end='', flush=True)
            print(f'[{done:>{len(str(len(tasks)))}}/{len(tasks)}] ok={ok} fail={fail} avg_case={format_seconds(avg_latency_ms / 1000)} eta={eta:>5.0f}s {status} {model.name:<28} {latency_ms:>6}ms {case_progress_name(case)}' + (f" -- {str(report.get('error'))[:100]}" if report.get('error') else ''), flush=True)
            print_progress(done=done, total=total_pairs, ok=ok, fail=fail, skipped=skipped, started=started, avg_latency_ms=avg_latency_ms)
            if args.summary_every > 0 and done % args.summary_every == 0:
                store.flush_summary()
    path = store.flush_summary()
    print()
    avg_latency_ms = total_latency_ms / done if done else 0.0
    print(f"[done] {done} pairs completed in {time.time() - started:.1f}s (ok={ok}, fail={fail}, avg_case={(format_seconds(avg_latency_ms / 1000) if avg_latency_ms else 'n/a')}). Summary: {path}", flush=True)
    return 0 if fail == 0 else 3

def main(argv: list[str] | None=None) -> int:
    return run(parse_args(argv if argv is not None else sys.argv[1:]))
if __name__ == '__main__':
    sys.exit(main())
