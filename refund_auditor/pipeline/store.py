from __future__ import annotations

import hashlib
import re
import threading
from pathlib import Path
from typing import Any

from .token_usage import summarize_api_usage
from .types import AuditCase, ModelSpec
from .util import atomic_write_json, atomic_write_text, now_iso, safe_name


VALID_DECISIONS = {"approve", "deny"}


def model_directory(model_name: str) -> str:
    reserved = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    reserved.update(f"{prefix}{i}" for prefix in ("COM", "LPT") for i in range(1, 10))
    if (re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9._-]{0,99}", model_name)
            and not model_name.endswith(".")
            and model_name.split(".", 1)[0].upper() not in reserved):
        return model_name
    digest = hashlib.sha256(model_name.encode("utf-8")).hexdigest()
    return f"model~{digest}"


REFUNDAUDITOR_STEP_MODULES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "01_extractor_initial",
        "Extractor initial evidence collection",
        ("visual_expert", "extractor", "mllm_authenticity", "authenticity_evidence"),
    ),
    (
        "02_verifier_verification",
        "Verifier claim-hypothesis verification",
        ("verifier",),
    ),
    (
        "03_extractor_supplement",
        "Extractor targeted supplement",
        ("targeted_supplement",),
    ),
    (
        "04_verifier_update",
        "Verifier updated risk scores from supplement answers",
        ("verifier_update",),
    ),
    (
        "05_decider_final",
        "Decider final decision",
        ("final_decider",),
    ),
)

STAGE_OUTPUTS_DIR = "stage_outputs"
REFUNDAUDITOR_STAGE_MODULES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "01_evidence_collection",
        "Collected visual evidence",
        ("visual_expert", "extractor", "mllm_authenticity", "authenticity_evidence"),
    ),
    (
        "02_claim_verification",
        "Claim verification from collected evidence",
        ("verifier",),
    ),
    (
        "03_recheck_and_claim_update",
        "Targeted recheck answers and updated claim-verification risks",
        ("targeted_supplement", "verifier_update"),
    ),
    (
        "04_final_decision",
        "Decider final decision",
        ("final_decider",),
    ),
)

MODULE_RESULTS_DIR = "module_results"
MODULE_OUTPUTS_DIR = "module_outputs"
MODULE_OUTPUT_INDEX_DIR = "module_output_index"
MLLM_RAW_RESPONSES_DIR = "mllm_raw_responses"




def _decision(report: dict[str, Any]) -> str:
    final = report.get("final_report") if isinstance(report.get("final_report"), dict) else {}
    return str(final.get("mllm_decision") or "").strip().lower()


def _report_status(report: dict[str, Any]) -> str:
    if report.get("error") not in {None, ""}:
        return "error"
    return "ok" if _decision(report) in VALID_DECISIONS else "invalid"


def _api_usage_requests(report: dict[str, Any]) -> list[dict[str, Any]]:
    usage = report.get("api_usage") if isinstance(report.get("api_usage"), dict) else {}
    requests = usage.get("requests") if isinstance(usage, dict) else None
    return [item for item in (requests or []) if isinstance(item, dict)]


def _api_usage_summary(report: dict[str, Any]) -> dict[str, Any]:
    usage = report.get("api_usage") if isinstance(report.get("api_usage"), dict) else {}
    summary = usage.get("summary") if isinstance(usage, dict) else None
    return summary if isinstance(summary, dict) else summarize_api_usage(_api_usage_requests(report))


def _raw_response_filename(index: int, record: dict[str, Any]) -> str:
    module = safe_name(str(record.get("module") or "request"))
    try:
        attempt = max(1, int(record.get("attempt") or 1))
    except (TypeError, ValueError):
        attempt = 1
    return f"{index:02d}_{module}_attempt_{attempt}.txt"


def externalize_mllm_raw_responses(
    output_dir: Path,
    bucket_dir: str,
    model_name: str,
    case_file: str,
    report: dict[str, Any],
) -> dict[str, Any]:
    requests = _api_usage_requests(report)
    case_stem = Path(case_file).stem
    raw_dir = output_dir / bucket_dir / model_directory(model_name) / MLLM_RAW_RESPONSES_DIR / case_stem
    if raw_dir.is_dir():
        for existing in raw_dir.iterdir():
            if existing.is_file() and (existing.suffix == ".txt" or existing.name == "index.json"):
                existing.unlink()
    stored_requests: list[dict[str, Any]] = []
    index_entries: list[dict[str, Any]] = []

    for index, request in enumerate(requests, start=1):
        stored_request = dict(request)
        raw_text = stored_request.pop("raw_response_text", None)
        if isinstance(raw_text, str):
            filename = _raw_response_filename(index, request)
            raw_path = raw_dir / filename
            atomic_write_text(raw_path, raw_text)
            relative_path = _relative_path(raw_path, output_dir)
            stored_request["raw_response_path"] = relative_path
            index_entries.append({
                "sequence": index,
                "request_label": request.get("request_label"),
                "module": request.get("module"),
                "attempt": request.get("attempt"),
                "status": request.get("status"),
                "api_key_slot": request.get("api_key_slot"),
                "raw_response_path": relative_path,
                "character_count": len(raw_text),
            })
        stored_requests.append(stored_request)

    stored_report = dict(report)
    usage = report.get("api_usage") if isinstance(report.get("api_usage"), dict) else {}
    stored_usage = dict(usage)
    stored_usage["requests"] = stored_requests
    stored_report["api_usage"] = stored_usage

    if index_entries:
        index_path = raw_dir / "index.json"
        atomic_write_json(index_path, {
            "case": report.get("case") if isinstance(report.get("case"), dict) else {},
            "model": report.get("model") if isinstance(report.get("model"), dict) else {},
            "responses": index_entries,
        })
        stored_report["mllm_raw_responses"] = {
            "index_path": _relative_path(index_path, output_dir),
            "count": len(index_entries),
        }

    return stored_report


def _module_output(modules: dict[str, Any], module_name: str) -> dict[str, Any]:
    module = modules.get(module_name)
    if not isinstance(module, dict):
        return {}
    output = module.get("output")
    return output if isinstance(output, dict) else {}


def _module_evidence(modules: dict[str, Any], module_names: tuple[str, ...]) -> list[dict[str, Any]]:
    ledger: list[dict[str, Any]] = []
    for module_name in module_names:
        module = modules.get(module_name)
        if not isinstance(module, dict):
            continue
        evidence_items = module.get("evidence")
        if isinstance(evidence_items, list):
            ledger.extend(item for item in evidence_items if isinstance(item, dict))
    return ledger


def _extractor_step_output(modules: dict[str, Any]) -> dict[str, Any]:
    extractor = _module_output(modules, "extractor")
    output = {
        "visual_expert_scores": extractor.get("visual_expert_scores") or _module_output(modules, "visual_expert"),
        "mllm_visual_authenticity_analysis": extractor.get("mllm_visual_authenticity_analysis"),
    }
    if "hierarchical_damage_graph" in extractor:
        output["hierarchical_damage_graph"] = extractor.get("hierarchical_damage_graph")
    if extractor:
        output["extractor_output"] = extractor
    return output


def _verifier_step_output(modules: dict[str, Any]) -> dict[str, Any]:
    verifier = _module_output(modules, "verifier")
    if "claim_verification" in verifier:
        allowed = (
            "schema_version",
            "role",
            "input_evidence_refs",
            "input_review_text",
            "input_review_text_state",
            "claim_verification",
            "evidence_review_required",
            "evidence_review_instruction",
            "supplement_required",
            "recheck_requirements",
            "assessment_scores",
            "mllm_verifier_input_mode",
            "mllm_verifier_status",
            "mllm_verifier_error",
        )
        return {key: verifier[key] for key in allowed if key in verifier}
    return {}


def _supplement_step_output(modules: dict[str, Any]) -> dict[str, Any]:
    return _module_output(modules, "targeted_supplement")


def _verifier_update_step_output(modules: dict[str, Any]) -> dict[str, Any]:
    return _module_output(modules, "verifier_update")


def _decider_step_output(report: dict[str, Any], modules: dict[str, Any]) -> dict[str, Any]:
    final = report.get("final_report")
    if isinstance(final, dict) and final:
        return final
    return _module_output(modules, "final_decider")


def _evidence_collection_stage_output(modules: dict[str, Any]) -> dict[str, Any]:
    if not any(
        name in modules
        for name in ("visual_expert", "extractor", "mllm_authenticity", "authenticity_evidence")
    ):
        return {}
    return {
        "extractor": _extractor_step_output(modules),
        "authenticity_evidence": _module_output(modules, "authenticity_evidence"),
    }


def _claim_verification_stage_output(modules: dict[str, Any]) -> dict[str, Any]:
    if "verifier" not in modules:
        return {}
    return {
        "verifier": _verifier_step_output(modules),
    }


def _recheck_and_update_stage_output(modules: dict[str, Any]) -> dict[str, Any]:
    if not any(name in modules for name in ("targeted_supplement", "verifier_update")):
        return {}
    return {
        "targeted_supplement": _supplement_step_output(modules),
        "verifier_update": _verifier_update_step_output(modules),
    }


def _refundauditor_step_output(step_dir: str, report: dict[str, Any], modules: dict[str, Any]) -> dict[str, Any]:
    if step_dir == "01_extractor_initial":
        return _extractor_step_output(modules)
    if step_dir == "02_verifier_verification":
        return _verifier_step_output(modules)
    if step_dir == "03_extractor_supplement":
        return _supplement_step_output(modules)
    if step_dir == "04_verifier_update":
        return _verifier_update_step_output(modules)
    if step_dir == "05_decider_final":
        return _decider_step_output(report, modules)
    return {}


def _refundauditor_stage_output(step_dir: str, report: dict[str, Any], modules: dict[str, Any]) -> dict[str, Any]:
    if step_dir == "01_evidence_collection":
        return _evidence_collection_stage_output(modules)
    if step_dir == "02_claim_verification":
        return _claim_verification_stage_output(modules)
    if step_dir == "03_recheck_and_claim_update":
        return _recheck_and_update_stage_output(modules)
    if step_dir == "04_final_decision":
        return _decider_step_output(report, modules)
    return {}


def _is_refundauditor_report(modules: dict[str, Any]) -> bool:
    return any(
        module_name in modules
        for module_name in (
            "extractor",
            "verifier",
            "verifier_update",
            "targeted_supplement",
            "final_decider",
            "authenticity_evidence",
        )
    )


def build_refundauditor_step_reports(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    modules = report.get("modules") if isinstance(report.get("modules"), dict) else {}
    if not _is_refundauditor_report(modules):
        return {}
    case = report.get("case") if isinstance(report.get("case"), dict) else {}
    model = report.get("model") if isinstance(report.get("model"), dict) else {}
    step_reports: dict[str, dict[str, Any]] = {}
    total_steps = len(REFUNDAUDITOR_STEP_MODULES)
    for index, (step_dir, description, module_names) in enumerate(REFUNDAUDITOR_STEP_MODULES, start=1):
        step_modules = {
            module_name: modules[module_name]
            for module_name in module_names
            if isinstance(modules.get(module_name), dict)
        }
        step_reports[step_dir] = {
            "case": case,
            "model": model,
            "step": {
                "index": index,
                "total": total_steps,
                "directory": step_dir,
                "description": description,
                "module_names": list(module_names),
            },
            "modules": step_modules,
            "output": _refundauditor_step_output(step_dir, report, modules),
            "evidence_ledger": _module_evidence(modules, module_names),
            "api_usage": report.get("api_usage") if isinstance(report.get("api_usage"), dict) else {},
        }
    return step_reports


def build_refundauditor_stage_reports(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    modules = report.get("modules") if isinstance(report.get("modules"), dict) else {}
    if not _is_refundauditor_report(modules):
        return {}
    case = report.get("case") if isinstance(report.get("case"), dict) else {}
    model = report.get("model") if isinstance(report.get("model"), dict) else {}
    step_reports: dict[str, dict[str, Any]] = {}
    total_steps = len(REFUNDAUDITOR_STAGE_MODULES)
    for index, (step_dir, description, module_names) in enumerate(REFUNDAUDITOR_STAGE_MODULES, start=1):
        step_modules = {
            module_name: modules[module_name]
            for module_name in module_names
            if isinstance(modules.get(module_name), dict)
        }
        step_reports[step_dir] = {
            "case": case,
            "model": model,
            "stage_group": STAGE_OUTPUTS_DIR,
            "step": {
                "index": index,
                "total": total_steps,
                "directory": step_dir,
                "description": description,
                "module_names": list(module_names),
            },
            "modules": step_modules,
            "output": _refundauditor_stage_output(step_dir, report, modules),
            "evidence_ledger": _module_evidence(modules, module_names),
            "api_usage": report.get("api_usage") if isinstance(report.get("api_usage"), dict) else {},
        }
    return step_reports


def write_refundauditor_step_outputs(
    output_dir: Path,
    bucket_dir: str,
    model_name: str,
    case_file: str,
    report: dict[str, Any],
) -> None:
    for step_dir, step_report in build_refundauditor_step_reports(report).items():
        atomic_write_json(output_dir / bucket_dir / model_directory(model_name) / step_dir / case_file, step_report)


def write_refundauditor_stage_outputs(
    output_dir: Path,
    bucket_dir: str,
    model_name: str,
    case_file: str,
    report: dict[str, Any],
) -> None:
    for step_dir, step_report in build_refundauditor_stage_reports(report).items():
        atomic_write_json(output_dir / bucket_dir / model_directory(model_name) / STAGE_OUTPUTS_DIR / step_dir / case_file, step_report)


def _relative_path(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root)).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def _module_output_payload(module_result: Any) -> dict[str, Any]:
    if not isinstance(module_result, dict):
        return {}
    output = module_result.get("output")
    return output if isinstance(output, dict) else {}


def build_module_output_index(
    output_dir: Path,
    bucket_dir: str,
    model_name: str,
    case_file: str,
    report: dict[str, Any],
) -> dict[str, Any]:
    modules = report.get("modules") if isinstance(report.get("modules"), dict) else {}
    case = report.get("case") if isinstance(report.get("case"), dict) else {}
    model = report.get("model") if isinstance(report.get("model"), dict) else {}
    base_dir = output_dir / bucket_dir / model_directory(model_name)
    index: dict[str, Any] = {
        "case": case,
        "model": model,
        "case_file": case_file,
        "module_outputs_dir": _relative_path(base_dir / MODULE_OUTPUTS_DIR, output_dir),
        "module_results_dir": _relative_path(base_dir / MODULE_RESULTS_DIR, output_dir),
        "modules": {},
    }
    for module_name, module_result in modules.items():
        if not isinstance(module_result, dict):
            continue
        module_result_path = base_dir / MODULE_RESULTS_DIR / str(module_name) / case_file
        module_output_path = base_dir / MODULE_OUTPUTS_DIR / str(module_name) / case_file
        index["modules"][str(module_name)] = {
            "status": module_result.get("status"),
            "module_result_path": _relative_path(module_result_path, output_dir),
            "module_output_path": _relative_path(module_output_path, output_dir),
        }
    return index


def write_refundauditor_module_outputs(
    output_dir: Path,
    bucket_dir: str,
    model_name: str,
    case_file: str,
    report: dict[str, Any],
) -> None:
    modules = report.get("modules") if isinstance(report.get("modules"), dict) else {}
    base_dir = output_dir / bucket_dir / model_directory(model_name)
    for module_name, module_result in modules.items():
        if not isinstance(module_result, dict):
            continue
        module_name = str(module_name)
        atomic_write_json(base_dir / MODULE_RESULTS_DIR / module_name / case_file, module_result)
        atomic_write_json(base_dir / MODULE_OUTPUTS_DIR / module_name / case_file, _module_output_payload(module_result))
    atomic_write_json(
        base_dir / MODULE_OUTPUT_INDEX_DIR / case_file,
        build_module_output_index(output_dir, bucket_dir, model_name, case_file, report),
    )


class AuditStore:
    def __init__(self, output_dir: Path, models: list[ModelSpec], cases: list[AuditCase], *,
                 expected_signatures: dict | None = None, agent_framework: str | None = None,
                 plan_only: bool = False, ignore_existing: bool = False) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.models = {m.name: m for m in models}
        self.cases = cases
        self.expected_signatures = expected_signatures
        self.agent_framework = agent_framework
        self.plan_only = plan_only
        self.ignore_existing = ignore_existing
        self._written = set()
        self._lock = threading.Lock()
        seen_paths: set[Path] = set()
        for case in cases:
            for model in models:
                path = self.report_path(case, model)
                if path in seen_paths:
                    raise ValueError(f'Duplicate report path for case {case.case_id}: {path}')
                seen_paths.add(path)

    def report_path(self, case: AuditCase, model: ModelSpec) -> Path:
        return self.output_dir / safe_name(case.bucket) / model_directory(model.name) / "cases" / f"{safe_name(case.case_id)}.json"

    def is_done(self, case: AuditCase, model: ModelSpec, *, agent_framework: str | None = None, run_signature: str | None = None) -> bool:
        if self.plan_only or (self.ignore_existing and (case.case_id, model.name) not in self._written):
            return False
        if self.expected_signatures is not None:
            run_signature = self.expected_signatures.get((case.case_id, model.name), "")
        agent_framework = agent_framework or self.agent_framework
        path = self.report_path(case, model)
        if not path.exists():
            return False
        try:
            import json
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return False
        if not isinstance(data, dict):
            return False
        if run_signature is not None and data.get("run_signature") != run_signature:
            return False
        if agent_framework is not None and data.get("agent_framework") != agent_framework:
            return False
        return _report_status(data) == "ok" and not data.get("degraded")

    def write_report(self, case: AuditCase, model: ModelSpec, report: dict[str, Any]) -> None:
        path = self.report_path(case, model)
        bucket_dir = safe_name(case.bucket)
        case_file = f"{safe_name(case.case_id)}.json"
        stored_report = externalize_mllm_raw_responses(
            self.output_dir,
            bucket_dir,
            model.name,
            case_file,
            report,
        )
        atomic_write_json(path, stored_report)
        write_refundauditor_module_outputs(
            self.output_dir,
            bucket_dir,
            model.name,
            case_file,
            stored_report,
        )
        write_refundauditor_step_outputs(
            self.output_dir,
            bucket_dir,
            model.name,
            case_file,
            stored_report,
        )
        write_refundauditor_stage_outputs(
            self.output_dir,
            bucket_dir,
            model.name,
            case_file,
            stored_report,
        )
        with self._lock:
            self._written.add((case.case_id, model.name))

    def flush_summary(self) -> Path:
        rows = []
        usage_by_model: dict[str, list[dict[str, Any]]] = {model_name: [] for model_name in self.models}
        for case in self.cases:
            row = {
                "case_id": case.case_id,
                "key": case.key,
                "bucket": case.bucket,
                "category": case.category,
                "label": case.label,
                "generator": case.generator,
                "review_id": case.review_id,
                "num_images": case.num_images,
                "image_rels": [image.rel for image in case.images],
                "mode": case.mode,
                "case_granularity": case.case_granularity,
                "review_text_state": case.review_text_state,
                "image_group_state": case.image_group_state,
                "verdicts": {},
            }
            for model in self.models.values():
                path = self.report_path(case, model)
                if self.plan_only or (self.ignore_existing and (case.case_id, model.name) not in self._written):
                    row["verdicts"][model.name] = {"status": "missing"}
                    continue
                if not path.exists():
                    row["verdicts"][model.name] = {"status": "missing"}
                    continue
                try:
                    import json
                    report = json.loads(path.read_text(encoding="utf-8"))
                except Exception as exc:
                    row["verdicts"][model.name] = {"status": "error", "error": str(exc)}
                    continue
                if not isinstance(report, dict):
                    row["verdicts"][model.name] = {"status": "error", "error": "Report must be an object"}
                    continue
                expected = (self.expected_signatures.get((case.case_id, model.name), "")
                            if self.expected_signatures is not None else None)
                if ((expected is not None and report.get("run_signature") != expected) or
                        (self.agent_framework and report.get("agent_framework") != self.agent_framework)):
                    row["verdicts"][model.name] = {"status": "stale", "error": "Report belongs to another execution configuration"}
                    continue
                final = report.get("final_report") if isinstance(report.get("final_report"), dict) else {}
                api_requests = _api_usage_requests(report)
                usage_by_model.setdefault(model.name, []).extend(api_requests)
                row["verdicts"][model.name] = {
                    "status": _report_status(report),
                    "run_signature": report.get("run_signature"),
                    "agent_framework": report.get("agent_framework"),
                    "error": report.get("error"),
                    "stage_errors": report.get("stage_errors", []),
                    "degraded": report.get("degraded", False),
                    "pipeline_route": report.get("pipeline_route"),
                    "mllm_decision": final.get("mllm_decision"),
                    "confidence": final.get("confidence"),
                    "reason": final.get("reason"),
                    "risk_summary": final.get("risk_summary", {}),
                    "latency_ms": report.get("latency_ms"),
                    "api_usage": _api_usage_summary(report),
                }
            rows.append(row)
        path = self.output_dir / "summary.json"
        payload = {
            "generated_at": now_iso(),
            "num_cases": len(self.cases),
            "num_images": sum(case.num_images for case in self.cases),
            "models": sorted(self.models),
            "buckets": sorted({case.bucket for case in self.cases}),
            "api_usage": {
                "models": {
                    model_name: summarize_api_usage(records)
                    for model_name, records in sorted(usage_by_model.items())
                }
            },
            "rows": rows,
        }
        with self._lock:
            atomic_write_json(path, payload)
        return path
