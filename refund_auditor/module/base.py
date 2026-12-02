from __future__ import annotations

import time
from abc import ABC, abstractmethod

from ..pipeline.model_client import JsonModelClient
from ..pipeline.types import AuditCase, ModuleResult, PipelineContext


class AuditModule(ABC):
    name: str

    @abstractmethod
    def run(self, case: AuditCase, context: PipelineContext, client: JsonModelClient) -> ModuleResult:
        raise NotImplementedError

    def _timed(self, fn):
        start = time.time()
        try:
            result = fn()
            result.latency_ms = int((time.time() - start) * 1000)
            return result
        except Exception as exc:
            return ModuleResult(
                module=self.name,
                status="error",
                failure_state=type(exc).__name__,
                error=str(exc),
                latency_ms=int((time.time() - start) * 1000),
            )


def evidence(
    *,
    case: AuditCase,
    source_module: str,
    axis: str,
    value,
    strength: float | None = None,
    image_id: str | None = None,
    claim_id: str | None = None,
    supports_risk: bool | None = None,
    failure_state: str | None = None,
    raw_field: str | None = None,
) -> dict:
    return {
        "case_id": case.case_id,
        "image_id": image_id,
        "claim_id": claim_id,
        "source_module": source_module,
        "axis": axis,
        "value": value,
        "evidence_strength": strength,
        "supports_risk": supports_risk,
        "failure_state": failure_state,
        "raw_reference": {
            "module_output": source_module,
            "field": raw_field,
        },
    }
