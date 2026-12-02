from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class AuditImage:
    image_id: str
    path: Path
    rel: str

    def to_json(self) -> dict[str, Any]:
        return {
            "image_id": self.image_id,
            "path": str(self.path),
            "rel": self.rel,
        }


@dataclass
class AuditCase:
    case_id: str
    key: str
    bucket: str
    category: str | None
    label: str | None
    generator: str | None
    review_id: str | None
    review_texts: list[str | None]
    images: list[AuditImage]
    mode: str
    case_granularity: str
    review_text_state: str
    image_group_state: str
    enabled_modules: list[str] = field(default_factory=list)
    expected_outputs: dict[str, bool] = field(default_factory=dict)

    @property
    def num_images(self) -> int:
        return len(self.images)

    @property
    def display_name(self) -> str:
        if self.review_id:
            return f"{self.review_id} ({self.num_images} imgs)"
        return self.images[0].rel if self.images else self.case_id

    def merged_review_text(self) -> str | None:
        """Share all distinct comments across the case in first-seen order."""
        comments = dict.fromkeys(
            text.strip() for text in self.review_texts
            if isinstance(text, str) and text.strip()
        )
        return " ".join(comments) or None

    def to_json(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "key": self.key,
            "bucket": self.bucket,
            "category": self.category,
            "label": self.label,
            "generator": self.generator,
            "review_id": self.review_id,
            "review_texts": self.review_texts,
            "images": [img.to_json() for img in self.images],
            "mode": self.mode,
            "case_granularity": self.case_granularity,
            "review_text_state": self.review_text_state,
            "image_group_state": self.image_group_state,
            "enabled_modules": self.enabled_modules,
            "expected_outputs": self.expected_outputs,
        }


@dataclass
class ModuleResult:
    module: str
    status: str
    output: dict[str, Any] = field(default_factory=dict)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    failure_state: str | None = None
    error: str | None = None
    latency_ms: int = 0

    def to_json(self) -> dict[str, Any]:
        return {
            "module": self.module,
            "status": self.status,
            "output": self.output,
            "evidence": self.evidence,
            "failure_state": self.failure_state,
            "error": self.error,
            "latency_ms": self.latency_ms,
        }


@dataclass
class ModelSpec:
    name: str
    provider: str
    model_id: str
    key_env: str
    endpoint: str | None = None


@dataclass
class PipelineContext:
    model: ModelSpec
    results: dict[str, ModuleResult] = field(default_factory=dict)
    evidence_ledger: list[dict[str, Any]] = field(default_factory=list)
    api_usage: list[dict[str, Any]] = field(default_factory=list)

    def add_result(self, result: ModuleResult) -> None:
        self.results[result.module] = result
        self.evidence_ledger.extend(result.evidence)
