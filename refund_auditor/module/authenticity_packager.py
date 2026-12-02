from __future__ import annotations

from pathlib import Path

from ..pipeline.scores import parse_score as _score
from ..pipeline.model_client import JsonModelClient
from ..pipeline.types import AuditCase, ModuleResult, PipelineContext
from .base import AuditModule, evidence







def _text(value) -> str:
    return value.strip() if isinstance(value, str) and value.strip() else ""


def _normalize_key(value: str | Path | None) -> str | None:
    if value is None:
        return None
    text = str(value).replace("\\", "/").strip().lower()
    return text or None


class _ImageItemLookup:
    def __init__(self, items: list[dict]) -> None:
        self.by_image_id: dict[str, dict] = {}
        self.by_rel: dict[str, dict] = {}
        self.by_path: dict[str, dict] = {}
        for item in items:
            if not isinstance(item, dict):
                continue
            image_id = item.get("image_id")
            if isinstance(image_id, str) and image_id:
                self.by_image_id[image_id] = item
            for key_name in ("rel", "rel_path"):
                key = _normalize_key(item.get(key_name))
                if key:
                    self.by_rel[key] = item
            for key_name in ("path", "source_path"):
                key = _normalize_key(item.get(key_name))
                if key:
                    self.by_path[key] = item

    def get(self, image) -> dict | None:
        item = self.by_image_id.get(image.image_id)
        if item is not None:
            return item

        rel_key = _normalize_key(getattr(image, "rel", None))
        if rel_key:
            item = self.by_rel.get(rel_key)
            if item is not None:
                return item
            suffix = f"/{rel_key}"
            suffix_matches = [
                item
                for cached_rel, item in self.by_rel.items()
                if cached_rel.endswith(suffix)
            ]
            if len(suffix_matches) == 1:
                return suffix_matches[0]

        path = getattr(image, "path", None)
        path_keys = [_normalize_key(path)]
        if path is not None:
            try:
                path_keys.append(_normalize_key(Path(path).expanduser().resolve()))
            except OSError:
                pass
        for path_key in path_keys:
            if path_key:
                item = self.by_path.get(path_key)
                if item is not None:
                    return item
        return None


class AuthenticityEvidencePackager(AuditModule):
    name = "authenticity_evidence"

    def run(self, case: AuditCase, context: PipelineContext, client: JsonModelClient) -> ModuleResult:
        def work() -> ModuleResult:
            visual = context.results.get("visual_expert")
            mllm = context.results.get("mllm_authenticity")
            visual_items = (visual.output.get("per_image") if visual else None) or []
            mllm_items = (mllm.output.get("per_image") if mllm else None) or []
            visual_lookup = _ImageItemLookup(visual_items)
            mllm_by_id = {item.get("image_id"): item for item in mllm_items if isinstance(item, dict)}
            per_image = []
            ev = []
            for image in case.images:
                expert = visual_lookup.get(image)
                mllm_item = mllm_by_id.get(image.image_id)
                expert_score = _score(expert.get("risk_score")) if expert else None
                mllm_score = _score(mllm_item.get("risk_score")) if mllm_item else None
                if mllm_item:
                    mllm_reasoning = _text(mllm_item.get("reasoning"))
                else:
                    mllm_reasoning = ""
                available_scores = [
                    score
                    for score in [expert_score, mllm_score]
                    if score is not None
                ]
                if available_scores:
                    strength = max(available_scores)
                    supports_ai_risk = None
                else:
                    supports_ai_risk = None
                    strength = None
                item = {
                    "image_id": image.image_id,
                    "visual_expert_risk_score": expert_score,
                    "mllm_authenticity_risk_score": mllm_score,
                    "mllm_reasoning": mllm_reasoning,
                }
                per_image.append(item)
                ev.append(evidence(
                    case=case,
                    source_module=self.name,
                    axis="image_authenticity",
                    value=item,
                    strength=strength,
                    image_id=image.image_id,
                    supports_risk=supports_ai_risk,
                    raw_field="per_image[]",
                ))
            return ModuleResult(module=self.name, status="ok", output={"per_image": per_image}, evidence=ev)

        return self._timed(work)
