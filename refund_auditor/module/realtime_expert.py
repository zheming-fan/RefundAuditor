from __future__ import annotations

import base64
import hashlib
import json
import math
import mimetypes
import os
from pathlib import Path
from typing import Protocol, Sequence
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen

from .base import AuditModule, evidence
from ..pipeline.types import ModuleResult

DEFAULT_EXPERT_ENDPOINT = "http://127.0.0.1:8000/predict"

class AIGIExpert(Protocol):
    def predict(self, paths: Sequence[Path]) -> Sequence[float]: ...


class MockAIGIExpert:
    def predict(self, paths: Sequence[Path]) -> Sequence[float]:
        return [0.0] * len(paths)


class OnlineAIGIExpert:
    def __init__(self, endpoint: str = DEFAULT_EXPERT_ENDPOINT, api_key_env: str = "AIGI_API_KEY", timeout: float = 120):
        if not endpoint.startswith(("https://", "http://")):
            raise ValueError("Expert endpoint must be an HTTP(S) URL")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Expert timeout must be finite and positive")
        self.endpoint = endpoint
        self.api_key_env = api_key_env
        self.timeout = timeout

    def describe(self):
        parsed = urlsplit(self.endpoint)
        health_path = parsed.path.rstrip("/").rpartition("/")[0] + "/health"
        health_url = urlunsplit((parsed.scheme, parsed.netloc, health_path, parsed.query, ""))
        headers = {"Accept": "application/json"}
        key = os.environ.get(self.api_key_env) if self.api_key_env else None
        if key:
            headers["Authorization"] = f"Bearer {key}"
        try:
            with urlopen(Request(health_url, headers=headers, method="GET"), timeout=self.timeout) as response:
                payload = json.loads(response.read())
            if not isinstance(payload, dict) or payload.get("status") != "ok":
                raise ValueError("health response does not report status=ok")
            mode, identity, digest = payload.get("mode"), payload.get("identity"), payload.get("identity_sha256")
            if mode != "model_inference" or not isinstance(identity, dict):
                raise ValueError("missing supported expert mode or identity")
            if identity.get("mode") != mode or type(identity.get("schema_version")) is not int or identity["schema_version"] != 1:
                raise ValueError("unsupported or inconsistent expert identity schema")
            if not isinstance(identity.get("checkpoint"), dict) or not identity["checkpoint"].get("sha256"):
                raise ValueError("model identity lacks checkpoint content hash")
            if not isinstance(identity.get("backbone_files"), list) or not identity["backbone_files"] or not isinstance(identity.get("preprocessing"), dict):
                raise ValueError("model identity lacks backbone files or preprocessing")
            encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"),
                                 ensure_ascii=False, allow_nan=False).encode("utf-8")
            actual = hashlib.sha256(encoded).hexdigest()
            if not isinstance(digest, str) or digest != actual:
                raise ValueError("expert identity hash does not match its content")
            return {"mode": mode, "identity_sha256": digest, "identity": json.loads(encoded)}
        except (OSError, ValueError, TypeError) as exc:
            raise ValueError("Unable to verify expert identity via /health. Start or upgrade the official "
                             f"expert service with content identity support: {exc}") from exc

    def predict(self, paths: Sequence[Path]) -> Sequence[float]:
        images = []
        for index, path in enumerate(paths):
            path = Path(path)
            mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            images.append({"image_id": str(index), "image": f"data:{mime};base64,{encoded}"})
        headers = {"Content-Type": "application/json"}
        key = os.environ.get(self.api_key_env) if self.api_key_env else None
        if key:
            headers["Authorization"] = f"Bearer {key}"
        request = Request(self.endpoint, data=json.dumps({"images": images}).encode("utf-8"),
                          headers=headers, method="POST")
        with urlopen(request, timeout=self.timeout) as response:
            payload = json.loads(response.read())
        rows = payload.get("per_image") if isinstance(payload, dict) else None
        if not isinstance(rows, list) or len(rows) != len(images):
            raise ValueError("Expert response must contain one per_image result per input")
        by_id = {}
        for row in rows:
            if not isinstance(row, dict) or row.get("image_id") not in {i["image_id"] for i in images}:
                raise ValueError("Expert returned an unknown image_id")
            image_id = row["image_id"]
            if image_id in by_id:
                raise ValueError("Expert returned a duplicate image_id")
            value = row.get("risk_score")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("Expert risk_score must be numeric")
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Expert risk_score must be finite and in [0, 1]")
            by_id[image_id] = float(value)
        return [by_id[item["image_id"]] for item in images]


class RealtimeVisualExpert(AuditModule):
    name = "visual_expert"

    def __init__(self, detector):
        self.detector = detector

    def run(self, case, context, client):
        def work():
            scores = self.detector.predict([image.path for image in case.images])
            if len(scores) != len(case.images):
                raise ValueError("Expert returned the wrong number of scores")
            per_image, ledger = [], []
            for image, score in zip(case.images, scores):
                score = float(score)
                if not math.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError("Expert returned a nonfinite or out-of-range score")
                per_image.append({"image_id": image.image_id, "risk_score": score})
                ledger.append(evidence(
                    case=case, source_module=self.name, axis="image_authenticity",
                    value=score, strength=score, image_id=image.image_id,
                    supports_risk=None, raw_field="per_image[].risk_score",
                ))
            return ModuleResult(module=self.name, status="ok",
                                output={"per_image": per_image}, evidence=ledger)
        return self._timed(work)
