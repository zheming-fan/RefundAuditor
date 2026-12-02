import hashlib
import json
from dataclasses import asdict
from pathlib import Path


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_signatures(cases, models, args) -> dict[tuple[str, str], str]:
    package = Path(__file__).resolve().parents[1]
    source = {str(p.relative_to(package)): file_digest(p)
              for p in sorted(package.rglob("*.py"))}
    options = {key: getattr(args, key) for key in (
        "dry_run", "with_review", "expert_endpoint", "expert_timeout",
        "request_timeout", "stream", "thinking", "image_max_side",
        "image_jpeg_quality", "max_output_tokens",
        "temperature", "top_p", "max_recheck_rounds", "max_questions_per_round",
        "expert_identity",
    )}
    signatures = {}
    for case in cases:
        images = []
        for image in case.images:
            try:
                images.append(file_digest(image.path))
            except OSError as exc:
                images.append({'unavailable': str(exc)})
        for model in models:
            payload = {"source": source, "options": options, "model": asdict(model),
                       "case": case.to_json(), "image_sha256": images}
            encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
            signatures[(case.case_id, model.name)] = hashlib.sha256(encoded).hexdigest()
    return signatures
