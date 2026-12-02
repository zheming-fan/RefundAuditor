import json
from pathlib import Path

from .case_builder import mode_name
from .types import AuditCase, AuditImage


def load_case_manifest(path, *, review_mode, with_review):
    path = Path(path).expanduser().resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("cases") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError("Case manifest must contain a nonempty cases array")
    cases, seen = [], set()
    expected_mode = mode_name(review_mode, with_review)
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each manifest case must be an object")
        case_id = row.get("case_id")
        if not isinstance(case_id, str) or not case_id.strip() or case_id in seen:
            raise ValueError("Manifest case_id must be nonempty and unique")
        seen.add(case_id)
        if row.get("mode") != expected_mode:
            raise ValueError(f"Case {case_id}: mode must match CLI setting {expected_mode}")
        if row.get("label") not in {None, "Negative", "DeepFake"}:
            raise ValueError(f"Case {case_id}: unsupported ground-truth label")
        reviews = row.get("review_texts", [])
        if not isinstance(reviews, list) or any(t is not None and not isinstance(t, str) for t in reviews):
            raise ValueError(f"Case {case_id}: review_texts must be strings or null")
        image_rows = row.get("images")
        if not isinstance(image_rows, list) or not image_rows:
            raise ValueError(f"Case {case_id}: images must be a nonempty array")
        images, image_ids, image_paths = [], set(), set()
        for image in image_rows:
            if not isinstance(image, dict):
                raise ValueError(f"Case {case_id}: invalid image record")
            image_id, raw_path = image.get("image_id"), image.get("path")
            if not isinstance(image_id, str) or not image_id or image_id in image_ids:
                raise ValueError(f"Case {case_id}: image_id must be nonempty and unique")
            if not isinstance(raw_path, str) or not raw_path:
                raise ValueError(f"Case {case_id}: image path is required")
            image_path = Path(raw_path).expanduser()
            image_path = (path.parent / image_path).resolve() if not image_path.is_absolute() else image_path.resolve()
            if not image_path.is_file() or image_path in image_paths:
                raise ValueError(f"Case {case_id}: image is absent or duplicated: {image_path}")
            image_ids.add(image_id)
            image_paths.add(image_path)
            images.append(AuditImage(image_id, image_path, str(image.get("rel") or image_path.name)))
        if (review_mode and len(images) < 2) or (not review_mode and len(images) != 1):
            raise ValueError(f"Case {case_id}: image count does not match {expected_mode}")
        cases.append(AuditCase(
            case_id=case_id, key=str(row.get("key") or case_id),
            bucket=str(row.get("bucket") or row.get("label") or "unlabeled"),
            category=row.get("category"), label=row.get("label"),
            generator=row.get("generator"), review_id=row.get("review_id"),
            review_texts=reviews if with_review else [], images=images, mode=expected_mode,
            case_granularity="review_group" if review_mode else "image",
            review_text_state=str(row.get("review_text_state") or "missing") if with_review else "none",
            image_group_state="multi_valid" if review_mode else "single",
        ))
    return cases
