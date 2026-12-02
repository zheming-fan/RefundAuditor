from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

from .types import AuditCase, AuditImage
from .util import read_json


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}


@dataclass
class ImageInfo:
    path: Path
    source_root: Path
    rel_to_root: str
    label: str | None
    bucket: str
    generator: str | None
    rel_to_bucket: str


def parse_input_arg(raw: str) -> tuple[str | None, Path]:
    if "=" in raw:
        label, path_text = raw.split("=", 1)
        label = label.strip() or None
    else:
        label = None
        path_text = raw
    path = Path(path_text).expanduser().resolve()
    if not path.exists():
        raise argparse.ArgumentTypeError(f"input path does not exist: {path}")
    return label, path


def mode_name(review_mode: bool, with_review: bool) -> str:
    if review_mode:
        prefix = "MultiImage"
    else:
        prefix = "SingleImage"
    suffix = "withReview" if with_review else "NoReview"
    return f"{prefix}-{suffix}"


def _category_from_root(root: Path, label: str | None) -> str | None:
    if label in {"Negative", "DeepFake"}:
        return root.parent.name
    return root.name if root.is_dir() else root.parent.name


def _bucket(label: str | None, rel_to_root: str) -> tuple[str, str | None, str]:
    parts = Path(rel_to_root).parts
    if label == "DeepFake" and len(parts) >= 2:
        generator = parts[0]
        return f"DeepFake/{generator}", generator, str(Path(*parts[1:]))
    if label:
        return label, None, rel_to_root
    return "unlabeled", None, rel_to_root


def collect_images(inputs: list[tuple[str | None, Path]]) -> list[ImageInfo]:
    images: list[ImageInfo] = []
    seen: set[Path] = set()
    for label, root in inputs:
        candidates = [root] if root.is_file() else sorted(root.rglob("*"))
        for path in candidates:
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
                continue
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            if root.is_file():
                rel_to_root = path.name
                source_root = path.parent
            else:
                rel_to_root = str(path.relative_to(root))
                source_root = root
            bucket, generator, rel_to_bucket = _bucket(label, rel_to_root)
            images.append(ImageInfo(
                path=resolved,
                source_root=source_root,
                rel_to_root=rel_to_root,
                label=label,
                bucket=bucket,
                generator=generator,
                rel_to_bucket=rel_to_bucket,
            ))
    return images


def _review_number(review_id: str | None, fallback: str) -> str | None:
    source = review_id or fallback
    match = re.search(r"(\d+)$", source or "")
    return match.group(1) if match else None


def _review_text_from_negative(image_path: Path, review_id: str | None) -> str | None:
    number = _review_number(review_id, image_path.parent.name)
    if not number:
        return None
    meta = image_path.parent / f"MetaReview_{number}.json"
    data = read_json(meta)
    if not isinstance(data, dict):
        return None
    title = str(data.get("title") or "").strip()
    body = str(data.get("text") or data.get("content") or "").strip()
    parts = [part for part in (title, body) if part]
    return ". ".join(parts) if parts else None


def _review_texts_from_deepfake(items: list[ImageInfo], review_id: str | None) -> list[str | None]:
    if not items:
        return []
    number = _review_number(review_id, items[0].path.parent.name)
    if not number:
        return [None] * len(items)
    meta = items[0].source_root / "Metadata" / f"Edit_{number}.json"
    data = read_json(meta)
    if not isinstance(data, dict):
        return [None] * len(items)
    mapping: dict[str, str] = {}
    for row in data.get("per_image", []):
        if not isinstance(row, dict):
            continue
        name = row.get("image")
        comment = row.get("reviewer_comment")
        if isinstance(name, str) and isinstance(comment, str) and comment.strip():
            mapping[name] = comment.strip()
    return [mapping.get(item.path.name) for item in items]


def load_review_texts(label: str | None, items: list[ImageInfo], review_id: str | None) -> list[str | None]:
    if not items:
        return []
    if label == "Negative":
        text = _review_text_from_negative(items[0].path, review_id)
        return [text] * len(items)
    if label == "DeepFake" or (label or "").startswith("DeepFake"):
        return _review_texts_from_deepfake(items, review_id)
    return [None] * len(items)


def _case_id(category: str | None, bucket: str, review_id: str | None, rel: str) -> str:
    prefix = category or "unknown_category"
    if review_id:
        return f"{prefix}/{bucket}/{review_id}"
    return f"{prefix}/{bucket}/{rel}"


def _states(with_review: bool, review_texts: list[str | None], num_images: int, review_mode: bool) -> tuple[str, str]:
    if with_review:
        review_state = "matched" if any(review_texts) else "missing"
    else:
        review_state = "none"
    if not review_mode:
        image_state = "single"
    elif num_images >= 2:
        image_state = "multi_valid"
    else:
        image_state = "multi_too_few"
    return review_state, image_state


def _enabled_modules() -> list[str]:
    modules = ["visual_expert"]
    modules.extend([
        "extractor",
        "mllm_authenticity",
        "authenticity_evidence",
        "verifier",
        "targeted_supplement",
        "verifier_update",
        "final_decider",
    ])
    return modules


def build_cases(
    inputs: list[tuple[str | None, Path]],
    *,
    review_mode: bool,
    with_review: bool,
) -> list[AuditCase]:
    images = collect_images(inputs)
    mode = mode_name(review_mode, with_review)
    cases: list[AuditCase] = []

    if not review_mode:
        for idx, item in enumerate(images, start=1):
            review_texts = load_review_texts(item.label, [item], None) if with_review else [None]
            review_state, image_state = _states(with_review, review_texts, 1, review_mode)
            category = _category_from_root(item.source_root, item.label)
            image = AuditImage(f"img_{idx:06d}", item.path, item.rel_to_bucket)
            case_id = _case_id(category, item.bucket, None, item.rel_to_bucket)
            cases.append(AuditCase(
                case_id=case_id,
                key=str(item.path),
                bucket=item.bucket,
                category=category,
                label=item.label,
                generator=item.generator,
                review_id=None,
                review_texts=review_texts,
                images=[image],
                mode=mode,
                case_granularity="image",
                review_text_state=review_state,
                image_group_state=image_state,
                enabled_modules=_enabled_modules(
                ),
                expected_outputs={
                    "needs_extractor": True,
                    "needs_verifier": True,
                    "needs_recheck_update": True,
                    "needs_final_decision": True,
                },
            ))
        return cases

    grouped: dict[tuple[str, str, str], list[ImageInfo]] = {}
    for item in images:
        parts = Path(item.rel_to_bucket).parts
        if len(parts) < 2:
            continue
        grouped.setdefault((str(item.source_root), item.bucket, parts[0]), []).append(item)

    image_counter = 0
    for (_source_root, bucket, review_id), items in sorted(grouped.items()):
        items = sorted(items, key=lambda x: str(x.path))
        review_texts = load_review_texts(items[0].label, items, review_id) if with_review else [None] * len(items)
        review_state, image_state = _states(with_review, review_texts, len(items), review_mode)
        category = _category_from_root(items[0].source_root, items[0].label)
        audit_images: list[AuditImage] = []
        for item in items:
            image_counter += 1
            audit_images.append(AuditImage(f"img_{image_counter:06d}", item.path, item.rel_to_bucket))
        case_id = _case_id(category, bucket, review_id, audit_images[0].rel)
        cases.append(AuditCase(
            case_id=case_id,
            key=str(items[0].path.parent),
            bucket=bucket,
            category=category,
            label=items[0].label,
            generator=items[0].generator,
            review_id=review_id,
            review_texts=review_texts,
            images=audit_images,
            mode=mode,
            case_granularity="review_group",
            review_text_state=review_state,
            image_group_state=image_state,
            enabled_modules=_enabled_modules(
            ),
            expected_outputs={
                "needs_extractor": True,
                "needs_verifier": True,
                "needs_recheck_update": True,
                "needs_final_decision": True,
            },
        ))
    return cases
