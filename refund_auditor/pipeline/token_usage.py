from __future__ import annotations

from typing import Any


def safe_int(value: Any) -> int | None:
    try:
        if value is None:
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def token_value(raw_usage: dict[str, Any] | None, *keys: str) -> int | None:
    if not isinstance(raw_usage, dict):
        return None
    for key in keys:
        value = safe_int(raw_usage.get(key))
        if value is not None:
            return value
    return None


def normalize_token_usage(raw_usage: Any) -> dict[str, Any]:
    raw = raw_usage if isinstance(raw_usage, dict) else {}
    input_tokens = token_value(
        raw,
        "prompt_tokens",
        "input_tokens",
        "promptTokenCount",
        "inputTokenCount",
    )
    output_tokens = token_value(
        raw,
        "completion_tokens",
        "output_tokens",
        "candidatesTokenCount",
        "outputTokenCount",
        "response_tokens",
    )
    total_tokens = token_value(
        raw,
        "total_tokens",
        "totalTokenCount",
    )
    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "raw_usage": raw or None,
    }


def summarize_api_usage(records: list[dict[str, Any]] | None) -> dict[str, Any]:
    rows = [item for item in (records or []) if isinstance(item, dict)]
    status_counts: dict[str, int] = {}
    for item in rows:
        status = str(item.get("status") or "unknown")
        status_counts[status] = status_counts.get(status, 0) + 1

    def values(key: str) -> list[int]:
        found: list[int] = []
        for item in rows:
            value = safe_int(item.get(key))
            if value is not None:
                found.append(value)
        return found

    def aggregate(key: str) -> dict[str, Any]:
        vals = values(key)
        return {
            f"{key}_known_count": len(vals),
            f"{key}_total": sum(vals) if vals else None,
            f"{key}_avg": (sum(vals) / len(vals)) if vals else None,
        }

    summary: dict[str, Any] = {
        "request_count": len(rows),
        "status_counts": dict(sorted(status_counts.items())),
    }
    for key in ("input_tokens", "output_tokens", "total_tokens"):
        summary.update(aggregate(key))
    return summary
