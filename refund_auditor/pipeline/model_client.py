from __future__ import annotations

import base64
import io
import json
import mimetypes
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from .types import ModelSpec
from .token_usage import normalize_token_usage


class ModelClientError(RuntimeError):
    def __init__(self, message: str, *, api_usage: list[dict[str, Any]] | None = None) -> None:
        super().__init__(message)
        self.api_usage = api_usage or []


_STREAM_PRINT_LOCK = threading.Lock()
_RESIZE_WARNING_PRINTED = False
API_USAGE_KEY = "__api_usage__"


def _stream_print(text: str) -> None:
    with _STREAM_PRINT_LOCK:
        print(text, end="", file=sys.stdout, flush=True)


def _warn_resize_unavailable() -> None:
    global _RESIZE_WARNING_PRINTED
    if _RESIZE_WARNING_PRINTED:
        return
    _RESIZE_WARNING_PRINTED = True
    print(
        "[warn] --image-max-side was requested but Pillow is not installed; "
        "API-bound images will use original files. Install with: pip install Pillow",
        file=sys.stderr,
        flush=True,
    )


def extract_json(text: str) -> dict[str, Any]:
    text = (text or "").strip()
    if not text:
        raise ModelClientError("empty model response")
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    if fenced:
        return json.loads(fenced.group(1))
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        data = json.loads(text[start:end + 1])
        if isinstance(data, dict):
            return data
    raise ModelClientError("model response did not contain a JSON object")


def _api_usage_record(
    model: ModelSpec,
    *,
    attempt: int,
    stream_label: str | None,
    status: str,
    raw_usage: Any = None,
    raw_response_text: str | None = None,
    api_key_slot: int | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    record = {
        "request_label": stream_label or model.name,
        "attempt": attempt,
        "provider": model.provider,
        "model": model.name,
        "model_id": model.model_id,
        "status": status,
        **normalize_token_usage(raw_usage),
    }
    if error:
        record["error"] = error
    if raw_response_text is not None:
        record["raw_response_text"] = raw_response_text
    if api_key_slot is not None:
        record["api_key_slot"] = api_key_slot
    return record


def _attach_api_usage(data: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, Any]:
    if records:
        data = dict(data)
        data[API_USAGE_KEY] = records
    return data


def _raw_data_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{data}"


def _resized_jpeg_data_url(path: Path, *, max_side: int, jpeg_quality: int) -> str:
    try:
        from PIL import Image, ImageOps
    except ImportError:
        _warn_resize_unavailable()
        return _raw_data_url(path)

    try:
        with Image.open(path) as image:
            image = ImageOps.exif_transpose(image)
            image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            if image.mode in {"RGBA", "LA"}:
                background = Image.new("RGB", image.size, (255, 255, 255))
                background.paste(image, mask=image.getchannel("A"))
                image = background
            elif image.mode != "RGB":
                image = image.convert("RGB")
            buffer = io.BytesIO()
            image.save(
                buffer,
                format="JPEG",
                quality=max(1, min(100, int(jpeg_quality))),
                optimize=True,
            )
    except Exception:
        return _raw_data_url(path)
    data = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{data}"


def _data_url(path: Path, *, max_side: int | None = None, jpeg_quality: int = 85) -> str:
    if max_side is not None and max_side > 0:
        return _resized_jpeg_data_url(path, max_side=max_side, jpeg_quality=jpeg_quality)
    return _raw_data_url(path)


def _gemini_inline(path: Path, *, max_side: int | None = None, jpeg_quality: int = 85) -> dict[str, Any]:
    if max_side is not None and max_side > 0:
        data_url = _data_url(path, max_side=max_side, jpeg_quality=jpeg_quality)
        header, encoded = data_url.split(",", 1)
        mime = header.removeprefix("data:").split(";", 1)[0] or "image/jpeg"
        return {"inline_data": {"mime_type": mime, "data": encoded}}
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"inline_data": {"mime_type": mime, "data": data}}


def _default_content_parts(prompt: str, image_paths: list[Path]) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    parts.extend({"type": "image", "path": path} for path in image_paths)
    return parts


class JsonModelClient:
    def generate_json(
        self,
        model: ModelSpec,
        *,
        system: str,
        prompt: str,
        image_paths: list[Path] | None = None,
        content_parts: list[dict[str, Any]] | None = None,
        stream_label: str | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedError


class MockModelClient(JsonModelClient):
    def generate_json(
        self,
        model: ModelSpec,
        *,
        system: str,
        prompt: str,
        image_paths: list[Path] | None = None,
        content_parts: list[dict[str, Any]] | None = None,
        stream_label: str | None = None,
    ) -> dict[str, Any]:
        text_parts = [prompt]
        if content_parts:
            text_parts.extend(
                str(part.get("text"))
                for part in content_parts
                if isinstance(part, dict) and part.get("type") == "text" and part.get("text") is not None
            )
        searchable_prompt = "\n".join(text_parts)
        task = "generic"
        if "TASK:REFUNDAUDITOR_EXTRACTOR_SUPPLEMENT" in searchable_prompt:
            task = "refundauditor_supplement"
        elif "TASK:REFUNDAUDITOR_DECIDER" in searchable_prompt:
            task = "refundauditor_decider"
        elif "TASK:REFUNDAUDITOR_VERIFIER" in searchable_prompt:
            task = "refundauditor_verifier"
        elif "TASK:REFUNDAUDITOR_EXTRACTOR" in searchable_prompt:
            task = "refundauditor_extractor"
        if task == "refundauditor_decider":
            return {
                "mllm_decision": "approve",
                "confidence": 0.9,
                "reason": "Dry run Decider approves after reading the staged evidence.",
            }
        if task == "refundauditor_supplement":
            questions, _ = json.JSONDecoder().raw_decode(prompt.split("Recheck requirements:", 1)[1].lstrip())
            return {
                "answers": ["Dry run: no evidence recheck performed." for _ in questions]
            }
        if task == "refundauditor_verifier":
            axes = json.loads(prompt.split("Inputs:", 1)[1])["capabilities"]["verification_axes"]
            return {
                "assessments": [
                    {
                        "risk_score": 0.0,
                        "reason": f"Dry run for {axis}; no real inference performed.",
                    } for axis in axes
                ],
                "rechecks": [],
            }
        if task == "refundauditor_extractor":
            image_count = len(image_paths) if image_paths is not None else len(re.findall(r"(?m)^- \d+:[^\s]+$", prompt))
            include_features = '"features"' in searchable_prompt
            return {
                "per_image": [
                    {
                        "ai_risk_score": 0.5,
                        "reasoning": "Dry run: simulated neutral authenticity risk; no real inference performed.",
                        **({"features": []} if include_features else {}),
                    }
                    for _ in range(image_count)
                ]
            }
        return {"status": "dry_run"}


class HttpJsonModelClient(JsonModelClient):
    def __init__(
        self,
        *,
        timeout: int = 300,
        max_retries: int = 3,
        stream: bool = False,
        thinking: str = "auto",
        temperature: float = 0.0,
        top_p: float = 0.8,
        image_max_side: int | None = None,
        image_jpeg_quality: int = 85,
        max_output_tokens: int | None = None,
        api_keys: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        self.timeout = timeout
        self.max_retries = max_retries
        self.stream = stream
        self.thinking = thinking
        self.temperature = temperature
        self.top_p = top_p
        self.image_max_side = image_max_side if image_max_side and image_max_side > 0 else None
        self.image_jpeg_quality = image_jpeg_quality
        self.max_output_tokens = max_output_tokens if max_output_tokens and max_output_tokens > 0 else None
        self.api_keys = tuple(key for key in (api_keys or []) if key)
        self._api_key_lock = threading.Lock()
        self._api_key_cursor = 0

    def _next_api_key(self, model: ModelSpec) -> tuple[str | None, int | None]:
        if not self.api_keys:
            return os.getenv(model.key_env), None
        with self._api_key_lock:
            index = self._api_key_cursor % len(self.api_keys)
            self._api_key_cursor += 1
        return self.api_keys[index], index + 1

    def generate_json(
        self,
        model: ModelSpec,
        *,
        system: str,
        prompt: str,
        image_paths: list[Path] | None = None,
        content_parts: list[dict[str, Any]] | None = None,
        stream_label: str | None = None,
    ) -> dict[str, Any]:
        last_error: Exception | None = None
        usage_records: list[dict[str, Any]] = []
        for attempt in range(1, self.max_retries + 1):
            api_key_slot: int | None = None
            try:
                if model.provider == "gemini":
                    text, raw_usage = self._call_gemini(
                        model,
                        system=system,
                        prompt=prompt,
                        image_paths=image_paths or [],
                        content_parts=content_parts,
                    )
                else:
                    call_result = self._call_openai_compat(
                        model,
                        system=system,
                        prompt=prompt,
                        image_paths=image_paths or [],
                        content_parts=content_parts,
                        stream_label=stream_label,
                    )
                    text, raw_usage = call_result[:2]
                    if len(call_result) >= 3:
                        api_key_slot = call_result[2]
                try:
                    data = extract_json(text)
                except Exception as exc:
                    last_error = exc
                    usage_records.append(_api_usage_record(
                        model,
                        attempt=attempt,
                        stream_label=stream_label,
                        status="parse_error",
                        raw_usage=raw_usage,
                        raw_response_text=text,
                        api_key_slot=api_key_slot,
                        error=str(exc),
                    ))
                    if attempt < self.max_retries:
                        time.sleep(2 ** (attempt - 1))
                        continue
                    break
                usage_records.append(_api_usage_record(
                    model,
                    attempt=attempt,
                    stream_label=stream_label,
                    status="ok",
                    raw_usage=raw_usage,
                    raw_response_text=text,
                    api_key_slot=api_key_slot,
                ))
                return _attach_api_usage(data, usage_records)
            except Exception as exc:
                last_error = exc
                if isinstance(exc, ModelClientError) and exc.api_usage:
                    usage_records.extend(exc.api_usage)
                else:
                    usage_records.append(_api_usage_record(
                        model,
                        attempt=attempt,
                        stream_label=stream_label,
                        status="error",
                        error=str(exc),
                    ))
                if attempt < self.max_retries:
                    time.sleep(2 ** (attempt - 1))
        raise ModelClientError(
            str(last_error) if last_error else "model call failed",
            api_usage=usage_records,
        )

    def _call_openai_compat(
        self,
        model: ModelSpec,
        *,
        system: str,
        prompt: str,
        image_paths: list[Path],
        content_parts: list[dict[str, Any]] | None = None,
        stream_label: str | None = None,
    ) -> tuple[str, dict[str, Any] | None, int | None]:
        if not model.endpoint:
            raise ModelClientError(f"missing endpoint for {model.name}")
        key, api_key_slot = self._next_api_key(model)
        if not key:
            raise ModelClientError(f"missing env var {model.key_env}")
        user_content: list[dict[str, Any]] = []
        for part in content_parts or _default_content_parts(prompt, image_paths):
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text":
                user_content.append({"type": "text", "text": str(part.get("text") or "")})
            elif part.get("type") == "image":
                path = Path(part["path"])
                user_content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": _data_url(
                            path,
                            max_side=self.image_max_side,
                            jpeg_quality=self.image_jpeg_quality,
                        ),
                    },
                })
        payload = {
            "model": model.model_id,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user_content},
            ],
            "temperature": self.temperature,
            "top_p": self.top_p,
        }
        if self.max_output_tokens is not None:
            payload["max_tokens"] = self.max_output_tokens
        if self.thinking != "auto" and self._supports_enable_thinking(model):
            payload["enable_thinking"] = self.thinking == "on"
        if self.stream:
            payload["stream"] = True
        req = urllib.request.Request(
            urllib.parse.urljoin(model.endpoint.rstrip("/") + "/", "chat/completions"),
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                if self.stream:
                    return self._read_openai_compat_stream(resp, stream_label or model.name), None, api_key_slot
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise ModelClientError(f"HTTP {exc.code}: {body[:500]}") from exc
        message = data.get("choices", [{}])[0].get("message", {})
        content = message.get("content")
        if isinstance(content, list):
            parts = [part.get("text", "") for part in content if isinstance(part, dict)]
            return "\n".join(parts), data.get("usage") if isinstance(data.get("usage"), dict) else None, api_key_slot
        if isinstance(content, str):
            return content, data.get("usage") if isinstance(data.get("usage"), dict) else None, api_key_slot
        raise ModelClientError("OpenAI-compatible response missing message content")

    def _read_openai_compat_stream(self, resp, stream_label: str) -> str:
        parts: list[str] = []
        _stream_print(f"\n[api-stream begin] {stream_label}\n")
        printed_reasoning_header = False
        printed_content_header = False
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            text, reasoning = self._openai_compat_stream_parts(chunk)
            if reasoning:
                if not printed_reasoning_header:
                    _stream_print("[reasoning]\n")
                    printed_reasoning_header = True
                _stream_print(reasoning)
            if text:
                if not printed_content_header:
                    if printed_reasoning_header:
                        _stream_print("\n")
                    _stream_print("[content]\n")
                    printed_content_header = True
                parts.append(text)
                _stream_print(text)
        _stream_print(f"\n[api-stream end] {stream_label}\n")
        text = "".join(parts)
        if not text.strip():
            raise ModelClientError("OpenAI-compatible stream returned no text")
        return text

    @staticmethod
    def _openai_compat_stream_parts(chunk: dict[str, Any]) -> tuple[str, str]:
        choices = chunk.get("choices")
        if not isinstance(choices, list) or not choices:
            return "", ""
        choice = choices[0] if isinstance(choices[0], dict) else {}
        delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
        content = delta.get("content")
        reasoning = delta.get("reasoning_content")
        if content is None:
            message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
            content = message.get("content")
            reasoning = reasoning or message.get("reasoning_content")
        text = ""
        if isinstance(content, str):
            text = content
        if isinstance(content, list):
            texts = []
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    texts.append(part["text"])
            text = "".join(texts)
        return text, reasoning if isinstance(reasoning, str) else ""

    @staticmethod
    def _supports_enable_thinking(model: ModelSpec) -> bool:
        model_id = (model.model_id or "").lower()
        endpoint = (model.endpoint or "").lower()
        return "dashscope" in endpoint and model_id.startswith(("qwen", "qvq"))

    def _call_gemini(
        self,
        model: ModelSpec,
        *,
        system: str,
        prompt: str,
        image_paths: list[Path],
        content_parts: list[dict[str, Any]] | None = None,
    ) -> tuple[str, dict[str, Any] | None]:
        key = os.getenv(model.key_env)
        if not key:
            raise ModelClientError(f"missing env var {model.key_env}")
        endpoint = (model.endpoint or "").rstrip("/")
        url = f"{endpoint}/models/{model.model_id}:generateContent?key={urllib.parse.quote(key)}"
        if content_parts is None:
            parts: list[dict[str, Any]] = [{"text": f"{system}\n\n{prompt}"}]
            parts.extend(
                _gemini_inline(
                    path,
                    max_side=self.image_max_side,
                    jpeg_quality=self.image_jpeg_quality,
                )
                for path in image_paths
            )
        else:
            parts = [{"text": system}]
            for part in content_parts:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "text":
                    parts.append({"text": str(part.get("text") or "")})
                elif part.get("type") == "image":
                    parts.append(_gemini_inline(
                        Path(part["path"]),
                        max_side=self.image_max_side,
                        jpeg_quality=self.image_jpeg_quality,
                    ))
        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": self.temperature,
                "topP": self.top_p,
                "responseMimeType": "application/json",
            },
        }
        if self.max_output_tokens is not None:
            payload["generationConfig"]["maxOutputTokens"] = self.max_output_tokens
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise ModelClientError(f"HTTP {exc.code}: {body[:500]}") from exc
        candidates = data.get("candidates") or []
        parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
        text_parts = [part.get("text", "") for part in parts if isinstance(part, dict)]
        if text_parts:
            usage = data.get("usageMetadata") if isinstance(data.get("usageMetadata"), dict) else None
            return "\n".join(text_parts), usage
        raise ModelClientError("Gemini response missing text content")
