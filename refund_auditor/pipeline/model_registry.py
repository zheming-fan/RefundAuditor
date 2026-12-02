from __future__ import annotations

from .types import ModelSpec


DASHSCOPE_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"
XAI_BASE = "https://api.x.ai/v1"
OPENAI_BASE = "https://api.openai.com/v1"
GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"


MODELS: list[ModelSpec] = [
    ModelSpec("qvq-max-latest", "openai_compat", "qvq-max-latest", "DASHSCOPE_API_KEY", DASHSCOPE_BASE),
    ModelSpec("qwen3-vl-plus", "openai_compat", "qwen3-vl-plus", "DASHSCOPE_API_KEY", DASHSCOPE_BASE),
    ModelSpec("qwen3.6-plus", "openai_compat", "qwen3.6-plus", "DASHSCOPE_API_KEY", DASHSCOPE_BASE),
    ModelSpec("qwen3.7-plus", "openai_compat", "qwen3.7-plus", "DASHSCOPE_API_KEY", DASHSCOPE_BASE),
    ModelSpec("kimi-k2.6", "openai_compat", "kimi-k2.6", "DASHSCOPE_API_KEY", DASHSCOPE_BASE),
    ModelSpec("qwen3-vl-flash", "openai_compat", "qwen3-vl-flash", "DASHSCOPE_API_KEY", DASHSCOPE_BASE),
    ModelSpec("qwen3.6-flash", "openai_compat", "qwen3.6-flash", "DASHSCOPE_API_KEY", DASHSCOPE_BASE),
    ModelSpec("qwen3.5-omni-plus", "openai_compat", "qwen3.5-omni-plus", "DASHSCOPE_API_KEY", DASHSCOPE_BASE),
    ModelSpec("grok-4-1-fast-reasoning", "openai_compat", "grok-4-1-fast-reasoning", "XAI_API_KEY", XAI_BASE),
    ModelSpec("grok-4.20-reasoning-latest", "openai_compat", "grok-4.20-reasoning-latest", "XAI_API_KEY", XAI_BASE),
    ModelSpec("gemini-3-flash", "gemini", "gemini-3-flash-preview", "GEMINI_API_KEY", GEMINI_BASE),
    ModelSpec("gpt-5.4-mini", "openai_compat", "gpt-5.4-mini", "OPENAI_API_KEY", OPENAI_BASE),
]

MODEL_BY_NAME = {m.name: m for m in MODELS}
