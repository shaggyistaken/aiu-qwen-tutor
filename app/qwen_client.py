"""
Alibaba Cloud integration for the AI Understanding Tutor.

This module is the project's single integration point with Alibaba Cloud.
Every chat completion and every text embedding in this project is produced by
**Qwen models hosted on Alibaba Cloud Model Studio (DashScope)**, reached through
its OpenAI-compatible endpoint.

>>> PROOF OF ALIBABA CLOUD DEPLOYMENT <<<
The OpenAI client below is configured with `base_url` pointing at
`*.aliyuncs.com` (Alibaba Cloud). All reasoning (qwen-plus / qwen-max) and all
memory embeddings (text-embedding-v3) flow through this client, so this file is
the demonstrable use of Alibaba Cloud services and APIs.
"""
from __future__ import annotations

import os
from functools import lru_cache

from openai import OpenAI

# Alibaba Cloud Model Studio (DashScope) OpenAI-compatible endpoints:
#   International : https://dashscope-intl.aliyuncs.com/compatible-mode/v1
#   Mainland China: https://dashscope.aliyuncs.com/compatible-mode/v1
ALIBABA_CLOUD_BASE_URL = os.getenv(
    "DASHSCOPE_BASE_URL",
    "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
)
CHAT_MODEL = os.getenv("QWEN_CHAT_MODEL", "qwen-plus")
EMBED_MODEL = os.getenv("QWEN_EMBED_MODEL", "text-embedding-v3")


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    """Return a singleton OpenAI client pointed at Alibaba Cloud Model Studio."""
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "DASHSCOPE_API_KEY is not set. Create an API key in Alibaba Cloud "
            "Model Studio (https://bailian.console.aliyun.com/) and add it to .env."
        )
    return OpenAI(api_key=api_key, base_url=ALIBABA_CLOUD_BASE_URL)


def chat(messages: list[dict], temperature: float = 0.4, max_tokens: int = 800) -> str:
    """Run a chat completion on a Qwen model hosted on Alibaba Cloud."""
    resp = get_client().chat.completions.create(
        model=CHAT_MODEL,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return (resp.choices[0].message.content or "").strip()


def embed(text: str) -> list[float]:
    """Create an embedding using a Qwen embedding model on Alibaba Cloud."""
    resp = get_client().embeddings.create(model=EMBED_MODEL, input=text)
    return resp.data[0].embedding
