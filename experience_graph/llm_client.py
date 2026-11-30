# llm_client.py
from typing import List, Dict, Any, Tuple, Optional
import config
import hashlib
import json
import re
import socket
import time
import urllib.error
import urllib.request

client = None

def _strip_outer_blank_lines(text: str) -> str:
    t = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    return t.strip("\n")

def strip_markdown_code_fence(text: str) -> str:
    """
    Remove Markdown ```lang ... ``` wrappers if present.
    Keeps inner code only.
    """
    t = _strip_outer_blank_lines(text)
    t = re.sub(r"^\s*<think>[\s\S]*?</think>[ \t]*(?:\n+)?", "", t, flags=re.IGNORECASE)
    t = _strip_outer_blank_lines(t)

    # Match a single fenced block exactly
    m = re.match(r"^\s*```[a-zA-Z0-9_+\-]*\s*\n([\s\S]*?)\n```\s*$", t)
    if m:
        return _strip_outer_blank_lines(m.group(1))

    # If multiple fenced blocks exist, take the first one
    m2 = re.search(r"```[a-zA-Z0-9_+\-]*\s*\n([\s\S]*?)\n```", t)
    if m2:
        return _strip_outer_blank_lines(m2.group(1))

    return t

def _ollama_base_url() -> str:
    base_url = getattr(config, "OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    if base_url.endswith("/v1"):
        base_url = base_url[:-3].rstrip("/")
    return base_url


def _ollama_request_seed(messages: List[Dict[str, str]]) -> Optional[int]:
    base_seed = int(getattr(config, "OLLAMA_SEED", -1))
    if base_seed < 0:
        return None
    run_seed = int(getattr(config, "CURRENT_RUN_SEED", 0))
    serialized = json.dumps(
        messages,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(
        f"{base_seed}\0{run_seed}\0{serialized}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF

def _chat_completion_ollama(messages: List[Dict[str, str]]) -> Tuple[str, Dict[str, int], Dict[str, Any]]:
    payload = {
        "model": config.MODEL_NAME,
        "messages": messages,
        "stream": False,
        "think": bool(getattr(config, "OLLAMA_THINK", False)),
        "options": {
            "temperature": config.TEMPERATURE,
            "top_p": config.TOP_P,
            "num_predict": config.MAX_OUTPUT_TOKENS,
        },
    }
    request_seed = _ollama_request_seed(messages)
    if request_seed is not None:
        payload["options"]["seed"] = request_seed
    data = json.dumps(payload).encode("utf-8")
    url = _ollama_base_url() + "/api/chat"
    max_attempts = max(1, int(getattr(config, "LLM_HTTP_RETRIES", 3)))
    sleep_seconds = max(0.0, float(getattr(config, "LLM_RETRY_SLEEP_SECONDS", 5.0)))
    last_error: Optional[Exception] = None

    for attempt in range(1, max_attempts + 1):
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=getattr(config, "LLM_TIMEOUT_SECONDS", 300.0)) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            last_error = RuntimeError(f"Ollama chat failed with HTTP {e.code}: {body}")
            if e.code not in (429, 500, 502, 503, 504) or attempt >= max_attempts:
                raise last_error from e
        except urllib.error.URLError as e:
            last_error = RuntimeError(f"Ollama chat failed: {e}")
            if attempt >= max_attempts:
                raise last_error from e
        except (TimeoutError, socket.timeout) as e:
            last_error = RuntimeError(
                f"Ollama chat timed out after {getattr(config, 'LLM_TIMEOUT_SECONDS', 300.0)}s: {e}"
            )
            if attempt >= max_attempts:
                raise last_error from e

        if sleep_seconds > 0:
            time.sleep(sleep_seconds * attempt)
    else:
        raise RuntimeError(f"Ollama chat failed after {max_attempts} attempts: {last_error}") from last_error

    message = raw.get("message", {}) or {}
    text = strip_markdown_code_fence(message.get("content", "") or "")
    input_tokens = int(raw.get("prompt_eval_count", 0) or 0)
    output_tokens = int(raw.get("eval_count", 0) or 0)
    usage_tokens = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }
    return text, usage_tokens, raw

def _parse_usage(resp) -> Dict[str, int]:
    """
    Return: {"input_tokens": int, "output_tokens": int, "total_tokens": int}
    Compatible with multiple usage schemas.
    """
    usage_tokens = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    usage = getattr(resp, "usage", None)

    if usage is None:
        try:
            d = resp.model_dump()
            usage = d.get("usage", None)
        except (AttributeError, TypeError, ValueError):
            usage = None

    if usage is None:
        return usage_tokens

    def get_field(u, key, default=0):
        if isinstance(u, dict):
            return u.get(key, default)
        return getattr(u, key, default)

    # Input tokens
    for k in ("input_tokens", "prompt_tokens"):
        v = get_field(usage, k, 0) or 0
        if v:
            usage_tokens["input_tokens"] = int(v)
            break

    # Output tokens
    for k in ("output_tokens", "completion_tokens"):
        v = get_field(usage, k, 0) or 0
        if v:
            usage_tokens["output_tokens"] = int(v)
            break

    # Total tokens
    v = get_field(usage, "total_tokens", 0) or 0
    if v:
        usage_tokens["total_tokens"] = int(v)
    elif usage_tokens["input_tokens"] or usage_tokens["output_tokens"]:
        usage_tokens["total_tokens"] = usage_tokens["input_tokens"] + usage_tokens["output_tokens"]

    return usage_tokens

def chat_completion(messages: List[Dict[str, str]]) -> Tuple[str, Dict[str, int], Dict[str, Any]]:
    """
    Returns: (text, usage_tokens, raw_response_dict)
    usage_tokens: {"input_tokens": int, "output_tokens": int, "total_tokens": int}
    """
    if getattr(config, "LLM_PROVIDER", "openai") == "ollama":
        return _chat_completion_ollama(messages)

    if not config.BASE_URL or not config.DASHSCOPE_API_KEY or not config.MODEL_NAME:
        raise RuntimeError(
            "OpenAI-compatible inference requires MODEL_NAME and a matching URL/key pair: "
            "OPENAI_BASE_URL with OPENAI_API_KEY, or DASHSCOPE_BASE_URL with DASHSCOPE_API_KEY."
        )

    try:
        from openai import (
            APIConnectionError,
            APITimeoutError,
            InternalServerError,
            OpenAI,
            RateLimitError,
        )
    except ImportError as exc:
        raise RuntimeError(
            "OpenAI-compatible inference requires the 'openai' package."
        ) from exc

    global client
    if client is None:
        client = OpenAI(
            api_key=config.DASHSCOPE_API_KEY,
            base_url=config.BASE_URL,
            timeout=getattr(config, "LLM_TIMEOUT_SECONDS", 300.0),
        )

    max_attempts = max(1, int(getattr(config, "LLM_HTTP_RETRIES", 3)))
    sleep_seconds = max(0.0, float(getattr(config, "LLM_RETRY_SLEEP_SECONDS", 5.0)))
    retryable_errors = (APIConnectionError, APITimeoutError, RateLimitError, InternalServerError)
    for attempt in range(1, max_attempts + 1):
        try:
            request_kwargs = dict(
                model=config.MODEL_NAME,
                messages=messages,
                temperature=config.TEMPERATURE,
                top_p=config.TOP_P,
                max_tokens=config.MAX_OUTPUT_TOKENS,
            )
            reasoning_effort = str(
                getattr(config, "OPENAI_REASONING_EFFORT", "") or ""
            ).strip()
            if reasoning_effort:
                request_kwargs["reasoning_effort"] = reasoning_effort
            resp = client.chat.completions.create(**request_kwargs)
            break
        except retryable_errors:
            if attempt >= max_attempts:
                raise
            if sleep_seconds > 0:
                time.sleep(sleep_seconds * attempt)

    text = resp.choices[0].message.content or ""
    text = strip_markdown_code_fence(text)

    usage_tokens = _parse_usage(resp)

    return text, usage_tokens, resp.model_dump()
