"""LLM client: OpenAI, Anthropic, or local Ollama."""

from __future__ import annotations

import json
import re

import httpx

from rag.config import (
    ANTHROPIC_API_KEY,
    ANTHROPIC_MODEL,
    OLLAMA_HOST,
    OLLAMA_MODEL,
    OPENAI_API_KEY,
    OPENAI_MODEL,
)


class LLMError(RuntimeError):
    pass


def backend_name() -> str:
    # Generation prefers Anthropic (chat, summaries, LLM-as-judge). OpenAI is
    # reserved for embeddings and is only used here if Anthropic is unset.
    if ANTHROPIC_API_KEY:
        return f"anthropic:{ANTHROPIC_MODEL}"
    if OPENAI_API_KEY:
        return f"openai:{OPENAI_MODEL}"
    return f"ollama:{OLLAMA_MODEL}"


def complete(prompt: str, system: str = "", temperature: float = 0.0, max_tokens: int = 800) -> str:
    return "".join(complete_stream(prompt, system=system, temperature=temperature, max_tokens=max_tokens))


def complete_stream(prompt: str, system: str = "", temperature: float = 0.0, max_tokens: int = 800):
    """Yield text pieces as the model generates them."""
    if ANTHROPIC_API_KEY:
        import anthropic

        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        with client.messages.stream(
            model=ANTHROPIC_MODEL,
            max_tokens=max_tokens,
            system=system or "You are a careful claims assistant.",
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            for text in stream.text_stream:
                if text:
                    yield text
        return

    if OPENAI_API_KEY:
        from openai import OpenAI

        client = OpenAI(api_key=OPENAI_API_KEY)
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        stream = client.chat.completions.create(
            model=OPENAI_MODEL,
            temperature=temperature,
            max_tokens=max_tokens,
            messages=messages,
            stream=True,
        )
        for event in stream:
            delta = event.choices[0].delta.content if event.choices else None
            if delta:
                yield delta
        return

    payload = {
        "model": OLLAMA_MODEL,
        "stream": True,
        "keep_alive": "10m",
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        },
        "messages": (
            ([{"role": "system", "content": system}] if system else [])
            + [{"role": "user", "content": prompt}]
        ),
    }
    try:
        with httpx.Client(timeout=300.0) as client:
            with client.stream("POST", f"{OLLAMA_HOST}/api/chat", json=payload) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    piece = ((data.get("message") or {}).get("content") or "")
                    if piece:
                        yield piece
    except httpx.HTTPError as exc:
        raise LLMError(
            f"Ollama is not reachable at {OLLAMA_HOST} ({exc}). "
            f"Start Ollama and pull {OLLAMA_MODEL}, or set OPENAI_API_KEY."
        ) from exc


def parse_json_object(text: str) -> dict:
    text = text.strip()
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise LLMError(f"LLM did not return JSON: {text[:400]}")
    return json.loads(match.group(0))
