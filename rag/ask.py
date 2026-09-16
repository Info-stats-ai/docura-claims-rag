"""Retrieve relevant claim chunks and answer with an LLM."""

from __future__ import annotations

from rag.chat_history import append_messages, format_history, recent_for_prompt
from rag.config import TOP_K
from rag.embeddings import get_embedder
from rag.llm import backend_name, complete, complete_stream
from rag.memory import preference_prompt, remember_pending
from rag.store import get_store

SYSTEM = (
    "You are a claims file assistant for the logged-in user's authorized claims only. "
    "The notes below were retrieved by embedding search, then sent to you to write the reply. "
    "Answer only from those notes. Never use training knowledge, another claim, or preference memory as facts. "
    "Use the recent conversation only to understand follow-up pronouns ('that', 'the payment'). "
    "Write a short chronological story in 2 to 4 short paragraphs unless the user asked a narrow follow-up; "
    "then answer that follow-up in one or two short paragraphs. "
    "Use everyday language. Do not mention chunk ids, sources, ranks, file paths, or citations. "
    "Do not use markdown, bullets, or headings. "
    "If the notes do not contain the answer, say you do not know."
)


def _retrieve_query(question: str, history: list[dict]) -> str:
    if len(question.split()) > 10 or not history:
        return question
    last_user = next((row["text"] for row in reversed(history) if row.get("role") == "user"), "")
    if last_user and last_user.strip() != question.strip():
        return f"{last_user}\n{question}"
    return question


def retrieve(
    question: str,
    top_k: int = TOP_K,
    allowed_claim_ids: list[str] | None = None,
) -> list[dict]:
    embedder = get_embedder()
    vector = embedder.embed([question])[0]
    store, _backend = get_store()
    return store.query(vector, top_k=top_k, allowed_claim_ids=allowed_claim_ids)


def format_context(hits: list[dict]) -> str:
    blocks = []
    for rank, hit in enumerate(hits, 1):
        meta = hit.get("metadata") or {}
        text = meta.get("text") or ""
        blocks.append(f"Note {rank}: {meta.get('title') or 'claim file'}\n{text}")
    return "\n\n".join(blocks)


REFUSAL = (
    "I don't have any information in your accessible claim file to answer that."
)


def ask(
    question: str,
    top_k: int = TOP_K,
    allowed_claim_ids: list[str] | None = None,
    user_id: str | None = None,
    claim_id: str | None = None,
) -> dict:
    history = recent_for_prompt(user_id, claim_id)
    hits = retrieve(
        _retrieve_query(question, history),
        top_k=top_k,
        allowed_claim_ids=allowed_claim_ids,
    )
    if not hits:
        # No authorized evidence — never fall back to model memory.
        answer = REFUSAL
    else:
        answer = complete(
            _answer_prompt(question, hits, user_id, history),
            system=SYSTEM,
            temperature=0.0,
            max_tokens=450,
        ).strip()
    if user_id and claim_id:
        append_messages(user_id, claim_id, [
            {"role": "user", "text": question},
            {"role": "assistant", "text": answer, "sources": [
                {"title": (h.get("metadata") or {}).get("title"), "source": (h.get("metadata") or {}).get("source")}
                for h in hits
            ]},
        ])
    return {
        "question": question,
        "answer": answer,
        "llm": backend_name(),
        "hits": _hit_payload(hits),
    }


def _answer_prompt(
    question: str,
    hits: list[dict],
    user_id: str | None = None,
    history: list[dict] | None = None,
) -> str:
    memory = preference_prompt(user_id, question)
    memory_block = f"{memory}\n\n" if memory else ""
    convo = format_history(history or [])
    convo_block = f"{convo}\n\n" if convo else ""
    return (
        f"{memory_block}{convo_block}"
        f"Current question: {question}\n\n"
        f"Claim file notes retrieved by embedding search:\n{format_context(hits)}\n\n"
        "Using only those notes, answer the current question. "
        "Do not mention notes, chunk ids, or sources. If evidence is missing, say you do not know."
    )


def _hit_payload(hits: list[dict]) -> list[dict]:
    return [
        {
            "rank": i,
            "chunk_id": h["id"],
            "score": h["score"],
            "title": (h.get("metadata") or {}).get("title"),
            "source": (h.get("metadata") or {}).get("source"),
            "text": (h.get("metadata") or {}).get("text"),
        }
        for i, h in enumerate(hits, 1)
    ]


def ask_stream(
    question: str,
    top_k: int = TOP_K,
    allowed_claim_ids: list[str] | None = None,
    user_id: str | None = None,
    claim_id: str | None = None,
):
    """Retrieve by embeddings, send notes to Anthropic, then stream the reply."""
    history = recent_for_prompt(user_id, claim_id)
    yield {"type": "status", "text": "Finding matching notes in your claim file…"}
    hits = retrieve(
        _retrieve_query(question, history),
        top_k=top_k,
        allowed_claim_ids=allowed_claim_ids,
    )
    if not hits:
        yield {"type": "token", "text": REFUSAL}
        if user_id and claim_id:
            append_messages(user_id, claim_id, [
                {"role": "user", "text": question},
                {"role": "assistant", "text": REFUSAL},
            ])
        yield {"type": "done", "llm": backend_name(), "sources": [], "message_id": None}
        return
    yield {"type": "status", "text": "Sending those notes to Claude…"}
    answer_parts: list[str] = []
    for piece in complete_stream(
        _answer_prompt(question, hits, user_id, history),
        system=SYSTEM,
        temperature=0.0,
        max_tokens=450,
    ):
        if piece:
            answer_parts.append(piece)
            yield {"type": "token", "text": piece}
    answer = "".join(answer_parts).strip()
    sources = [
        {"rank": hit["rank"], "title": hit["title"], "source": hit["source"]}
        for hit in _hit_payload(hits)
    ]
    message_id = None
    if user_id and claim_id and answer:
        message_id = remember_pending(user_id, claim_id, question, answer)
        append_messages(user_id, claim_id, [
            {"role": "user", "text": question},
            {"role": "assistant", "text": answer, "sources": sources},
        ])
    yield {
        "type": "done",
        "llm": backend_name(),
        "message_id": message_id,
        "sources": sources,
    }


if __name__ == "__main__":
    import json
    import sys

    q = " ".join(sys.argv[1:]) or "What is the status of the claim?"
    result = ask(q)
    print(result["answer"])
    print("\n--- retrieved ---")
    print(json.dumps(result["hits"], indent=2)[:4000])
