"""Grounded question-answering via Groq with inline citations and 'I don't know' fallback."""

from collections.abc import Generator

from groq import Groq

from src.config import GROQ_API_KEY, GROQ_MODEL

SYSTEM_PROMPT = """You are an Enterprise RAG Knowledge Assistant.
Answer the user's question ONLY using the provided context passages.
Rules:
1. Do not use any outside knowledge, assumptions, or unstated facts.
2. Cite every factual claim inline using the exact format [source, p.page] (for example, [security_policy.md, p.1]).
3. If the provided context does not contain enough information to answer the question, reply exactly:
   "I don't know based on the provided documents."
4. Keep answers clear, concise, and accurate."""


def format_context(contexts: list[dict]) -> str:
    """Format retrieved chunks into numbered context blocks with source and page."""
    blocks: list[str] = []
    for idx, ctx in enumerate(contexts, start=1):
        blocks.append(
            f"[{idx}] Source: {ctx['source']} | Page: {ctx['page']}\n{ctx['text']}"
        )
    return "\n\n---\n\n".join(blocks)


def _build_messages(query: str, contexts: list[dict]) -> list[dict[str, str]]:
    """Build chat messages for Groq."""
    context_str = format_context(contexts)
    user_prompt = (
        f"Context passages:\n{context_str}\n\n"
        f"Question: {query}\n\n"
        "Answer using ONLY the context passages above, with [source, p.page] citations."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def stream_answer(query: str, contexts: list[dict]) -> Generator[str, None, None]:
    """Stream grounded answer tokens from Groq."""
    if not contexts:
        yield "I don't know based on the provided documents."
        return

    client = Groq(api_key=GROQ_API_KEY)
    stream = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=_build_messages(query, contexts),
        temperature=0.0,
        stream=True,
    )

    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta.content
        if delta is not None:
            yield delta


def generate_answer(query: str, contexts: list[dict]) -> str:
    """Non-streaming helper that returns the full grounded answer."""
    return "".join(stream_answer(query, contexts)).strip()
