"""Answer-generation utilities for GroundTruth.

This version keeps the same public functions used by the current project but
adds automatic Ollama fallback when an OpenAI API key is not available.

Public functions expected by the rest of the app:
- normalize_ws
- sent_split
- should_abstain
- local_answer
- openai_answer      # now: OpenAI if available, otherwise Ollama fallback
- baseline_answer    # now: OpenAI if available, otherwise Ollama fallback
- format_retrieval_results
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Dict, List, Sequence

# Type alias used throughout the module for readability.
# Each retrieved chunk is expected to be a dictionary-like object containing
# fields such as source, page, text, score, and rank.
RetrievedChunk = Dict[str, object]

# Minimum top retrieval score required before the system will attempt to answer.
# If the strongest retrieved evidence falls below this threshold, the system
# abstains instead of forcing an answer.
DEFAULT_ABSTAIN_THRESHOLD = 0.30

# Default local Ollama model used when OpenAI is unavailable.
# This value can be overridden by setting the OLLAMA_MODEL environment variable.
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")

# Default Ollama HTTP endpoint. This assumes Ollama is running locally.
# It can be overridden if the local service is exposed elsewhere.
DEFAULT_OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434/api/generate")


def normalize_ws(text: str) -> str:
    """Collapse repeated whitespace into single spaces."""
    # Many PDF extraction pipelines create inconsistent whitespace.
    # Normalizing whitespace here keeps prompts, previews, and citations cleaner.
    return re.sub(r"\s+", " ", text).strip()


def sent_split(text: str) -> List[str]:
    """Split text into approximate sentences for extractive display."""
    # Normalize first so sentence splitting is less affected by broken line wraps
    # or multiple spaces from PDF extraction.
    text = normalize_ws(text)
    if not text:
        return []

    # Use a simple punctuation-based approximation. This is intentionally light-
    # weight and avoids heavy NLP dependencies for the current project scope.
    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", text)
        if sentence.strip()
    ]


def should_abstain(
    retrieved: Sequence[RetrievedChunk],
    threshold: float = DEFAULT_ABSTAIN_THRESHOLD,
) -> bool:
    """Return True when evidence is too weak to support an answer."""
    # If retrieval returned nothing, the system should not answer.
    if not retrieved:
        return True

    # The abstention policy only checks the top retrieved score. This keeps the
    # policy simple and predictable. If the best match is weak, the overall
    # evidence is treated as insufficient.
    top_score = float(retrieved[0].get("score", 0.0))
    return top_score < threshold


def _citation(chunk: RetrievedChunk) -> str:
    """Format a standard inline citation for a retrieved chunk."""
    # Standard citation format used consistently across local and synthesized
    # answers. This helps the user connect the answer back to the evidence.
    return f"[{chunk['source']}, p.{chunk['page']}]"


def _context_blocks(
    retrieved: Sequence[RetrievedChunk], max_chunks: int = 3
) -> List[str]:
    """Build retrieved context blocks for prompting or debugging."""
    # Convert retrieved chunks into a structured text block that can be inserted
    # into an LLM prompt. We cap the number of chunks to keep prompts concise.
    blocks: List[str] = []
    for item in list(retrieved)[:max_chunks]:
        blocks.append(
            f"[Source {item['rank']}: {item['source']} p.{item['page']}]\n{normalize_ws(str(item['text']))}"
        )
    return blocks


def _call_ollama(prompt: str, model: str = DEFAULT_OLLAMA_MODEL) -> str:
    """Call a local Ollama model via the HTTP API.

    Returns a readable error string instead of raising, so the UI / evaluation
    can continue gracefully.
    """
    # Build the JSON payload expected by the Ollama generate endpoint.
    # `stream=False` keeps the implementation simpler and makes downstream
    # evaluation easier because a single response string is returned.
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0},
    }

    # Encode the payload as UTF-8 JSON bytes for the POST request.
    data = json.dumps(payload).encode("utf-8")

    # Construct the HTTP request manually using urllib so the project does not
    # require an additional Ollama Python client dependency.
    request = urllib.request.Request(
        DEFAULT_OLLAMA_URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        # Timeout is set generously because local models can take longer to
        # respond, especially on consumer hardware.
        with urllib.request.urlopen(request, timeout=180) as response:
            body = json.loads(response.read().decode("utf-8"))

        # Normalize the text for consistency with the rest of the app.
        return normalize_ws(body.get("response", "")) or (
            "Ollama returned an empty response."
        )

    except urllib.error.URLError:
        # Fail gracefully with a user-readable message if the local Ollama
        # service is not reachable.
        return (
            "Ollama is not reachable at http://127.0.0.1:11434. "
            "Open the Ollama app and make sure the local service is running."
        )

    except Exception as exc:  # pragma: no cover - defensive path
        # Catch-all fallback to prevent the UI or evaluation script from
        # crashing unexpectedly on local inference failures.
        return f"Ollama call failed: {exc}"


def local_answer(
    question: str,
    retrieved: Sequence[RetrievedChunk],
    abstain_threshold: float = DEFAULT_ABSTAIN_THRESHOLD,
) -> str:
    """Generate a concise evidence-grounded local answer.

    This mode is meant for offline smoke tests and screenshots.
    """
    # The local answer mode does not currently use the original question text.
    # It simply summarizes retrieved evidence. Keep the variable deletion to
    # make that design choice explicit and avoid lint warnings.
    del question

    # If evidence is weak, abstain rather than generating a misleading answer.
    if should_abstain(retrieved, threshold=abstain_threshold):
        return "I cannot find sufficient evidence in the course materials."

    # Build a short evidence-grounded summary from the top two retrieved chunks.
    # Each chunk contributes up to two sentences.
    summary_parts: List[str] = []
    for item in list(retrieved)[:2]:
        sentences = sent_split(str(item["text"]))[:2]
        if not sentences:
            continue
        summary_parts.append(f"{' '.join(sentences)} {_citation(item)}")

    # If no usable summary text was found, abstain instead of returning a
    # broken or empty answer.
    if not summary_parts:
        return "I cannot find sufficient evidence in the course materials."

    # Return a concise bullet-style grounded answer plus a short note that
    # explains how synthesized mode differs from local mode.
    return (
        "Grounded answer:\n"
        + "\n".join(f"- {part}" for part in summary_parts)
        + "\n\n"
        + "Note: local mode creates a concise evidence-grounded summary for smoke tests. "
        + "Synthesized mode will use OpenAI when a valid OPENAI_API_KEY is present; otherwise it falls back to Ollama."
    )


def _openai_answer(
    question: str,
    retrieved: Sequence[RetrievedChunk],
    model: str = "gpt-4o-mini",
    abstain_threshold: float = DEFAULT_ABSTAIN_THRESHOLD,
) -> str:
    """Generate a cited answer from retrieved evidence using OpenAI."""
    # Apply the same abstention policy before any API call to reduce wasted cost
    # and avoid generating answers from weak evidence.
    if should_abstain(retrieved, threshold=abstain_threshold):
        return "I cannot find sufficient evidence in the course materials."

    # Read the API key from the environment. This keeps secrets out of code.
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return "OPENAI_API_KEY is not set."

    # Import lazily so the rest of the module can still work even if the user
    # is running in a local-only / Ollama-only setup.
    try:
        from openai import OpenAI
    except Exception:
        return "The openai package is unavailable."

    # Initialize the OpenAI client with the loaded key.
    client = OpenAI(api_key=api_key)

    # Build a constrained RAG prompt that explicitly tells the model to answer
    # only from retrieved evidence and to cite supported claims.
    prompt = (
        "You are GroundTruth, a course-specific RAG study assistant. "
        "Answer only from the retrieved passages below. "
        "Do not use outside knowledge. "
        "Keep the answer concise and readable. "
        "Cite supported claims inline as [filename, p.X]. "
        "If the evidence is insufficient, say exactly: 'I cannot find sufficient evidence in the course materials.'\n\n"
        f"Question: {question}\n\nRetrieved passages:\n"
        + "\n\n".join(_context_blocks(retrieved, max_chunks=3))
    )

    # Generate a response using a deterministic configuration. Low temperature
    # helps keep answers stable for evaluation.
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "Answer only from retrieved evidence. Never invent facts or citations.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0,
        max_tokens=220,
    )

    # Return the stripped model output exactly as produced.
    return response.choices[0].message.content.strip()


def ollama_answer(
    question: str,
    retrieved: Sequence[RetrievedChunk],
    model: str = DEFAULT_OLLAMA_MODEL,
    abstain_threshold: float = DEFAULT_ABSTAIN_THRESHOLD,
) -> str:
    """Generate a cited answer from retrieved evidence using a local Ollama model."""
    # Apply the same abstention logic used by the OpenAI path.
    if should_abstain(retrieved, threshold=abstain_threshold):
        return "I cannot find sufficient evidence in the course materials."

    # Build a prompt parallel to the OpenAI RAG prompt so comparisons are as
    # fair as possible across backends.
    prompt = (
        "You are GroundTruth, a course-specific RAG study assistant. "
        "Answer only from the retrieved passages below. "
        "Do not use outside knowledge. "
        "Keep the answer concise and readable in 2-4 sentences. "
        "Cite supported claims inline as [filename, p.X]. "
        "If the evidence is insufficient, say exactly: 'I cannot find sufficient evidence in the course materials.'\n\n"
        f"Question: {question}\n\nRetrieved passages:\n"
        + "\n\n".join(_context_blocks(retrieved, max_chunks=3))
    )

    # Delegate the actual local generation call to the shared Ollama helper.
    return _call_ollama(prompt, model=model)


def openai_answer(
    question: str,
    retrieved: Sequence[RetrievedChunk],
    model: str = "gpt-4o-mini",
    abstain_threshold: float = DEFAULT_ABSTAIN_THRESHOLD,
) -> str:
    """Synthesized cited answer.

    This preserves the existing function name used by main.py / ui.py. If a
    valid OpenAI key is present, it uses OpenAI. Otherwise it falls back to a
    local Ollama model automatically.
    """
    # Keep the function name unchanged to preserve compatibility with the rest
    # of the codebase, even though the implementation is now backend-flexible.
    api_key = os.getenv("OPENAI_API_KEY")

    # Try OpenAI first if a key is available.
    if api_key:
        answer = _openai_answer(
            question,
            retrieved,
            model=model,
            abstain_threshold=abstain_threshold,
        )

        # If OpenAI actually produced a proper answer, return it immediately.
        # If it instead returned a known environment/package error string, then
        # continue to the Ollama fallback below.
        if not answer.startswith("OPENAI_API_KEY is not set") and not answer.startswith(
            "The openai package is unavailable"
        ):
            return answer

    # Fallback path: use local Ollama generation when OpenAI is unavailable.
    return ollama_answer(
        question,
        retrieved,
        model=DEFAULT_OLLAMA_MODEL,
        abstain_threshold=abstain_threshold,
    )


def baseline_answer_openai(question: str, model: str = "gpt-4o-mini") -> str:
    """Generate a prompt-only baseline answer using OpenAI."""
    # Baseline mode intentionally does not use retrieved evidence. This gives a
    # comparison point against the grounded RAG answer.
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return "OPENAI_API_KEY is not set."

    # Lazy import again so local-only setups do not fail at import time.
    try:
        from openai import OpenAI
    except Exception:
        return "The openai package is unavailable."

    # Initialize client and build a simpler prompt than the RAG version.
    client = OpenAI(api_key=api_key)
    prompt = (
        "Answer the following course-related question as clearly as you can. "
        "Do not claim to have access to course materials unless they are provided.\n\n"
        f"Question: {question}"
    )

    # Deterministic generation keeps evaluation cleaner and more reproducible.
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a helpful study assistant."},
            {"role": "user", "content": prompt},
        ],
        temperature=0,
        max_tokens=220,
    )
    return response.choices[0].message.content.strip()


def baseline_answer_ollama(question: str, model: str = DEFAULT_OLLAMA_MODEL) -> str:
    """Generate a prompt-only baseline answer using a local Ollama model."""
    # Prompt-only baseline using the local model. This is useful when OpenAI is
    # unavailable and ensures the project can still complete the planned
    # baseline-vs-RAG evaluation.
    prompt = (
        "You are a helpful study assistant. "
        "Answer the following course-related question as clearly as you can. "
        "Do not claim to have access to course materials unless they are provided.\n\n"
        f"Question: {question}"
    )
    return _call_ollama(prompt, model=model)


def baseline_answer(question: str, model: str = "gpt-4o-mini") -> str:
    """Generate a prompt-only baseline answer.

    Uses OpenAI if a valid API key is present; otherwise falls back to Ollama.
    """
    # Try OpenAI first if available.
    if os.getenv("OPENAI_API_KEY"):
        answer = baseline_answer_openai(question, model=model)

        # Return the OpenAI answer unless we hit one of the known
        # configuration/package error strings.
        if not answer.startswith("OPENAI_API_KEY is not set") and not answer.startswith(
            "The openai package is unavailable"
        ):
            return answer

    # Fallback to local Ollama baseline.
    return baseline_answer_ollama(question, model=DEFAULT_OLLAMA_MODEL)


def format_retrieval_results(
    question: str, retrieved: Sequence[RetrievedChunk], answer: str
) -> str:
    """Format query results for terminal display."""
    # Build a structured terminal output block for CLI demos, debugging, and
    # screenshot capture.
    lines = [
        "." * 78,
        "GROUNDTRUTH",
        "." * 78,
        f"Question: {question}",
        "",
        "Top retrieved passages:",
    ]

    # Add a one-line preview for each retrieved chunk.
    for item in retrieved:
        preview = normalize_ws(str(item["text"]))[:180]
        lines.append(
            f"[{item['rank']}] score={float(item['score']):.4f} | "
            f"{item['source']} p.{item['page']} | {preview}..."
        )

    # Add the answer and a closing separator.
    lines.extend(["", "Answer:", "", answer, "", "=" * 78])
    return "\n".join(lines)
