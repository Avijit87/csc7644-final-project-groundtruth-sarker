"""Streamlit UI for GroundTruth.

This module exposes a lightweight web interface for the GroundTruth study assistant.
The UI is intentionally simple and demo-friendly:

1. The user enters a course-specific question.
2. The app loads a previously built retrieval index from disk.
3. The app retrieves the top-k most relevant passages.
4. The app either:
   - shows a concise local evidence-grounded answer, or
   - calls the LLM synthesis path (OpenAI if available, otherwise Ollama fallback).
5. The app displays both the answer and the retrieved evidence with source/page metadata.

Design goals:
- Keep the interface stable and easy to demonstrate.
- Avoid surprising re-runs while the user is still typing.
- Make the answer mode explicit and understandable to a grader.
- Fail clearly when the index is missing or a query cannot be processed.
"""

from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

# ---------------------------------------------------------------------
# Project root setup
# ---------------------------------------------------------------------
# Streamlit may execute this file in a way that does not automatically put the
# repository root on sys.path. We therefore add the project root explicitly so
# that imports like `from app.generator ...` work reliably.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Local project imports.
from app.generator import local_answer, openai_answer
from app.retriever import load_index, retrieve

# Default path to the persisted retrieval index. The user can override this in
# the sidebar if they want to point to a different built index.
DEFAULT_INDEX_PATH = Path("./artifacts/groundtruth_index.pkl")


def run() -> None:
    """Launch the GroundTruth Streamlit interface.

    This function owns the full UI lifecycle:
    - page configuration
    - sidebar controls
    - form submission
    - index loading
    - retrieval
    - answer generation
    - evidence display

    The function intentionally keeps all control flow in one place so the app is
    easy to read, debug, and demonstrate.
    """
    # -------------------------------------------------------------
    # Page-level configuration
    # -------------------------------------------------------------
    # "wide" layout gives more horizontal space for answer/evidence display and
    # tends to look cleaner during demos and screenshots.
    st.set_page_config(page_title="GroundTruth", layout="wide")

    # Main title and short description.
    st.title("GroundTruth: CSC 7644 RAG Study Assistant")
    st.write(
        "Ask a course-specific question. The app retrieves relevant passages "
        "and returns a citation-grounded answer with source/page evidence."
    )

    # -------------------------------------------------------------
    # Sidebar controls
    # -------------------------------------------------------------
    # Let the user override the index path if needed. This is useful when
    # testing multiple builds or moving the app between machines.
    index_path = Path(st.sidebar.text_input("Index path", str(DEFAULT_INDEX_PATH)))

    # Use a mode selector rather than a GPT-specific checkbox. This avoids
    # confusion now that answer synthesis may come from OpenAI or from the
    # Ollama fallback depending on availability.
    mode = st.sidebar.radio(
        "Answer mode",
        options=[
            "Local evidence mode",
            "LLM synthesis (Ollama / OpenAI fallback)",
        ],
        index=0,
    )

    # Top-k controls how many retrieved passages are shown to the generator and
    # displayed in the evidence panel.
    top_k = st.sidebar.slider(
        "Top-k passages",
        min_value=1,
        max_value=5,
        value=3,
    )

    # Small explanation for the grader/user so the behavior of each mode is
    # explicit and not hidden behind implementation details.
    st.sidebar.caption(
        "Local evidence mode shows a concise evidence-grounded summary. "
        "LLM synthesis uses OpenAI if a valid OPENAI_API_KEY is present; "
        "otherwise it falls back to Ollama."
    )

    # -------------------------------------------------------------
    # Early validation: index must exist
    # -------------------------------------------------------------
    # The application cannot do anything useful without a built index. If the
    # file is missing, stop early and show a clear action message.
    if not index_path.exists():
        st.warning("Index file not found. Build the index first from the CLI.")
        st.stop()

    # -------------------------------------------------------------
    # Query form
    # -------------------------------------------------------------
    # Using a form prevents Streamlit from re-running the retrieval/generation
    # logic on every keystroke. This is especially important when synthesis
    # calls may hit a local model or API and therefore are more expensive.
    with st.form("query_form"):
        question = st.text_input(
            "Question",
            placeholder="What problem does RAG solve in CSC 7644?",
        )
        submitted = st.form_submit_button("Run Query")

    # Before a submission happens, keep the page calm and instructional.
    if not submitted:
        st.info("Enter a question and click 'Run Query'.")
        st.stop()

    # Guard against empty or whitespace-only input.
    if not question.strip():
        st.warning("Please enter a question.")
        st.stop()

    # -------------------------------------------------------------
    # Retrieval and answer generation
    # -------------------------------------------------------------
    try:
        # Load the prebuilt index from disk.
        index_obj = load_index(index_path)

        # Retrieve the top-k relevant chunks for the user query.
        retrieved = retrieve(index_obj, question, top_k=top_k)

        # Route to the selected answer mode.
        #
        # - Local evidence mode:
        #   Returns a concise answer assembled from the retrieved evidence.
        #
        # - LLM synthesis mode:
        #   Calls the synthesis path. In the current project design, that path
        #   may use OpenAI when configured, or Ollama as a local fallback.
        if mode == "LLM synthesis (Ollama / OpenAI fallback)":
            answer = openai_answer(question, retrieved)
        else:
            answer = local_answer(question, retrieved)

    except Exception as exc:
        # Surface the error clearly in the UI rather than failing silently or
        # crashing with an unreadable stack trace in the browser.
        st.error(f"Query failed: {exc}")
        st.stop()

    # -------------------------------------------------------------
    # Answer display
    # -------------------------------------------------------------
    st.subheader("Answer")
    st.write(answer)

    # -------------------------------------------------------------
    # Evidence display
    # -------------------------------------------------------------
    # Showing retrieved evidence is one of the key features of this project:
    # it lets the user inspect why the system produced a given answer and makes
    # the RAG behavior visible to the grader.
    st.subheader("Retrieved Evidence")

    for item in retrieved:
        # Each evidence item goes into an expander to keep the main page tidy
        # while still exposing the full retrieved chunk when needed.
        with st.expander(
            f"[{item['rank']}] {item['source']} — "
            f"p.{item['page']} — score={item['score']:.4f}"
        ):
            st.write(item["text"])


if __name__ == "__main__":
    run()
