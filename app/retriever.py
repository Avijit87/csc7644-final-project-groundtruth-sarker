"""Embedding-based indexing and retrieval utilities for GroundTruth.

This version replaces TF-IDF with sentence-transformers embeddings and
cosine similarity. It is designed as a safer drop-in upgrade for Windows
+ newer Python environments where FAISS installation can be brittle.
"""

from __future__ import annotations

import pickle
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from app.ingest import build_chunks, load_docs

# Type alias for the serialized retrieval index object.
# The index stores embeddings, chunk metadata, build parameters, and related
# bookkeeping fields in a dictionary structure.
IndexObject = Dict[str, Any]

# Type alias for the ranked retrieval results returned to the rest of the app.
RetrievedChunk = Dict[str, Any]

# Default embedding model used for both index building and query encoding.
# This small sentence-transformers model offers a good quality/speed trade-off
# for a course-sized corpus and works well in a local environment.
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def _load_embedder(model_name: str = MODEL_NAME) -> SentenceTransformer:
    """Load the sentence-transformers embedder.

    Args:
        model_name: Hugging Face model identifier.

    Returns:
        A loaded SentenceTransformer instance.
    """
    # Keep model loading encapsulated in a helper so index building and query
    # retrieval both use the same loading path. This also makes later model
    # swapping easier if the project is extended.
    return SentenceTransformer(model_name)


def build_index(docs_dir: Path, out_path: Path, chunk_size: int, overlap: int) -> None:
    """Build and persist an embedding-based retrieval index.

    Args:
        docs_dir: Folder containing course PDFs.
        out_path: Output pickle path for the index.
        chunk_size: Word count per chunk.
        overlap: Word overlap between chunks.
    """
    # Track total wall-clock build time for debugging, reporting, and user
    # feedback in the CLI.
    start_time = time.time()

    # Load cleaned page-level documents from the PDF corpus.
    docs = load_docs(docs_dir)

    # Convert page-level documents into overlapping chunks suitable for semantic
    # retrieval.
    chunks = build_chunks(docs, chunk_size=chunk_size, overlap=overlap)

    # Extract raw text strings from each chunk for embedding.
    texts = [chunk["text"] for chunk in chunks]

    # Load the embedding model once for the full indexing pass.
    embedder = _load_embedder()

    # Encode all chunks into dense vector representations.
    #
    # normalize_embeddings=True ensures the resulting vectors are already
    # normalized, which makes cosine-similarity comparisons straightforward and
    # numerically stable.
    #
    # convert_to_numpy=True returns NumPy arrays directly so they can be stored
    # and queried efficiently.
    #
    # show_progress_bar=True is useful during index creation because embedding
    # can take noticeable time on a local machine.
    embeddings = embedder.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype("float32")

    # Package all data needed to reconstruct the retrieval index later.
    # This includes:
    # - original corpus location
    # - chunking parameters
    # - embedding model name
    # - dense embedding matrix
    # - full chunk metadata for citation and evidence display
    # - build timestamp for reproducibility / debugging
    payload: IndexObject = {
        "docs_dir": str(docs_dir),
        "chunk_size": chunk_size,
        "overlap": overlap,
        "model_name": MODEL_NAME,
        "embeddings": embeddings,
        "chunks": chunks,
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    # Ensure the output directory exists before writing the serialized index.
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Persist the index as a pickle for simplicity. This is appropriate for the
    # current project scope because the corpus is small and local-only.
    with open(out_path, "wb") as handle:
        pickle.dump(payload, handle)

    # Compute total build time after serialization completes.
    elapsed = time.time() - start_time

    # Print a concise build summary for CLI users and for reproducibility in
    # terminal logs / screenshots.
    print(f"Built index: {out_path}")
    print(f"Embedding model: {MODEL_NAME}")
    print(f"PDF pages loaded: {len(docs)}")
    print(f"Chunks created: {len(chunks)}")
    print(f"Chunk size / overlap: {chunk_size} / {overlap}")
    print(f"Embedding matrix shape: {embeddings.shape}")
    print(f"Build time: {elapsed:.2f}s")


def load_index(index_path: Path) -> IndexObject:
    """Load a previously built retrieval index."""
    # Deserialize the stored retrieval index from disk. The calling code is
    # responsible for ensuring that the file exists.
    with open(index_path, "rb") as handle:
        return pickle.load(handle)


def retrieve(
    index_obj: IndexObject, question: str, top_k: int = 3
) -> List[RetrievedChunk]:
    """Retrieve the top-k most similar chunks for a user question.

    Args:
        index_obj: Loaded retrieval index.
        question: User question.
        top_k: Number of chunks to return.

    Returns:
        Ranked chunk dictionaries with similarity scores.
    """
    # Load the same embedding model that was recorded in the index metadata.
    # This ensures query embeddings are generated in the same vector space as
    # the stored chunk embeddings.
    embedder = _load_embedder(index_obj.get("model_name", MODEL_NAME))

    # Encode the user question as a normalized dense vector.
    query_embedding = embedder.encode(
        [question],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype("float32")

    # Compute cosine similarity between the query vector and every stored chunk
    # embedding. Because embeddings are normalized, cosine similarity is an
    # appropriate and interpretable relevance score.
    similarities = cosine_similarity(query_embedding, index_obj["embeddings"])[0]

    # Rank chunk indices from highest similarity to lowest and keep the top-k.
    ranked_indices = similarities.argsort()[::-1][:top_k]

    results: List[RetrievedChunk] = []

    # Reconstruct the ranked retrieval results by copying each selected chunk
    # and attaching:
    # - score: cosine similarity value
    # - rank: 1-based retrieval rank
    for rank, idx in enumerate(ranked_indices, start=1):
        chunk = dict(index_obj["chunks"][int(idx)])
        chunk["score"] = float(similarities[int(idx)])
        chunk["rank"] = rank
        results.append(chunk)

    return results
