"""
GreenGrid AI — a small, working Retrieval-Augmented Generation (RAG) prototype
for clean-energy Q&A, built for the 1M1B AI for Sustainability internship project.

What this actually does (no hand-waving):
  1. Loads a folder of plain-text source documents.
  2. Splits each document into overlapping chunks with source + section metadata.
  3. Builds a TF-IDF vector index over the chunks (scikit-learn), so retrieval
     runs fully offline with no external model downloads or API calls.
  4. For a user question, retrieves the top-k most relevant chunks by cosine
     similarity.
  5. Produces a grounded answer:
       - If ANTHROPIC_API_KEY is set in the environment, it calls the Claude
         API with a prompt that instructs the model to answer ONLY from the
         retrieved chunks and to cite them — this is the "real LLM" path.
       - Otherwise, it falls back to a deterministic extractive composer that
         stitches the most relevant sentences from the retrieved chunks into
         an answer, so the pipeline is fully demonstrable with zero API keys.
  Every answer — in either mode — carries a citation back to the exact source
  file and section it came from.

Run `python greengrid_rag.py` for an interactive demo, or `python demo.py`
for a scripted run over a few sample questions.
"""

from __future__ import annotations

import os
import re
import glob
import json
import textwrap
from dataclasses import dataclass, field
from typing import List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DOCS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "documents")


# --------------------------------------------------------------------------
# 1. Data model
# --------------------------------------------------------------------------

@dataclass
class Chunk:
    text: str
    source: str          # filename
    section: str          # section heading this chunk falls under
    chunk_id: int


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float


# --------------------------------------------------------------------------
# 2. Ingestion + chunking
# --------------------------------------------------------------------------

def load_and_chunk_documents(docs_dir: str = DOCS_DIR, max_words: int = 90) -> List[Chunk]:
    """Read every .txt file in docs_dir and split it into section-aware chunks.

    Splitting rule: each source file is organised into "Section N: Title"
    blocks. We chunk within each section (so a chunk never straddles two
    sections), further splitting long sections into ~max_words pieces so
    retrieval stays precise.
    """
    chunks: List[Chunk] = []
    chunk_id = 0

    for path in sorted(glob.glob(os.path.join(docs_dir, "*.txt"))):
        source = os.path.basename(path)
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read()

        # Split on "Section N: ..." headings, keeping the heading with its body.
        parts = re.split(r"\n(?=Section \d+:)", raw.strip())
        for part in parts:
            part = part.strip()
            if not part:
                continue
            heading_match = re.match(r"(Section \d+:[^\n]*)\n?(.*)", part, re.S)
            if heading_match:
                section = heading_match.group(1).strip()
                body = heading_match.group(2).strip()
            else:
                section = "Preamble"
                body = part

            words = body.split()
            if not words:
                continue

            # Sub-chunk long sections into ~max_words pieces.
            for i in range(0, len(words), max_words):
                piece = " ".join(words[i:i + max_words])
                chunks.append(Chunk(text=piece, source=source, section=section, chunk_id=chunk_id))
                chunk_id += 1

    return chunks


# --------------------------------------------------------------------------
# 3. Index + retrieval (TF-IDF, fully offline)
# --------------------------------------------------------------------------

class GreenGridIndex:
    def __init__(self, chunks: List[Chunk]):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform([c.text for c in chunks])

    def retrieve(self, query: str, top_k: int = 3) -> List[RetrievedChunk]:
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.matrix).flatten()
        top_idx = np.argsort(sims)[::-1][:top_k]
        return [RetrievedChunk(chunk=self.chunks[i], score=float(sims[i])) for i in top_idx if sims[i] > 0]


# --------------------------------------------------------------------------
# 4. Answer generation
# --------------------------------------------------------------------------

def _format_citations(retrieved: List[RetrievedChunk]) -> str:
    seen = []
    for r in retrieved:
        tag = f"{r.chunk.source} — {r.chunk.section}"
        if tag not in seen:
            seen.append(tag)
    return "\n".join(f"  [{i+1}] {tag}" for i, tag in enumerate(seen))


def generate_answer_with_claude(query: str, retrieved: List[RetrievedChunk]) -> str:
    """Real-LLM path: calls the Anthropic API, grounded strictly in retrieved context.

    Requires ANTHROPIC_API_KEY to be set in the environment and the `anthropic`
    package installed (`pip install anthropic`).
    """
    import anthropic  # imported lazily so the offline path never needs it

    context = "\n\n".join(
        f"[Source: {r.chunk.source} | {r.chunk.section}]\n{r.chunk.text}" for r in retrieved
    )
    system_prompt = (
        "You are GreenGrid AI, a clean-energy assistant. Answer the user's question "
        "using ONLY the provided context. If the context does not contain the answer, "
        "say so explicitly rather than guessing. Keep the answer concise and practical, "
        "and end with a 'Sources:' line naming the source file(s) and section(s) you used."
    )
    client = anthropic.Anthropic()
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=500,
        system=system_prompt,
        messages=[{"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}],
    )
    return "".join(block.text for block in response.content if block.type == "text")


def generate_answer_extractive(query: str, retrieved: List[RetrievedChunk]) -> str:
    """Offline fallback path: no API key needed.

    Composes an answer out of the most relevant sentences from the retrieved
    chunks (extractive summarisation), so the retrieval + grounding + citation
    behaviour of the pipeline is fully demonstrable without any external call.
    """
    if not retrieved:
        return (
            "I couldn't find anything in the indexed documents that answers this. "
            "Try rephrasing, or this may be outside the scope of what's currently indexed."
        )

    query_terms = set(re.findall(r"\w+", query.lower()))
    lines = ["Here's what the indexed documents say:\n"]

    for r in retrieved:
        sentences = re.split(r"(?<=[.!?])\s+", r.chunk.text)
        # Rank sentences within the chunk by keyword overlap with the query.
        scored = sorted(
            sentences,
            key=lambda s: len(query_terms & set(re.findall(r"\w+", s.lower()))),
            reverse=True,
        )
        best = scored[0] if scored else r.chunk.text
        lines.append(f"• {best.strip()}")

    lines.append("\nSources:")
    lines.append(_format_citations(retrieved))
    return "\n".join(lines)


def answer(query: str, index: GreenGridIndex, top_k: int = 3) -> str:
    retrieved = index.retrieve(query, top_k=top_k)
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            body = generate_answer_with_claude(query, retrieved)
            citations = _format_citations(retrieved)
            return f"{body}\n\n(Retrieved from:\n{citations})" if citations else body
        except Exception as exc:  # falls back gracefully if the API path fails
            print(f"[info] Falling back to offline mode ({exc})")
    return generate_answer_extractive(query, retrieved)


# --------------------------------------------------------------------------
# 5. CLI
# --------------------------------------------------------------------------

def build_index() -> GreenGridIndex:
    chunks = load_and_chunk_documents()
    return GreenGridIndex(chunks)


def main():
    index = build_index()
    mode = "Claude API (grounded generation)" if os.environ.get("ANTHROPIC_API_KEY") else "offline extractive"
    print(f"GreenGrid AI — {len(index.chunks)} chunks indexed from {DOCS_DIR}")
    print(f"Generation mode: {mode}")
    print("Type a question (or 'quit' to exit).\n")
    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not query or query.lower() in {"quit", "exit"}:
            break
        print("\nGreenGrid AI:")
        print(textwrap.indent(answer(query, index), "  "))
        print()


if __name__ == "__main__":
    main()
