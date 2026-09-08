# GreenGrid AI — Clean-Energy RAG Assistant (Working Prototype)

A small, runnable Retrieval-Augmented Generation (RAG) system built for the
**1M1B AI for Sustainability Virtual Internship** final project (SDG 7 —
Affordable and Clean Energy).

It answers plain-language questions about rooftop solar subsidies, appliance
efficiency ratings, and campus energy-audit recommendations — grounded in a
set of source documents, with every answer citing exactly which document and
section it came from.

## Why this design

- **Fully runnable with zero setup cost.** Retrieval uses TF-IDF + cosine
  similarity (`scikit-learn`) instead of a downloaded embedding model, so it
  works offline with no API keys and no large downloads — good for a
  reviewer to clone and run in under a minute.
- **Real LLM path is built in, not simulated.** If you set `ANTHROPIC_API_KEY`
  in your environment (and `pip install anthropic`), the same pipeline calls
  Claude to generate the final answer from the retrieved context, with a
  system prompt that forces it to answer only from that context. Without a
  key, it falls back to an offline extractive composer so the retrieval +
  citation behavior is still fully demonstrable.
- **Every answer is grounded and cited.** No answer is generated without
  first retrieving supporting passages, and every response lists the exact
  source file and section it drew from.

## Project structure

```
greengrid-rag/
├── documents/                       # source knowledge base (sample data — see note below)
│   ├── rooftop_solar_subsidy_scheme.txt
│   ├── appliance_star_rating_guide.txt
│   └── campus_energy_audit_summary.txt
├── greengrid_rag.py                 # ingestion, chunking, TF-IDF index, retrieval, generation
├── demo.py                          # scripted run over sample questions (use this for your demo video/screenshots)
├── requirements.txt
└── README.md
```

> **Note on the sample documents:** the three `.txt` files in `documents/`
> are original reference content written for this demo (not copied from any
> real government portal), so the prototype is self-contained and safe to
> share publicly. For a real deployment, swap these for the actual scheme
> PDFs / guides you want to index — the ingestion pipeline works on any
> plain-text extraction of those documents.

## Setup

```bash
pip install -r requirements.txt
```

## Run the interactive demo

```bash
python greengrid_rag.py
```

Then type questions like:
- "Is my hostel block eligible for a rooftop solar subsidy, and what documents do I need?"
- "What's the difference in electricity use between a standard ceiling fan and a 5-star BLDC fan?"
- "What did the campus energy audit recommend for common-area lighting?"

## Run the scripted demo (for your submission's screenshots/video)

```bash
python demo.py
```

This runs four fixed questions — including one deliberately out-of-scope
question ("subsidy for an electric car?") — and prints the retrieved chunks
and the grounded answer for each, so a reviewer can see retrieval, grounding,
and citation happening end to end.

## Enabling real LLM-generated answers

```bash
pip install anthropic
export ANTHROPIC_API_KEY=your_key_here
python greengrid_rag.py
```

With the key set, `greengrid_rag.answer()` sends the retrieved passages to
Claude with a strict "answer only from this context" system prompt, and
still appends the citation list to the response.

## How this maps to the project pitch

| Pitch deck concept | Code |
|---|---|
| Source documents | `documents/*.txt` |
| Chunk & embed | `load_and_chunk_documents()` + `TfidfVectorizer` in `greengrid_rag.py` |
| Vector store | `GreenGridIndex.matrix` |
| Retriever | `GreenGridIndex.retrieve()` |
| LLM + prompt | `generate_answer_with_claude()` |
| Grounded answer | `generate_answer_extractive()` (offline) / Claude response (online), both with citations |

## Known limitations (honest, for the submission write-up)

- TF-IDF retrieval is lexical, not semantic — it can occasionally surface a
  weakly-related chunk for an out-of-scope question (see Q4 in `demo.py`)
  instead of cleanly saying "not found." A production version would add a
  similarity-score cutoff and/or swap in real sentence embeddings.
- The offline extractive answer mode is a simple sentence-ranking composer,
  not a true language model — it's there so the pipeline is demonstrable
  without any API key. The Claude-backed path is the "real" generation mode.
- The sample knowledge base is three short reference documents; a real
  deployment would index full scheme PDFs and BEE guides via a proper text
  extraction step (e.g. the `pdf` skill / `pdfplumber`).

## Author

Keshav Aggarwal — Thapar Institute of Engineering & Technology (TIET), Patiala
1M1B AI for Sustainability Virtual Internship (IBM SkillsBuild & AICTE)
