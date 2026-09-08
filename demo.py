"""
Scripted demo for GreenGrid AI — runs a fixed set of realistic questions through
the pipeline and prints the retrieved sources + grounded answer for each.

This is the script to run (and screen-record) for the 1M1B project submission's
"screenshots / demo" requirement.
"""

from greengrid_rag import build_index, answer

SAMPLE_QUESTIONS = [
    "Is my hostel block eligible for a rooftop solar subsidy, and what documents do I need?",
    "What's the difference in electricity use between a standard ceiling fan and a 5-star BLDC fan?",
    "What did the campus energy audit recommend for common-area lighting?",
    "Can I get a subsidy for an electric car?",  # intentionally out-of-scope, to show honest "not found" behaviour
]


def main():
    index = build_index()
    print(f"Indexed {len(index.chunks)} chunks from {len(set(c.source for c in index.chunks))} source documents.\n")
    print("=" * 78)

    for i, q in enumerate(SAMPLE_QUESTIONS, start=1):
        print(f"\nQ{i}: {q}\n")
        retrieved = index.retrieve(q, top_k=3)
        print(f"Retrieved {len(retrieved)} relevant chunk(s):")
        for r in retrieved:
            print(f"  - [{r.score:.3f}] {r.chunk.source} | {r.chunk.section}")
        print("\nAnswer:")
        print(answer(q, index))
        print("\n" + "=" * 78)


if __name__ == "__main__":
    main()
