"""Run end-to-end RAG evaluation on the 50 Q&A dataset."""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ingest import ingest_files
from src.qa import generate_answer
from src.retriever import HybridRetriever


def main() -> int:
    uploads_dir = PROJECT_ROOT / "data" / "uploads"
    eval_path = PROJECT_ROOT / "eval" / "qa_dataset.json"
    results_path = PROJECT_ROOT / "eval" / "eval_results.json"

    doc_paths = sorted(
        p for p in uploads_dir.iterdir() if p.suffix.lower() in {".pdf", ".md", ".markdown"}
    )
    if not doc_paths:
        print("No documents found in data/uploads/.")
        return 1

    retriever = HybridRetriever()
    chunks = ingest_files(doc_paths)
    retriever.index_chunks(chunks, reset=True)
    print(f"Indexed {len(chunks)} chunks from {len(doc_paths)} documents.")

    dataset = json.loads(eval_path.read_text(encoding="utf-8"))
    results = []
    retrieval_hits = 0
    in_scope_total = 0
    answer_hits = 0

    for item in dataset:
        q = item["question"]
        expected_source = item["expected_source"]
        expected_kws = item["expected_keywords"]

        contexts = retriever.search(q, final_top_k=5)
        retrieved_sources = [c["source"] for c in contexts]

        if expected_source is not None:
            in_scope_total += 1
            if expected_source in retrieved_sources:
                retrieval_hits += 1

        answer = generate_answer(q, contexts)
        ans_lower = answer.lower()
        kw_match = any(kw.lower() in ans_lower for kw in expected_kws)
        if kw_match:
            answer_hits += 1

        results.append(
            {
                "id": item["id"],
                "question": q,
                "expected_source": expected_source,
                "retrieved_sources": retrieved_sources,
                "answer": answer,
                "keyword_match": kw_match,
            }
        )
        print(f"[{item['id']:02d}/{len(dataset)}] match={kw_match} | {q[:55]}")

    summary = {
        "total_questions": len(dataset),
        "in_scope_questions": in_scope_total,
        "retrieval_hit_rate": round(retrieval_hits / max(in_scope_total, 1), 4),
        "answer_accuracy": round(answer_hits / max(len(dataset), 1), 4),
    }
    results_path.write_text(
        json.dumps({"summary": summary, "results": results}, indent=2),
        encoding="utf-8",
    )
    print("\nSummary:", json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
