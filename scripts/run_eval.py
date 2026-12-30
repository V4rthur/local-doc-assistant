"""Run ragas evaluation over the agent using a golden Q&A set.

Usage:
    python scripts/run_eval.py evals/golden_qa_full.json

For each question:
  1. Run the agent (contextualize -> retrieve -> grade -> generate)
  2. Collect: answer, retrieved contexts, retrieval hit
  3. Feed all to ragas
  4. Print metric averages

Metrics computed:
  - Faithfulness: does the answer stick to retrieved sources?
  - Answer relevancy: does the answer address the question?
  - Context precision: are retrieved chunks relevant?
  - Context recall: does retrieval cover the reference answer?
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets import Dataset
from langchain_ollama import ChatOllama, OllamaEmbeddings
from ragas import evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
)
from ragas.run_config import RunConfig

from src.config import CFG, OLLAMA_BASE_URL
from src.agent.graph import build_graph
from src.agent.state import initial_state


def run_agent_on_question(graph, q: dict) -> dict:
    """Run one question through the agent, return everything ragas needs."""
    state = initial_state(
        query=q["question"],
        user_department=q.get("department", "general"),
        user_clearance=q.get("clearance", "internal"),
    )
    t0 = time.time()
    result = graph.invoke(state)
    elapsed = time.time() - t0

    contexts = [c.content for c in result.get("relevant", [])]
    sources = [c.metadata.get("filename", "?") for c in result.get("relevant", [])]

    hit = q.get("expected_source_file") in sources if q.get("expected_source_file") else None

    return {
        "question": q["question"],
        "answer": result.get("answer", ""),
        "contexts": contexts if contexts else [""],  # ragas needs non-empty list
        "ground_truth": q["reference_answer"],
        "elapsed": elapsed,
        "sources": sources,
        "hit": hit,
    }


def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/run_eval.py <golden_qa.json>")
        sys.exit(1)

    golden_path = Path(sys.argv[1])
    with open(golden_path, encoding="utf-8") as f:
        golden = json.load(f)

    print(f"Loaded {len(golden)} questions from {golden_path}")
    print("Building agent...")
    graph = build_graph()

    # Cache agent runs to disk — reuse when tweaking ragas config
    cache_path = golden_path.with_suffix(".agent_runs.json")
    if cache_path.exists():
        print(f"Loading cached agent runs from {cache_path}")
        with open(cache_path, encoding="utf-8") as f:
            rows = json.load(f)
    else:
        print("\nRunning agent on each question...")
        rows = []
        for i, q in enumerate(golden, 1):
            print(f"  [{i}/{len(golden)}] {q['question'][:60]}...")
            row = run_agent_on_question(graph, q)
            rows.append(row)
            hit_str = "✓" if row["hit"] else ("✗" if row["hit"] is False else "?")
            print(f"    → {row['elapsed']:.1f}s, {len(row['contexts'])} sources, hit={hit_str}")

        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)
        print(f"Cached agent runs to {cache_path}")

    # Build ragas dataset
    ragas_data = {
        "question": [r["question"] for r in rows],
        "answer": [r["answer"] for r in rows],
        "contexts": [r["contexts"] for r in rows],
        "ground_truth": [r["ground_truth"] for r in rows],
    }
    ds = Dataset.from_dict(ragas_data)

    # Configure ragas to use Ollama for its own grading
    ollama_llm = ChatOllama(
        model=CFG.models.grader,
        temperature=0.0,
        num_predict=500,       # increased — ragas needs longer JSON
        num_ctx=4096,
        keep_alive="10m",
        format="json",         # NEW — force JSON output
        base_url=OLLAMA_BASE_URL,
    )
    ollama_emb = OllamaEmbeddings(model=CFG.models.embedder, base_url=OLLAMA_BASE_URL)

    ragas_llm = LangchainLLMWrapper(ollama_llm)
    ragas_emb = LangchainEmbeddingsWrapper(ollama_emb)

    metrics = [
        Faithfulness(llm=ragas_llm),
        AnswerRelevancy(llm=ragas_llm, embeddings=ragas_emb),
        ContextPrecision(llm=ragas_llm),
        ContextRecall(llm=ragas_llm),
    ]

    run_config = RunConfig(
        timeout=600,          # 10 min per call (was 180s default)
        max_workers=1,        # SERIAL calls — no Ollama contention
        max_retries=3,
        max_wait=60,
    )   

    print("\nRunning ragas evaluation (serial, this will be slow but reliable)...")
    result = evaluate(
        ds,
        metrics=metrics,
        llm=ragas_llm,
        embeddings=ragas_emb,
        run_config=run_config,
    )

    print("\n" + "=" * 60)
    print("Results:")
    print("=" * 60)
    print(result)

    # Retrieval hit rate (our own metric, not ragas)
    checked = [r for r in rows if r["hit"] is not None]
    if checked:
        hit_rate = sum(r["hit"] for r in checked) / len(checked)
        print(f"\nRetrieval hit rate (expected doc appeared): {hit_rate:.1%} ({sum(r['hit'] for r in checked)}/{len(checked)})")

    avg_elapsed = sum(r["elapsed"] for r in rows) / len(rows)
    print(f"Avg query latency: {avg_elapsed:.1f}s")

    # Save
    out_path = golden_path.with_suffix(".results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "rows": rows,
            "ragas": {k: float(v) if hasattr(v, "item") else v for k, v in result._repr_dict.items()} if hasattr(result, "_repr_dict") else str(result),
        }, f, ensure_ascii=False, indent=2)
    print(f"\nSaved details to {out_path}")


if __name__ == "__main__":
    main()