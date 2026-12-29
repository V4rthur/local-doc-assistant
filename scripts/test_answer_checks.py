"""Offline checks for answer routing and Ollama wiring. No Ollama needed.

    python scripts/test_answer_checks.py
"""
import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

os.environ["OLLAMA_BASE_URL"] = "http://ollama-test:11434"
sys.path.insert(0, ".")

from src.agent import graders, nodes, prompts
from src.agent.graph import _decide_after_generation
from src.config import CFG
from src.indexing.vector_store import VectorStore

LATIN_Q = "Ish beruvchi haqida-chi?"

# Script slip: real bad answers from logs/audit.jsonl, then valid ones
for bad in ["Иш берувчи тўғрилошида манфияларiga ega.", "Иш берувchi haqida-chi?", "答案 xodim"]:
    assert nodes.has_script_slip(LATIN_Q, bad), bad
assert not nodes.has_script_slip(LATIN_Q, "Ish beruvchi quyidagi huquqlarga ega [1].")
assert not nodes.has_script_slip("Какие права у работника?", "Работник имеет право на отпуск [1].")
assert not nodes.has_script_slip(LATIN_Q, "")

# Each question gets the rule for its own language
for question, expected in [
    (LATIN_Q, "lotin alifbosida"),
    ("What are the rights of an employee?", "answer in English"),
    ("Какие права у работника?", "на русском"),
    ("Ходимнинг ҳуқуқлари нима?", "ўзбек тилида"),
]:
    assert expected in prompts.language_rule(question), question

# Routing: a slip is retried even with high confidence, then gives up at the cap
state = {"high_confidence": True, "script_ok": False, "generation_count": 1}
assert _decide_after_generation(state) == "generate"
state["generation_count"] = CFG.agent.max_generation_retries + 1
assert _decide_after_generation(state) == "finalize_gen_limit"
assert _decide_after_generation({"high_confidence": True, "script_ok": True}) == "finalize"
assert _decide_after_generation({"high_confidence": False, "script_ok": True}) == "grade_hallucination"
assert "answer" in nodes.finalize_gen_limit({"script_ok": False})
assert "answer" not in nodes.finalize_gen_limit({"script_ok": True})

# Rewritten follow-ups never take the high-confidence shortcut
chunks = [SimpleNamespace(score=0.95, chunk_id=str(i), content="", metadata={}) for i in range(3)]
state = {"original_query": LATIN_Q, "contextualized_query": LATIN_Q, "current_query": LATIN_Q, "retrieved": chunks}
assert nodes.grade_docs_node(state)["high_confidence"]
state["contextualized_query"] = "Ish beruvchining huquqlari nima?"
assert not nodes.grade_docs_node(state)["high_confidence"]

# The generator and answer grader get the contextualized question
state["relevant"] = chunks
with patch.object(nodes, "_generator_llm") as llm:
    llm.return_value.stream.return_value = [SimpleNamespace(content="Javob [1]")]
    assert nodes.generate_node(state)["script_ok"]
    assert state["contextualized_query"] in llm.return_value.stream.call_args.args[0]
# A Russian earlier question joined into the query must not switch off the Latin check
mixed = {**state, "contextualized_query": f"{LATIN_Q} (avvalgi savol: Какие права у работника?)"}
with patch.object(nodes, "_generator_llm") as llm:
    llm.return_value.stream.return_value = [SimpleNamespace(content="Работник имеет право")]
    assert not nodes.generate_node(mixed)["script_ok"]
with patch.object(graders, "grade_addresses") as grade:
    grade.return_value = SimpleNamespace(addresses="yes", reason="")
    nodes.grade_answer_node({**state, "answer": "Javob"})
    assert grade.call_args.args[0] == state["contextualized_query"]

# Grader uses its own config; every Ollama client honours OLLAMA_BASE_URL
with patch.object(CFG.models, "grader", "grader-model"):
    grader = graders._grader_llm()
assert (grader.model, grader.temperature, grader.num_predict) == ("grader-model", 0.0, 200)
with patch("chromadb.PersistentClient"):
    embedder = VectorStore()._embedder
for client in (grader, nodes._generator_llm(), embedder):
    assert client.base_url == os.environ["OLLAMA_BASE_URL"], client

print("All answer checks passed.")
