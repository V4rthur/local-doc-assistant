"""Reproduce the agent flow outside Streamlit — for quick sanity checks.

Runs one query through the full pipeline and prints the answer + trace.
Use this whenever a change might have broken the graph, before restarting
Streamlit (which is slow).
"""
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agent.graph import build_graph
from src.agent.state import initial_state


def main():
    print("Building graph...")
    g = build_graph()

    print("Initializing state...")
    s = initial_state(
        "Xodimning huquqlari nima?",
        user_department="hr",
        user_clearance="internal",
    )
    print(f"State keys: {list(s.keys())}")
    print(f"original_query: {s.get('original_query')!r}")

    print("\nInvoking graph...")
    try:
        r = g.invoke(s)
        print(f"\nOK — answer length: {len(r.get('answer', ''))}")
        print(f"final_reason: {r.get('final_reason')}")
        print(f"sources: {len(r.get('relevant', []))}")
        print(f"rewrites: {r.get('rewrite_count', 0)}")
        print(f"generations: {r.get('generation_count', 0)}")
        print("\n--- Trace ---")
        for line in r.get("grader_notes", []):
            print(f"  {line}")
        print("\n--- Answer (first 500 chars) ---")
        print(r.get("answer", "")[:500])
    except Exception:
        print("\n=== TRACEBACK ===")
        traceback.print_exc()


if __name__ == "__main__":
    main()