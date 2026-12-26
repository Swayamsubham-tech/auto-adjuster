"""
Week 5, Day 1 — Unified Application Layer.
Orchestrates the handoff between Computer Vision findings and RAG policy decisions.
"""

import json
import os
import sys

# Tell Python where to find our RAG modules
sys.path.append(os.path.join(os.path.dirname(__file__), "rag"))

from rag.embedder import process_policy_document  # noqa: E402
from rag.generator import generate_adjuster_decision  # noqa: E402
from rag.pdf_loader import prepare_policy_text_file  # noqa: E402
from rag.retriever import load_vector_store, search_policy  # noqa: E402


def process_claim(claim_id, cv_damage_json_path, policy_path=None):
    print(f"\n{'='*50}")
    print(f"STARTING AUTOMATED CLAIM PROCESSING: {claim_id}")
    print(f"{'='*50}")

    with open(cv_damage_json_path, "r", encoding="utf-8") as f:
        cv_data = json.load(f)

    if cv_data.get("low_confidence_review_needed"):
        print("\nSTATUS: ROUTED TO HUMAN ADJUSTER")
        return {
            "claim_id": claim_id,
            "status": "ROUTED_TO_HUMAN",
            "reason": "Computer Vision pipeline reported low confidence.",
            "results": [],
        }

    raw_policy_file = policy_path or f"src/rag/data/policy_{claim_id}.txt"
    policy_file = prepare_policy_text_file(raw_policy_file)
    chunks = process_policy_document(policy_file)
    vectors = load_vector_store("src/rag/data/store.json")

    results = []
    print("\n--- ANALYZING DAMAGES ---")
    for i, finding in enumerate(cv_data.get("damage_findings", [])):
        part = finding.get("part", "unknown part")
        damage = finding.get("damage_type", "unknown damage")
        confidence = finding.get("confidence_tier", "unknown")
        cv_query = f"{damage} on the {part}"

        print(f"\nFinding {i+1}: {cv_query.upper()} (Confidence: {confidence})")

        matched_rules = search_policy(cv_query, vectors, chunks, top_k=1)
        if matched_rules:
            rule = matched_rules[0]
            decision = generate_adjuster_decision(cv_query, rule)
        else:
            rule = "No matching policy clause found."
            decision = "REQUIRES MANUAL REVIEW. No matching policy clauses found."

        print(f"AI DECISION: {decision}")
        results.append(
            {
                "part": part,
                "damage_type": damage,
                "confidence_tier": confidence,
                "matched_rule": rule,
                "decision": decision,
            }
        )

    print(f"\n{'='*50}")
    print("CLAIM PROCESSING COMPLETE")
    print(f"{'='*50}\n")

    return {"claim_id": claim_id, "status": "COMPLETED", "results": results}


if __name__ == "__main__":
    mock_cv_output = "src/mock_cv_output.json"
    with open(mock_cv_output, "w", encoding="utf-8") as f:
        json.dump(
            {
                "claim_id": "CLM-TEST-001",
                "low_confidence_review_needed": False,
                "damage_findings": [
                    {
                        "part": "front bumper",
                        "damage_type": "dent",
                        "confidence_tier": "high",
                    },
                    {
                        "part": "headlight",
                        "damage_type": "shattered lens",
                        "confidence_tier": "medium",
                    },
                ],
            },
            f,
            indent=4,
        )

    process_claim("CLM-TEST-001", mock_cv_output)
