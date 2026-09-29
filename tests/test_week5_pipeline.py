import os
import sys
import json

# Add both the root directory and the 'src' directory to Python's path
root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(root_path)
sys.path.append(os.path.join(root_path, "src"))

from src.main import process_claim  # noqa: E402


def test_end_to_end_pipeline(tmp_path):
    """Smoke test to ensure the unified RAG pipeline executes without crashing."""
    mock_cv = tmp_path / "mock_cv.json"
    mock_cv.write_text(
        json.dumps(
            {
                "claim_id": "CLM-TEST-001",
                "low_confidence_review_needed": False,
                "damage_findings": [
                    {
                        "part": "front bumper",
                        "damage_type": "dent",
                        "confidence_tier": "high",
                    }
                ],
            }
        )
    )

    # Dynamically generate required data assets to prevent CI missing file errors
    os.makedirs("src/rag/data", exist_ok=True)

    policy_path = "src/rag/data/policy_CLM-TEST-001.txt"
    with open(policy_path, "w", encoding="utf-8") as f:
        f.write(
            "Dents and scratches on the front bumper are covered subject "
            "to a rupees 500 deductible."
        )

    store_path = "src/rag/data/store.json"
    with open(store_path, "w", encoding="utf-8") as f:
        # Mock a single 384-dimensional vector so the pure Python search doesn't crash
        json.dump([[0.1] * 384], f)

    assert os.path.exists(policy_path), "Policy file missing"
    assert os.path.exists(store_path), "Vector store missing"

    # Execute the pipeline
    try:
        process_claim("CLM-TEST-001", str(mock_cv))
        pipeline_crashed = False
    except Exception as e:
        print(f"Pipeline crashed: {e}")
        pipeline_crashed = True

    assert pipeline_crashed is False
