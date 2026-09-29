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

    # Verify required data assets exist before running
    assert os.path.exists("src/rag/data/policy_CLM-TEST-001.txt"), "Policy file missing"
    assert os.path.exists("src/rag/data/store.json"), "Vector store missing"

    # Execute the pipeline
    try:
        process_claim("CLM-TEST-001", str(mock_cv))
        pipeline_crashed = False
    except Exception as e:
        print(f"Pipeline crashed: {e}")
        pipeline_crashed = True

    assert pipeline_crashed is False
