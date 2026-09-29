# Auto-Adjuster (AI Insurance Claim Processor)

An end-to-end automated pipeline that ingests auto damage findings from a Computer Vision model, retrieves exact insurance policy rules using a Retrieval-Augmented Generation (RAG) system, and generates automated coverage decisions via a Large Language Model (LLM).

## Architecture

* **Computer Vision Layer:** Detects vehicle damage and outputs structured JSON (mocked for MVP).
* **Intelligence Layer (RAG):** 
  * **Embedder:** Utilizes the HuggingFace Inference API (`all-MiniLM-L6-v2`) to generate 384-dimensional text vectors.
  * **Vector Store:** Implements a pure Python Euclidean distance search and JSON storage. (Designed to completely bypass Windows Smart App Control blocks on compiled C++ FAISS binaries).
  * **Generator:** Uses the Zephyr-7b-beta Cloud LLM to synthesize final adjuster decisions, with a deterministic fallback for API rate-limits.
* **Unified Application Layer:** The `src/main.py` entry point that orchestrates the handoff from CV findings to the AI Adjuster.

## Usage

**Run the Unified Pipeline:**
```bash
python src/main.py
pytest tests/
