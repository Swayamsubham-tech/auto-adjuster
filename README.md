# Auto-Adjuster (AI Insurance Claim Processor)

An end-to-end multimodal pipeline that ingests car walkaround videos, damage photos, or Computer Vision JSON findings, retrieves matching insurance policy clauses from PDF/TXT policies via RAG, and generates automated coverage decisions in a Streamlit web interface.

## Architecture (v2.0.0)

* **Computer Vision Layer (`src/cv/detector.py`):**
  * Samples key frames from car walkaround videos (`.mp4`, `.mov`, `.avi`, `.mkv`) using `ffmpeg` or OpenCV, or reads single damage photos (`.jpg`, `.png`).
  * Sends frames to the Hugging Face Inference Router Vision-Language Model (`Qwen2.5-VL-7B-Instruct`) to output structured damage JSON, with a deterministic fallback when offline or when `HF_TOKEN` is unset.
* **Intelligence Layer (`src/rag/`):**
  * **PDF Loader (`pdf_loader.py`):** Extracts text from multi-page `.pdf` insurance policies using `pypdf`.
  * **Embedder (`embedder.py`):** Generates 384-dimensional text vectors via Hugging Face (`all-MiniLM-L6-v2`).
  * **Vector Store (`vectorstore.py` / `retriever.py`):** Pure Python Euclidean distance search and JSON storage (bypasses Windows Application Control DLL blocks on C++ FAISS binaries).
  * **Generator (`generator.py`):** Synthesizes final adjuster decisions via Cloud LLM with a deterministic fallback.
* **Application & UI Layer (`src/main.py`, `src/app.py`):**
  * Orchestrates the end-to-end claim pipeline and exposes an interactive Streamlit web app for uploading videos/photos, CV JSONs, and policy PDFs.

## Usage

**Launch the Streamlit Web App (with Live CV):**
```bash
export HF_TOKEN="your_hf_token_here"
streamlit run src/app.py
```

**Run the CLI Pipeline:**
```bash
python src/main.py
```

**Run the Test Suite:**
```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/
```
