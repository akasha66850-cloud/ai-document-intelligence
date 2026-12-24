# RAG Pipeline — Modules 1–5 + Scanned Page OCR

1. **Module 1**: PDF upload, validation, column-aware extraction, light cleaning, and structured JSON persistence.
2. **OCR Support**: Automatic Tesseract OCR (`300 DPI`, `eng+tam`, OSD orientation detection) for scanned (`needs_ocr`) pages, plus manual **Run OCR** retry.
3. **Module 2**: Recursive token-aware text chunking (`tiktoken`) with page citation spans.
4. **Module 3**: Local `BAAI/bge-m3` embeddings + persistent ChromaDB vector storage.
5. **Module 4**: Grounded answer generation via Groq (`openai/gpt-oss-120b`) with citations.
6. **Module 5**: Conversational follow-up question rewriting and Streamlit chat UI.

## Tesseract OCR Setup (Local)

The OCR service requires **Tesseract** plus the **English (`eng`)**, **Tamil (`tam`)**, and **Orientation/Script Detection (`osd`)** traineddata files.

### Windows
1. Install Tesseract from UB Mannheim: https://github.com/UB-Mannheim/tesseract/wiki
2. During installation, expand **Additional language data** and select **Tamil (`tam`)** and **Orientation and script detection (`osd`)** (English `eng` is included by default).
3. Ensure `C:\Program Files\Tesseract-OCR` is on your `PATH` (or set `TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe` in `.env`).

### Linux (Ubuntu / Debian)
```bash
sudo apt-get update
sudo apt-get install -y tesseract-ocr tesseract-ocr-eng tesseract-ocr-tam tesseract-ocr-osd
```

### macOS (Homebrew)
```bash
brew install tesseract tesseract-lang
```
(`tesseract-lang` installs `eng`, `tam`, `osd`, and additional language packs.)

### Verify Installed Packs
```bash
tesseract --list-langs
```
Ensure `eng`, `tam`, and `osd` are listed.

## OCR Page Limit Policy
- Per-user OCR usage (`OCR_USER_PAGE_LIMIT`, default `50`) is counted **per OCR page attempt** and persisted in `data/ocr_usage.json`.
- Deleting a document does **not** reset the counter.
- Counters reset automatically at the start of each **UTC calendar month** (`YYYY-MM`).
- When the limit is reached during upload, the document is still saved and remaining scanned pages stay marked `needs_ocr=True`.

## Setup & Run

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Configure environment
cp .env.example .env
# Add GROQ_API_KEY=... to .env

# 3. Start the Streamlit UI
streamlit run streamlit_app.py
```

Open **http://localhost:8501** in your browser.

### Docker
```bash
docker build -t rag-pipeline .
docker run -p 8501:8501 --env-file .env rag-pipeline
```

## Run Tests

```bash
pytest -v
```
