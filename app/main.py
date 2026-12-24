from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from app.api.documents import router as documents_router

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="RAG Module 1: PDF Upload & Text Extraction",
    version="1.0.0",
    description="Upload PDFs, extract cleaned page-by-page text, and store structured JSON.",
)

app.include_router(documents_router)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
