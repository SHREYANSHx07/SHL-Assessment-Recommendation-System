from __future__ import annotations

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from .config import BASE_DIR, DEFAULT_TOP_K
from .models import RecommendRequest, RecommendResponse
from .recommender import get_engine


app = FastAPI(
    title="SHL Assessment Recommendation System",
    description=(
        "Recommendation engine for SHL individual test solutions, "
        "backed by dense retrieval over the product catalog."
    ),
    version="1.0.0",
)


templates = Jinja2Templates(directory=str(BASE_DIR / "app" / "templates"))
static_dir = BASE_DIR / "app" / "static"
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/health")
async def health() -> dict:
    """
    Simple health check endpoint to verify the API is running.
    """
    return {"status": "ok"}


@app.post("/recommend", response_model=RecommendResponse)
async def recommend(payload: RecommendRequest) -> RecommendResponse:
    """
    Recommend relevant SHL assessments for a natural-language query or JD text.
    """
    try:
        engine = get_engine()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    top_k = payload.top_k or DEFAULT_TOP_K
    results = engine.recommend(query=payload.query, top_k=top_k)
    return RecommendResponse(query=payload.query, results=results)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    """
    Minimal web UI for interactive querying of the recommendation engine.
    """
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "default_top_k": DEFAULT_TOP_K,
        },
    )


__all__ = ["app"]


