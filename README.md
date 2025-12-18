## SHL Assessment Recommendation System (Gen AI Assignment)

This project implements the SHL Generative AI take‑home assignment: an assessment recommendation system that, given a natural‑language query or job description (JD), returns the most relevant SHL **individual test solutions**.

The solution includes:
- **Data ingestion**: crawl or ingest SHL product catalog and normalize it into a catalog file.
- **Embedding & retrieval**: build a semantic index over assessments using sentence embeddings.
- **API**: FastAPI backend with `/health` and `/recommend` endpoints.
- **Web UI**: Simple web frontend to submit queries and view recommendations in a table.
- **Evaluation & submission**: Scripts to compute Mean Recall@10 on the provided train set and to generate a CSV submission for the unlabeled test set.

### 1. Setup

- **Prerequisites**:
  - Python 3.10+ recommended.
  - Internet access (required once to crawl SHL catalog and download embedding model).

```bash
cd /Users/shreyansh_gupta/Desktop/SIH-Aaaignment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Data ingestion: crawl SHL assessment catalog

This step fetches SHL product pages and creates a normalized JSON catalog of assessments.

```bash
python -m scripts.crawl_catalog --out data/catalog.json
```

Notes:
- The crawler starts from SHL’s product catalog URL and follows links that look like product pages.
- It attempts to ignore non‑assessment or job‑solution pages, but you can refine the logic in `scripts/crawl_catalog.py` if needed.
- Ensure the resulting catalog contains **at least ~377 individual test solutions**, as per the assignment.

### 3. Build the embedding index

Using the crawled catalog, build a dense vector index for retrieval.

```bash
python -m scripts.build_index \
  --catalog data/catalog.json \
  --index data/index.npz
```

This will:
- Load each assessment from `data/catalog.json`.
- Construct a descriptive text from its fields.
- Embed all assessments using a sentence‑transformer model.
- Save `data/index.npz` containing `embeddings` and `ids`.

### 4. Run the API and web application

Start the FastAPI app (API + simple web UI):

```bash
uvicorn app.main:app --reload
```

Then open `http://127.0.0.1:8000/` in your browser.

- The root page exposes a small UI:
  - Enter a **query** or **JD text**.
  - Optionally change the number of results (1–10).
  - See recommended assessments in a table (name + URL + score).
- API endpoints:
  - `GET /health` → `{ "status": "ok" }`
  - `POST /recommend` → JSON body `{ "query": "...", "top_k": 10 }`, response includes the original query and a list of recommendations with assessment metadata and scores.

### 5. Evaluation and CSV submission

The provided Excel file `Gen_AI Dataset.xlsx` contains:
- **Train-Set** sheet: labeled pairs of `(Query, Assessment_url)` for 10 queries.
- **Test-Set** sheet: 9 unlabeled queries.

Run evaluation and generate submission:

```bash
python -m scripts.evaluate \
  --excel "Gen_AI Dataset.xlsx" \
  --catalog data/catalog.json \
  --index data/index.npz \
  --submission submissions/predictions.csv \
  --k 10
```

This script will:
- Compute **Mean Recall@10** on the labeled train set.
- Produce `submissions/predictions.csv` with columns:
  - `Query`
  - `Assessment_url`
- The CSV format matches the Appendix 3 specification (multiple rows per query, one per recommended URL).

### 6. Configuration

Key configuration values are defined in `app/config.py` and can be overridden via environment variables:

- **Paths**:
  - `CATALOG_PATH` (default: `data/catalog.json`)
  - `INDEX_PATH` (default: `data/index.npz`)
  - `EXCEL_DATASET_PATH` (default: `Gen_AI Dataset.xlsx`)
- **Embedding model**:
  - `EMBEDDING_MODEL` (default: `sentence-transformers/all-MiniLM-L6-v2`)
- **Top‑K limits**:
  - `DEFAULT_TOP_K` (default: `10`)
  - `MIN_TOP_K` (default: `1`)
  - `MAX_TOP_K` (default: `10`)

### 7. Files and structure

- **Core app**:
  - `app/main.py` – FastAPI app, routes, and web UI.
  - `app/models.py` – Pydantic models for assessments and API schemas.
  - `app/embedding.py` – Sentence‑transformer wrapper and singleton loader.
  - `app/recommender.py` – Recommendation engine using dense retrieval.
  - `app/data_loader.py` – Catalog load/save helpers.
  - `app/config.py` – Paths and configuration defaults.
  - `app/templates/index.html` – Basic frontend page.
  - `app/static/style.css` – Simple styling for the UI.
- **Scripts**:
  - `scripts/crawl_catalog.py` – Crawl SHL catalog and build `catalog.json`.
  - `scripts/build_index.py` – Build `index.npz` from `catalog.json`.
  - `scripts/evaluate.py` – Evaluate Recall@K and generate submission CSV from `Gen_AI Dataset.xlsx`.

All code is written to be **modular, testable, and extendable**, so you can iterate on the embedding model, prompt engineering, or re‑ranking logic without changing the overall pipeline.


