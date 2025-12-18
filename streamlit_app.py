from __future__ import annotations

import os

import pandas as pd
import streamlit as st

from app.config import CATALOG_PATH, INDEX_PATH
from app.data_loader import load_catalog
from app.recommender import RecommendationEngine, load_index


@st.cache_resource(show_spinner=True)
def load_engine() -> RecommendationEngine:
    """
    Load the recommendation engine once and reuse it across Streamlit reruns.
    """
    # Allow overriding via environment variables if needed.
    catalog_path = CATALOG_PATH
    index_path = INDEX_PATH
    if "CATALOG_PATH" in os.environ:
        catalog_path = CATALOG_PATH.__class__(os.environ["CATALOG_PATH"])
    if "INDEX_PATH" in os.environ:
        index_path = INDEX_PATH.__class__(os.environ["INDEX_PATH"])

    catalog = load_catalog(catalog_path)
    index = load_index(index_path)
    return RecommendationEngine(catalog=catalog, index=index)


def main() -> None:
    st.set_page_config(
        page_title="SHL Assessment Recommendation System",
        page_icon="🧠",
        layout="wide",
    )

    st.title("SHL Assessment Recommendation System")
    st.markdown(
        "Enter a natural language **query** or **job description** and get recommended "
        "SHL individual test solutions."
    )

    with st.sidebar:
        st.header("Settings")
        top_k = st.slider("Number of recommendations", min_value=1, max_value=10, value=10)

    query = st.text_area(
        "Query / Job Description",
        height=180,
        placeholder=(
            "E.g. I am hiring for Java developers who can also collaborate effectively with my "
            "business teams."
        ),
    )

    engine: RecommendationEngine | None = None
    if "engine_loaded" not in st.session_state:
        with st.spinner("Loading recommendation engine..."):
            engine = load_engine()
        st.session_state["engine_loaded"] = True
    else:
        engine = load_engine()

    if st.button("Get recommendations"):
        if not query.strip():
            st.warning("Please enter a query or job description.")
            return

        assert engine is not None
        with st.spinner("Computing recommendations..."):
            results = engine.recommend(query=query, top_k=top_k)

        if not results:
            st.info("No recommendations found. Try refining your query.")
            return

        rows = []
        for rank, rec in enumerate(results, start=1):
            a = rec.assessment
            rows.append(
                {
                    "Rank": rank,
                    "Assessment Name": a.name,
                    "URL": str(a.url),
                    "Score": round(rec.score, 3),
                    "Test Type": a.test_type or "",
                    "Category": a.category or "",
                }
            )

        df = pd.DataFrame(rows)
        st.subheader("Recommendations")
        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "URL": st.column_config.LinkColumn(
                    "URL",
                    help="Click to open the SHL assessment page in a new tab.",
                )
            },
        )


if __name__ == "__main__":
    main()


