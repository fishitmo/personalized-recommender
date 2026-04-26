"""
Local Streamlit UI — replaces the Hopsworks-connected streamlit_app.py.

Original (streamlit_app.py) connects to:
  - Hopsworks Feature Store (articles feature view for images)
  - KServe query deployment  (generates query embeddings + retrieves candidates)
  - KServe ranking deployment (scores candidates, returns ranked list)

Here, a single POST /predict call to the local FastAPI server replaces all
three Hopsworks API calls.  The page layout and visual design mirror the original.

Usage
-----
  uv run streamlit run streamlit_app_local.py
  # custom API URL:
  API_URL=http://my-server:8000 uv run streamlit run streamlit_app_local.py
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import httpx
import pandas as pd
import streamlit as st

# ── Configuration ─────────────────────────────────────────────────────────────

API_URL: str = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
REQUEST_TIMEOUT: float = 60.0   # seconds

# The 5 sample IDs match the original streamlit_app.py; they are present in the
# local Redis because the feature pipeline ran on the same H&M dataset subset.
# If a customer ID is not in Redis the server returns 404 with a clear message.
CUSTOMER_IDS: list[str] = [
    "931d860121b8d71c6384eacad83ea16fe9b5df47a48981e8dc77f6c01d393dce",
    "2f4fdf9c0481ef8527228a6ee55c4af8eaf835547fa7e06d4a63c7133e6cb887",
    "355d628f5eef22fadcfba55795e8e1d5210793ef39ad3e2ecc320c68d18e93c3",
    "dc507db500cae37a7fc775cf5cdc6f404fc758d0d987f9e5bc35632aacd2e25a",
    "6d450227f6bff204f4237e88850e25e7cbeeeda2294a81bdd604a68c9d821050",
]

RANKER_OPTIONS: list[str] = ["catboost", "llm"]

_ARTICLES_PARQUET = Path(
    os.getenv(
        "OFFLINE_STORE_ROOT",
        "data/feature_store/offline",
    )
) / "feature_groups/articles/v1/data.parquet"


@st.cache_data(show_spinner=False)
def _load_article_lookup() -> dict[str, dict]:
    """Return {article_id: {image_url, prod_name, article_description}} from parquet."""
    try:
        df = pd.read_parquet(
            _ARTICLES_PARQUET,
            columns=["article_id", "prod_name", "article_description", "image_url"],
        )
        df["article_id"] = df["article_id"].astype(str)
        return df.set_index("article_id")[
            ["prod_name", "article_description", "image_url"]
        ].to_dict("index")
    except Exception:
        return {}


# ── Page setup ────────────────────────────────────────────────────────────────

def _init_page() -> None:
    """
    Configure page title, layout, and inject custom CSS for card styling.

    Hopsworks equivalent
    --------------------
    streamlit_app.initialize_page()
    """
    st.set_page_config(
        page_title="Fashion Items Recommender (Local)",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.title("👒 Fashion Items Recommender")
    st.caption(
        "Powered by: **FAISS** · **Redis** · **MLflow** · **FastAPI** "
        "*(no Hopsworks)*"
    )

    st.markdown(
        """
        <style>
        .rec-card {
            background: #1a1a2e;
            border: 1px solid #2d2d4e;
            border-radius: 12px;
            padding: 10px;
            margin-bottom: 12px;
            text-align: center;
        }
        .rec-card img { border-radius: 8px; }
        .rec-score {
            display: inline-block;
            background: #e74c3c;
            color: white;
            border-radius: 6px;
            padding: 2px 8px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-top: 6px;
        }
        .rec-name {
            font-size: 0.82rem;
            font-weight: 600;
            margin-top: 5px;
            color: #eee;
        }
        .rec-id {
            font-size: 0.70rem;
            color: #888;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ── Health check ──────────────────────────────────────────────────────────────

def _check_server_health() -> dict | None:
    """
    Call GET {API_URL}/health and return the parsed JSON, or None if unreachable.

    Hopsworks equivalent
    --------------------
    get_deployments() in recsys/ui/utils.py — which calls
    ranking_deployment.start() / query_model_deployment.start() and polls
    until the KServe pods are ready.  Here a single HTTP ping replaces that.
    """
    try:
        r = httpx.get(f"{API_URL}/health", timeout=5.0)
        r.raise_for_status()
        return r.json()
    except httpx.ConnectError:
        return None
    except Exception:
        return None


# ── Sidebar ───────────────────────────────────────────────────────────────────

def _build_sidebar() -> tuple[str, int, str]:
    """
    Render sidebar controls and return (customer_id, n_recommendations, ranker).

    Hopsworks equivalent
    --------------------
    streamlit_app.main() sidebar section:
      st.sidebar.selectbox("Select Customer:", CUSTOMER_IDS)
      (n_recommendations and ranker had no equivalent — the original always
       requested 12 items and used whatever the KServe deployment configured)
    """
    st.sidebar.title("Configuration")

    customer_id: str = st.sidebar.selectbox(
        "Select Customer:", CUSTOMER_IDS, key="selected_customer"
    )

    n_recommendations: int = st.sidebar.slider(
        "Number of recommendations",
        min_value=5,
        max_value=30,
        value=12,
        step=1,
        key="n_recommendations",
    )

    ranker: str = st.sidebar.selectbox(
        "Ranker",
        RANKER_OPTIONS,
        index=0,
        key="ranker",
        help=(
            "catboost — fast gradient-boosted tree ranker (default)\n"
            "llm — slow GPT-4o-mini pointwise scorer (requires OPENAI_API_KEY)"
        ),
    )

    st.sidebar.divider()
    st.sidebar.caption(f"**API:** `{API_URL}`")

    return customer_id, n_recommendations, ranker


# ── Predict API call ──────────────────────────────────────────────────────────

def _call_predict(
    customer_id: str,
    n_recommendations: int,
    ranker: str,
) -> tuple[dict | None, str | None]:
    """
    POST /predict and return (response_json, error_message).

    Handles:
      - 503 Service Unavailable → cold-start hint
      - 404 Not Found           → customer not in online store
      - Network errors          → server-offline hint
      - Other HTTP errors       → generic message

    Hopsworks equivalent
    --------------------
    recsys/ui/recommenders.py :: customer_recommendations()
      query_model_deployment.predict(inputs=deployment_input)["predictions"]["ranking"]
    Both this function and the original wrap the API call in a retry loop;
    here we show a hint to the user instead of sleeping.
    """
    payload = {
        "customer_id": customer_id,
        "n_recommendations": n_recommendations,
        "ranker": ranker,
    }
    try:
        r = httpx.post(
            f"{API_URL}/predict",
            json=payload,
            timeout=REQUEST_TIMEOUT,
        )
    except httpx.ConnectError:
        return None, (
            f"Cannot reach the inference server at `{API_URL}`.\n\n"
            "Start it with:\n```\nmake start-server\n```"
        )
    except httpx.TimeoutException:
        return None, (
            f"Request timed out after {REQUEST_TIMEOUT:.0f}s.  "
            "The server may still be warming up — try again in a moment."
        )

    if r.status_code == 503:
        return None, (
            "The server is warming up (503).  "
            "Model loading usually takes 10–30 seconds.  "
            "**Try again in 30 s.**"
        )
    if r.status_code == 404:
        detail = r.json().get("detail", "Not found")
        return None, (
            f"Customer not found in the online store.\n\n"
            f"Details: `{detail}`\n\n"
            "Run `make feature-engineering` to populate the feature store "
            "and make sure this customer ID is in the sampled dataset."
        )
    if not r.is_success:
        return None, f"Server error {r.status_code}: {r.text[:300]}"

    return r.json(), None


# ── Recommendation display ────────────────────────────────────────────────────

def _show_recommendations(
    response: dict,
    latency_ms: float,
    articles: dict[str, dict],
) -> None:
    """
    Render the recommendation grid with product images.

    Hopsworks equivalent
    --------------------
    recsys/ui/recommenders.py :: customer_recommendations()
      for row in range(3): cols = st.columns(4)
      display_item(item_id, score, articles_fv, ...)
    Here we read image_url / prod_name from the local offline parquet instead
    of fetching them from the Hopsworks articles feature view.
    """
    recs: list[dict] = response.get("recommendations", [])
    ranker_used: str = response.get("ranker_used", "unknown")

    if not recs:
        st.warning("No recommendations returned by the server.")
        return

    # ── Success banner ────────────────────────────────────────────────────────
    st.success(
        f"Recommendations ready  |  "
        f"**{len(recs)} items**  |  "
        f"Ranker: **{ranker_used}**  |  "
        f"Latency: **{latency_ms:.0f} ms**"
    )

    # ── Image card grid (4 columns) ──────────────────────────────────────────
    st.markdown("### Top Recommendations")
    n_cols = 4
    for row_start in range(0, len(recs), n_cols):
        row_recs = recs[row_start : row_start + n_cols]
        cols = st.columns(n_cols)
        for col, rec in zip(cols, row_recs):
            art_id = str(rec["article_id"])
            meta = articles.get(art_id, {})
            image_url: str | None = meta.get("image_url")
            prod_name: str = meta.get("prod_name", art_id)
            with col:
                if image_url:
                    st.image(image_url, use_column_width=True)
                else:
                    st.markdown(
                        f"<div style='height:200px;background:#2d2d4e;"
                        f"border-radius:8px;display:flex;align-items:center;"
                        f"justify-content:center;color:#666;font-size:0.8rem'>"
                        f"No image</div>",
                        unsafe_allow_html=True,
                    )
                st.markdown(
                    f"<div class='rec-score'>Score: {rec['score']:.4f}</div>"
                    f"<div class='rec-name'>{prod_name}</div>"
                    f"<div class='rec-id'>#{rec['rank']} · {art_id}</div>",
                    unsafe_allow_html=True,
                )


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    _init_page()
    articles = _load_article_lookup()

    # ── Server health check ───────────────────────────────────────────────────
    health = _check_server_health()

    if health is None:
        st.error(
            f"Cannot reach the inference server at `{API_URL}`.\n\n"
            "Start it with:\n\n"
            "```bash\nmake start-server\n```\n\n"
            "Or directly:\n\n"
            "```bash\n"
            "uv run python -m uvicorn recsys_local.serving.server:app "
            "--host 0.0.0.0 --port 8000\n"
            "```"
        )
        st.stop()

    # ── Server status badge in sidebar ───────────────────────────────────────
    with st.sidebar:
        if health.get("status") == "ok":
            st.success("Server: online")
        else:
            st.warning(
                f"Server: degraded  "
                f"(redis={health.get('redis_ok')}, "
                f"faiss={health.get('faiss_index_ok')})"
            )

    # ── Sidebar controls ──────────────────────────────────────────────────────
    customer_id, n_recommendations, ranker = _build_sidebar()

    # ── Main content area ─────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("Customer Recommendations")
    st.caption(f"Customer: `{customer_id[:32]}...`")

    get_btn = st.sidebar.button(
        "Get Recommendations",
        key="get_recommendations_button",
        type="primary",
    )

    # Auto-fetch on first load or when customer/settings change
    state_key = f"{customer_id}|{n_recommendations}|{ranker}"
    if (
        get_btn
        or "last_state_key" not in st.session_state
        or st.session_state.last_state_key != state_key
        or "last_response" not in st.session_state
    ):
        with st.spinner("Getting recommendations..."):
            t0 = time.perf_counter()
            response, error = _call_predict(customer_id, n_recommendations, ranker)
            latency_ms = (time.perf_counter() - t0) * 1000

        if error:
            if "warming up" in error or "503" in error:
                st.warning(error)
            else:
                st.error(error)
            st.session_state.pop("last_response", None)
        else:
            st.session_state.last_response = response
            st.session_state.last_latency_ms = latency_ms
            st.session_state.last_state_key = state_key

    # ── Display cached recommendations ───────────────────────────────────────
    if "last_response" in st.session_state:
        _show_recommendations(
            st.session_state.last_response,
            st.session_state.get("last_latency_ms", 0.0),
            articles,
        )
    else:
        st.info(
            "Click **Get Recommendations** in the sidebar to generate recommendations."
        )

    # ── Footer ────────────────────────────────────────────────────────────────
    st.markdown("---")
    st.caption(
        "Powered by: **FAISS** · **Redis** · **MLflow** · **FastAPI** "
        "*(no Hopsworks)*  |  "
        f"API: `{API_URL}`"
    )


if __name__ == "__main__":
    main()
