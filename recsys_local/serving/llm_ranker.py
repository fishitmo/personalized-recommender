"""
LLM-powered re-ranker — local replacement for the Hopsworks LLM ranking deployment.

Original Hopsworks stack (recsys/inference/llm_ranking_predictor.py):
  class Predict:
    _retrieve_secrets()        → fetches OPENAI_API_KEY from Hopsworks secrets
    _build_lang_chain()        → LLMChain with PROMPT_TEMPLATE
    predict(inputs)            → score each candidate pointwise, return scores

Two ranking modes
-----------------
"semantic" (fast, 1–N_items API calls)
    1. Generate a structured outfit description via LLM (ChatOpenAI, JSON mode)
    2. Embed each outfit item's description with OpenAI text-embedding-3-small (1536-dim)
    3. Project to FAISS item space (16-dim) via mean pooling:
         reshape(1536) → (16, 96) → mean(axis=1)
    4. FAISS query per outfit item, merge candidate results by max cosine score
    5. Return top-n

    Hopsworks equivalent: no direct equivalent — the original KServe predictor always
    uses pointwise scoring.  Semantic mode is a local enhancement that allows
    outfit-level semantic retrieval while keeping API cost to O(n_outfit_items).

"pointwise" (slow, O(n_candidates) API calls)
    Direct port of llm_ranking_predictor.py:
    Score every candidate with RANKING_PROMPT, sort descending, return top-n.
    Capped at 50 candidates to limit OpenAI cost (original caps at 20).

    Hopsworks equivalent:
    recsys/inference/llm_ranking_predictor.py :: Predict.predict()

Usage
-----
    from recsys_local.serving.llm_ranker import LLMRanker

    ranker = LLMRanker(mode="semantic")     # requires OPENAI_API_KEY
    results = ranker.rank(
        customer_features={"age": 28.0, "club_member_status": "ACTIVE"},
        candidates=[{"article_id": "123", "score": 0.9}, ...],
        n=10,
    )
    # → [{"article_id": "123", "score": 0.87, "rank": 1}, ...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from loguru import logger
from pydantic import BaseModel, Field

from recsys_local.config import settings
from recsys_local.vector_store import VectorStore

# ── Pydantic output models ────────────────────────────────────────────────────

class FashionItem(BaseModel):
    """One clothing item inside a generated outfit suggestion."""
    category: str = Field(
        description="Category of the item, e.g. 'Trousers', 'Blouse', 'Sneakers'"
    )
    description: str = Field(
        description=(
            "Short natural-language description of the item's style, colour, and occasion. "
            "Example: 'Slim-fit dark-wash jeans with a subtle stretch.'"
        )
    )


class OutfitSuggestion(BaseModel):
    """
    Structured outfit suggestion produced by the outfit-generation LLM call.

    Hopsworks equivalent
    --------------------
    No direct equivalent — the original stack does not generate outfit suggestions;
    it scores individual products pointwise.  OutfitSuggestion is used exclusively
    by LLMRanker._semantic_search_rank() to enable outfit-level semantic retrieval.
    """
    items: list[FashionItem] = Field(
        description="List of complementary clothing and accessory items forming the outfit. "
                    "Aim for 3–5 items."
    )
    styling_tips: str = Field(
        description="One or two sentences of styling advice for the overall look."
    )


# ── Prompts ───────────────────────────────────────────────────────────────────

# LangChain ChatPromptTemplate used in _semantic_search_rank.
# Takes: age (int), gender (str), context (str)
# Returns: JSON matching OutfitSuggestion schema

_OUTFIT_SYSTEM = (
    "You are a professional fashion stylist. "
    "When given a customer profile and occasion, you suggest a complete outfit "
    "in structured JSON format that exactly matches the schema provided."
)

_OUTFIT_HUMAN = """\
Customer profile:
  Age: {age}
  Gender: {gender}
  Context / occasion: {context}

Respond with a valid JSON object that matches this schema exactly (no markdown, no extra text):
{format_instructions}
"""

# PromptTemplate used in _pointwise_rank.
# Faithfully adapted from llm_ranking_predictor.PROMPT_TEMPLATE.
# Takes all 14 FEATURE_COLS as keyword arguments.
# Returns: "Probability: X.XXXX"

_RANKING_TEMPLATE = """\
You are a helpful assistant specialized in predicting customer purchase behaviour.
Predict the probability (0.0–1.0) that the customer will purchase this product.

Customer:
  Age: {age}
  Month Sin: {month_sin:.4f}
  Month Cos: {month_cos:.4f}

Product:
  Type:             {product_type_name}
  Group:            {product_group_name}
  Graphical look:   {graphical_appearance_name}
  Colour group:     {colour_group_name}
  Perceived colour: {perceived_colour_value_name} ({perceived_colour_master_name})
  Department:       {department_name}
  Index:            {index_name} / {index_group_name}
  Section:          {section_name}
  Garment group:    {garment_group_name}

Respond in exactly this format (no other text):
Probability: """


# ── LLMRanker ─────────────────────────────────────────────────────────────────

class LLMRanker:
    """
    Re-rank a list of article candidates using a Large Language Model.

    Two modes are supported:

    "semantic"
        Generate an outfit description → embed each item → project to FAISS
        item space → merge ANN results.  1–5 LLM calls + 1–5 embedding calls.
        Suitable for interactive recommendations where latency matters.

    "pointwise"
        Score each candidate individually with RANKING_PROMPT.
        Capped at 50 candidates; each requires one LLM call.
        Direct port of llm_ranking_predictor.Predict.predict().

    Hopsworks equivalent
    --------------------
    recsys/inference/llm_ranking_predictor.py :: class Predict
    Deployed as a KServe predictor in recsys/hopsworks_integration/llm_ranking_serving.py.
    """

    # Projection dims: OpenAI text-embedding-3-small → item tower output
    _OPENAI_EMB_DIM: int  = 1536
    _ITEM_TOWER_DIM: int  = 16    # TWO_TOWER_MODEL_EMBEDDING_SIZE
    _CHUNK_SIZE: int      = _OPENAI_EMB_DIM // _ITEM_TOWER_DIM   # 96

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        mode: str = "semantic",
        api_key: str | None = None,
    ) -> None:
        """
        Initialise ChatOpenAI, OpenAIEmbeddings, and VectorStore.

        Parameters
        ----------
        model:
            OpenAI model name, e.g. ``"gpt-4o-mini"`` or ``"gpt-4o"``.
        mode:
            ``"semantic"`` (default) or ``"pointwise"``.
        api_key:
            OpenAI API key.  Reads ``settings.OPENAI_API_KEY`` if not provided.

        Hopsworks equivalent
        --------------------
        Predict.__init__() calls _retrieve_secrets() which fetches
        OPENAI_API_KEY from a Hopsworks secret store.
        Here we read from settings (populated from .env).
        """
        if mode not in ("semantic", "pointwise"):
            raise ValueError(f"mode must be 'semantic' or 'pointwise', got '{mode}'")

        self.mode = mode
        self._model_name = model

        # Resolve API key: explicit arg → settings → environment
        resolved_key: str | None = api_key
        if resolved_key is None and settings.OPENAI_API_KEY is not None:
            resolved_key = settings.OPENAI_API_KEY.get_secret_value()

        if not resolved_key:
            raise ValueError(
                "OpenAI API key not found. Set OPENAI_API_KEY in your .env file "
                "or pass api_key= explicitly."
            )

        # ── LangChain components ───────────────────────────────────────────────
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings   # noqa: PLC0415
        from langchain_core.prompts import ChatPromptTemplate, PromptTemplate  # noqa: PLC0415
        from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser  # noqa: PLC0415

        self._llm = ChatOpenAI(
            model=model,
            temperature=0.7,
            openai_api_key=resolved_key,
        )
        self._embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=resolved_key,
        )
        self._vector_store = VectorStore()

        # ── Outfit generation chain (semantic mode) ────────────────────────────
        self._outfit_parser = PydanticOutputParser(pydantic_object=OutfitSuggestion)
        self._outfit_prompt = ChatPromptTemplate.from_messages([
            ("system", _OUTFIT_SYSTEM),
            ("human", _OUTFIT_HUMAN),
        ]).partial(format_instructions=self._outfit_parser.get_format_instructions())
        self._outfit_chain = self._outfit_prompt | self._llm | StrOutputParser()

        # ── Pointwise ranking chain ────────────────────────────────────────────
        self._ranking_prompt = PromptTemplate(
            input_variables=[
                "age", "month_sin", "month_cos",
                "product_type_name", "product_group_name",
                "graphical_appearance_name", "colour_group_name",
                "perceived_colour_value_name", "perceived_colour_master_name",
                "department_name", "index_name", "index_group_name",
                "section_name", "garment_group_name",
            ],
            template=_RANKING_TEMPLATE,
        )
        self._ranking_chain = self._ranking_prompt | self._llm | StrOutputParser()

        logger.info(
            f"LLMRanker ready  model={model}  mode={mode}  "
            f"openai_emb_dim={self._OPENAI_EMB_DIM}  item_dim={self._ITEM_TOWER_DIM}"
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def rank(
        self,
        customer_features: dict[str, Any],
        candidates: list[dict],
        n: int = 20,
    ) -> list[dict]:
        """
        Re-rank *candidates* for a customer and return the top-*n*.

        Parameters
        ----------
        customer_features:
            Dict with at least ``age`` (float).  May include
            ``club_member_status``, ``age_group``, etc.
        candidates:
            List of ``{"article_id": str, "score": float, ...}`` dicts as
            returned by ``VectorStore.query()`` or the CatBoost ranker.
        n:
            Number of recommendations to return.

        Returns
        -------
        list[dict]
            ``[{"article_id": str, "score": float, "rank": int}, ...]``
            sorted by score descending, length <= n.

        Hopsworks equivalent
        --------------------
        ranking_deployment.predict(inputs=test_ranking_input)["predictions"]
        """
        if not candidates:
            return []

        if self.mode == "semantic":
            return self._semantic_search_rank(customer_features, candidates, n)
        return self._pointwise_rank(customer_features, candidates, n)

    # ── Semantic mode ─────────────────────────────────────────────────────────

    def _semantic_search_rank(
        self,
        customer_features: dict[str, Any],
        candidates: list[dict],
        n: int,
    ) -> list[dict]:
        """
        Use LLM-generated outfit descriptions to find semantically matching
        articles in the FAISS index.

        Pipeline
        --------
        1. Generate outfit via LLM (ChatOpenAI structured output).
        2. For each item in the outfit, embed its ``description`` field with
           OpenAI text-embedding-3-small (1536-dim).
        3. Project the OpenAI embedding to the FAISS item space (16-dim) via
           mean pooling:  reshape(1536) → (16, 96) → mean(axis=1).
        4. FAISS query per outfit item (k = min(len(candidates), 100)).
        5. Merge all per-item result sets by taking the maximum score for each
           article_id across all outfit items.
        6. Return top-n, restricted to article_ids present in *candidates*.

        Hopsworks equivalent
        --------------------
        No direct equivalent.  The original stack only does pointwise scoring.
        This mode is a local extension that reduces API call count from
        O(n_candidates) to O(n_outfit_items).
        """
        outfit = self._generate_outfit(customer_features)

        candidate_ids: set[str] = {c["article_id"] for c in candidates}
        score_map: dict[str, float] = {}

        for item in outfit.items:
            # Embed the outfit item description
            try:
                raw_emb: list[float] = self._embeddings.embed_query(item.description)
            except Exception as exc:
                logger.warning(f"Embedding failed for '{item.description[:60]}': {exc}")
                continue

            # Project 1536-dim → 16-dim via mean pooling
            projected = self._project_embedding(np.array(raw_emb, dtype=np.float32))

            # ANN search in FAISS (returns all indexed articles, not just candidates)
            k = min(len(candidates) + 50, 200)
            results = self._vector_store.query(
                settings.ITEM_INDEX_NAME, projected, k=k
            )

            # Keep only articles in the candidate set, update max score
            for r in results:
                aid = r["article_id"]
                if aid in candidate_ids:
                    prev = score_map.get(aid, -1.0)
                    if r["score"] > prev:
                        score_map[aid] = r["score"]

        # Fall back to original retrieval scores for unmatched candidates
        for c in candidates:
            if c["article_id"] not in score_map:
                score_map[c["article_id"]] = float(c.get("score", 0.0))

        ranked = sorted(score_map.items(), key=lambda x: x[1], reverse=True)
        return [
            {"article_id": aid, "score": float(sc), "rank": i + 1}
            for i, (aid, sc) in enumerate(ranked[:n])
        ]

    def _generate_outfit(self, customer_features: dict[str, Any]) -> OutfitSuggestion:
        """
        Call ChatOpenAI to generate a structured outfit for the customer.

        Falls back to a minimal default outfit on any parse error.
        """
        age = int(customer_features.get("age", 30))
        age_group: str = str(customer_features.get("age_group", ""))
        gender = _infer_gender(age_group)
        context = "everyday casual fashion"

        try:
            raw: str = self._outfit_chain.invoke({
                "age": age,
                "gender": gender,
                "context": context,
            })
            # Strip markdown code fences if the model wraps the JSON
            cleaned = raw.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("```", 2)[-1].lstrip("json").strip()
                if cleaned.endswith("```"):
                    cleaned = cleaned[:-3].strip()
            outfit = self._outfit_parser.parse(cleaned)
            logger.debug(f"Outfit generated: {len(outfit.items)} items")
            return outfit
        except Exception as exc:
            logger.warning(f"Outfit generation failed ({exc}); using fallback outfit")
            return _fallback_outfit(age)

    @classmethod
    def _project_embedding(cls, openai_emb: np.ndarray) -> np.ndarray:
        """
        Project a 1536-dim OpenAI embedding to the 16-dim FAISS item space
        via mean pooling.

        Concretely:  reshape(1536) → (16, 96) → mean over the 96-element
        chunks → float32 array of shape (16,).

        This is a dimensionality-reduction heuristic.  It maps the dense
        OpenAI semantic space into the same numeric range as the item tower
        output so that FAISS cosine search produces meaningful rankings.
        """
        chunks = openai_emb[: cls._ITEM_TOWER_DIM * cls._CHUNK_SIZE]
        projected = chunks.reshape(cls._ITEM_TOWER_DIM, cls._CHUNK_SIZE).mean(axis=1)
        return projected.astype(np.float32)

    # ── Pointwise mode ────────────────────────────────────────────────────────

    def _pointwise_rank(
        self,
        customer_features: dict[str, Any],
        candidates: list[dict],
        n: int,
    ) -> list[dict]:
        """
        Score each candidate individually by invoking the LLM with
        RANKING_PROMPT and parsing the "Probability: X.XXXX" response.

        Capped at 50 candidates to limit OpenAI API cost.

        Hopsworks equivalent
        --------------------
        # llm_ranking_predictor.py lines 74-105
        for candidate in preprocessed_features_candidates:
            text = self.llm.invoke(candidate)
            score = self.parser.parse(text)
        scores, article_ids sorted and returned.
        """
        subset = candidates[:50]
        age: float = float(customer_features.get("age", 30.0))

        import math  # noqa: PLC0415
        from datetime import datetime  # noqa: PLC0415
        month = datetime.now().month
        C = 2.0 * math.pi / 12.0
        month_sin = math.sin(month * C)
        month_cos = math.cos(month * C)

        scored: list[tuple[str, float]] = []

        for candidate in subset:
            article_id = candidate["article_id"]
            feats = candidate.get("article_features", {})

            inputs: dict[str, Any] = {
                "age": age,
                "month_sin": month_sin,
                "month_cos": month_cos,
                "product_type_name":           feats.get("product_type_name", ""),
                "product_group_name":          feats.get("product_group_name", ""),
                "graphical_appearance_name":   feats.get("graphical_appearance_name", ""),
                "colour_group_name":           feats.get("colour_group_name", ""),
                "perceived_colour_value_name": feats.get("perceived_colour_value_name", ""),
                "perceived_colour_master_name":feats.get("perceived_colour_master_name", ""),
                "department_name":             feats.get("department_name", ""),
                "index_name":                  feats.get("index_name", ""),
                "index_group_name":            feats.get("index_group_name", ""),
                "section_name":                feats.get("section_name", ""),
                "garment_group_name":          feats.get("garment_group_name", ""),
            }

            try:
                response: str = self._ranking_chain.invoke(inputs)
                score = _parse_probability(response)
            except Exception as exc:
                logger.warning(f"Scoring failed for {article_id}: {exc}")
                score = float(candidate.get("score", 0.0))

            scored.append((article_id, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return [
            {"article_id": aid, "score": float(sc), "rank": i + 1}
            for i, (aid, sc) in enumerate(scored[:n])
        ]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _parse_probability(text: str) -> float:
    """
    Extract the float after "Probability:" from the LLM response.

    Hopsworks equivalent
    --------------------
    llm_ranking_predictor.py :: ScoreOutputParser.parse()
    """
    if "Probability:" in text:
        raw = text.split("Probability:")[-1].strip().split()[0]
        prob = float(raw)
    else:
        # Fallback: try to parse the entire stripped response as a float
        prob = float(text.strip().split()[-1])

    if not (0.0 <= prob <= 1.0):
        raise ValueError(f"Parsed probability {prob!r} is outside [0, 1]")
    return prob


def _infer_gender(age_group: str) -> str:
    """
    Return a gender hint for outfit generation based on H&M age group labels.
    H&M's dataset doesn't include gender; we default to 'unisex'.
    """
    if "girl" in age_group.lower() or "women" in age_group.lower():
        return "female"
    if "boy" in age_group.lower() or "men" in age_group.lower():
        return "male"
    return "unisex"


def _fallback_outfit(age: int) -> OutfitSuggestion:
    """Return a safe default outfit when LLM generation fails."""
    return OutfitSuggestion(
        items=[
            FashionItem(
                category="Top",
                description="Plain casual cotton T-shirt in a neutral colour",
            ),
            FashionItem(
                category="Trousers",
                description="Classic slim-fit jeans in dark wash",
            ),
            FashionItem(
                category="Footwear",
                description="White canvas sneakers for everyday wear",
            ),
        ],
        styling_tips="Keep it simple and comfortable for everyday casual wear.",
    )
