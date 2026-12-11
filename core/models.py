"""Data models and schemas for the hybrid multimodal search engine."""

import re
from typing import List, Optional, Dict, Any, Literal
from pydantic import BaseModel, Field

SearchMode = Literal[
    "two_route",
    "vision_only",
    "text_only",
    "text_hybrid",
    "bm25_only",
    "dense_only",
]


def extract_clean_doc_topic(doc_name: str) -> str:
    """Extracts a concise subject topic label from a PDF filename (domain-agnostic)."""
    name = re.sub(r"\.pdf$", "", (doc_name or "").strip(), flags=re.IGNORECASE)
    return re.sub(r"[_]+", " ", name).strip()


class BoundingBox(BaseModel):
    """Bounding box coordinates [ymin, xmin, ymax, xmax] or [xmin, ymin, xmax, ymax]."""
    ymin: Optional[float] = None
    xmin: Optional[float] = None
    ymax: Optional[float] = None
    xmax: Optional[float] = None
    raw: Optional[List[float]] = None

    @classmethod
    def from_list(cls, coords: Optional[List[float]]) -> "BoundingBox":
        if not coords or len(coords) < 4:
            return cls(raw=coords)
        return cls(
            ymin=float(coords[0]),
            xmin=float(coords[1]),
            ymax=float(coords[2]),
            xmax=float(coords[3]),
            raw=coords,
        )


class ImageDocument(BaseModel):
    """Represents an image document item with associated metadata and surrounding texts."""
    image_id: str = Field(description="Unique image document ID, e.g., 'uid_image_0000'")
    uid: str = Field(description="Parent document folder UID")
    doc_name: str = Field(default="", description="Original PDF / article document title")
    image_name: str = Field(description="Image file basename without extension, e.g. 'image_0000'")
    file_path: str = Field(description="Relative path to the image file, e.g. 'image_data/uid/image_datas/image_0000.png'")
    page: int = Field(default=1, description="Page number where the image appears")
    coordinate: Optional[List[float]] = Field(default=None, description="Raw bounding box coordinates")
    width: Optional[int] = Field(default=None, description="Image pixel width")
    height: Optional[int] = Field(default=None, description="Image pixel height")
    figure_title: str = Field(default="", description="Caption or title of the figure")
    surrounding_texts: List[str] = Field(default_factory=list, description="List of surrounding paragraphs extracted around the image")
    cross_references: List[str] = Field(default_factory=list, description="Inline body-text sentences explicitly referencing this figure")
    
    # Pre-computed representations for indexing
    doc_topic: str = Field(default="", description="Concise document topic derived from doc_name")
    caption_text: str = Field(default="", description="Formatted caption text")
    refs_text: str = Field(default="", description="Formatted explicit cross-reference text")
    title_only_text: str = Field(default="", description="Strict title + cross-reference text excluding raw surrounding context")
    context_text: str = Field(default="", description="Formatted combined context text from surrounding_texts")
    full_text: str = Field(default="", description="Unified full text representation for Route 2 / fallback verification")
    bm25_text: str = Field(default="", description="Token text prepared for BM25 indexing with field weighting")

    def build_text_representations(self, caption_weight_repeat: int = 2) -> "ImageDocument":
        """Builds separated title, cross-reference, context, and full text representations."""
        clean_title = (self.figure_title or "").strip()
        self.doc_topic = extract_clean_doc_topic(self.doc_name)

        # Caption text stays strictly the figure title for unbiased caption dense embeddings
        self.caption_text = clean_title

        cleaned_refs = [cr.strip() for cr in self.cross_references if cr and cr.strip()]
        self.refs_text = " ".join(cleaned_refs)

        cleaned_surroundings = [st.strip() for st in self.surrounding_texts if st and st.strip()]
        self.context_text = " \n".join(cleaned_surroundings)

        # Strict title + cross-references (NEVER includes raw surrounding paragraphs)
        title_parts = []
        if clean_title:
            title_parts.append(f"圖題: {clean_title}")
        if self.refs_text:
            title_parts.append(f"引用: {self.refs_text}")
        self.title_only_text = " | ".join(title_parts)

        # Unified full text includes topic anchor + title + refs + context for Route 2 verification
        full_parts = []
        if self.doc_topic:
            full_parts.append(f"主題: {self.doc_topic}")
        if clean_title:
            full_parts.append(f"圖題: {clean_title}")
        if self.refs_text:
            full_parts.append(f"引用: {self.refs_text}")
        if self.context_text:
            full_parts.append(f"內文: {self.context_text}")
        self.full_text = " | ".join(full_parts)

        # BM25 text with caption + reference emphasis
        repeated_caption = " ".join([self.caption_text] * caption_weight_repeat) if self.caption_text else ""
        self.bm25_text = f"{repeated_caption} {self.refs_text} {self.context_text}".strip()
        return self


class SearchQuery(BaseModel):
    """Search request parameters."""
    query: str = Field(..., min_length=1, description="Search query string")
    search_mode: SearchMode = Field(
        default="two_route",
        description="Retrieval pipeline mode: two_route, vision_only, text_only, text_hybrid, bm25_only, dense_only"
    )
    top_n: int = Field(default=10, ge=1, le=100, description="Number of final results to return")
    recall_k: int = Field(default=30, ge=1, le=500, description="Number of candidate documents recalled in Route 1")
    visual_k: int = Field(default=20, ge=1, le=200, description="Number of candidate images recalled in Route 2 (Visual)")
    bm25_weight: float = Field(default=1.0, ge=0.0, description="Weight multiplier for BM25 score in hybrid fusion")
    dense_weight: float = Field(default=1.0, ge=0.0, description="Weight multiplier for Dense Vector score in hybrid fusion")
    caption_weight: float = Field(default=2.0, ge=0.0, description="Weight of caption embedding similarity in dense scoring")
    context_weight: float = Field(default=1.0, ge=0.0, description="Weight of context embedding similarity in dense scoring")
    rrf_k: int = Field(default=60, ge=1, description="RRF constant k (Reciprocal Rank Fusion)")
    enable_rerank: bool = Field(default=True, description="Enable Cross-Encoder scoring and Two-Route cross-verification")
    enable_vision: bool = Field(default=True, description="Enable Route 2 visual embedding search and cross-verification")
    score_threshold: Optional[float] = Field(
        default=0.72,
        ge=0.0,
        le=1.0,
        description="Minimum text Cross-Encoder probability for Route 1 title verification; set 0.0 or null to disable gating"
    )
    dense_threshold: Optional[float] = Field(
        default=0.45,
        ge=0.0,
        le=1.0,
        description="Fallback minimum semantic cosine similarity (0.0~1.0) when reranking is disabled; set 0.0 or null to disable"
    )
    vision_verify_threshold: float = Field(
        default=0.34,
        ge=0.0,
        le=1.0,
        description="Route 1 fallback: minimum visual similarity required when figure title is missing or unmatched"
    )
    vision_recall_threshold: float = Field(
        default=0.37,
        ge=0.0,
        le=1.0,
        description="Route 2: minimum visual similarity for visual-path candidates"
    )
    vision_context_threshold: float = Field(
        default=0.68,
        ge=0.0,
        le=1.0,
        description="Route 2 verification: minimum Cross-Encoder text/topic relevance probability"
    )


class ScoreBreakdown(BaseModel):
    """Detailed score breakdown for a search result item."""
    bm25_score: float = 0.0
    bm25_rank: Optional[int] = None
    dense_score: float = 0.0
    dense_rank: Optional[int] = None
    caption_sim: float = 0.0
    context_sim: float = 0.0
    rrf_score: float = 0.0
    rrf_rank: Optional[int] = None
    vision_score: Optional[float] = None
    vision_rank: Optional[int] = None
    title_rerank_prob: Optional[float] = None
    rerank_score: Optional[float] = None
    rerank_prob: Optional[float] = None
    matched_route: Optional[str] = None
    final_score: float = 0.0


class SearchResultItem(BaseModel):
    """A single ranked search result item."""
    rank: int = Field(description="1-based rank in final results")
    image_id: str
    uid: str
    doc_name: str
    image_name: str
    file_path: str
    page: int
    coordinate: Optional[List[float]] = None
    figure_title: str
    surrounding_texts: List[str]
    scores: ScoreBreakdown
    matched_snippet: Optional[str] = None


class SearchResponse(BaseModel):
    """Search response payload with performance metrics."""
    query: str
    total_recalled: int
    returned_count: int
    filtered_out_count: int = 0
    latency_ms: float
    breakdown_latency_ms: Dict[str, float] = Field(default_factory=dict)
    results: List[SearchResultItem]


class TokenizeResponse(BaseModel):
    """Response payload for tokenizer debugging."""
    text: str
    tokens: List[str]
    token_count: int


class StandaloneBM25Response(BaseModel):
    """Response payload for standalone BM25 scoring."""
    query: str
    tokens: List[str]
    results: List[Dict[str, Any]]


class StandaloneDenseResponse(BaseModel):
    """Response payload for standalone Dense retrieval."""
    query: str
    results: List[Dict[str, Any]]


class StandaloneRerankResponse(BaseModel):
    """Response payload for standalone Cross-Encoder reranker."""
    query: str
    results: List[Dict[str, Any]]


class EngineStatus(BaseModel):
    """Status information of the hybrid search engine."""
    ready: bool
    total_documents: int
    total_images: int
    dense_model_name: str
    reranker_model_name: str
    vision_model_name: str = ""
    device: str
    models_loaded: bool
    vision_loaded: bool = False
    index_cache_available: bool
