"""Hybrid Multimodal Search Engine implementing the Two-Route Cross-Verification Workflow."""

import logging
import os
import re
import time
import pickle
from typing import List, Optional, Dict, Any, Union, Tuple
import numpy as np

from core.models import (
    ImageDocument,
    SearchQuery,
    SearchMode,
    SearchResponse,
    SearchResultItem,
    ScoreBreakdown,
    EngineStatus,
    TokenizeResponse,
    StandaloneBM25Response,
    StandaloneDenseResponse,
    StandaloneRerankResponse
)
from core.tokenizer import JiebaTokenizer, default_tokenizer
from core.model_manager import ModelManager, default_model_manager
from core.data_loader import DataLoader
from core.bm25 import BM25Retriever
from core.dense import DenseRetriever
from core.vision import VisionRetriever
from core.reranker import CrossEncoderReranker
from core.fusion import RRFHybridFusion

logger = logging.getLogger(__name__)

_TABLE_QUERY_RE = re.compile(
    r"(?:^|\s|「|『)表\s*[一二三四五六七八九十\d]+|"
    r"(?:統計表|數據表|明細表|盤查表|比較表|規格表|清單|調查表|分析表|計算表)"
)
_TABLE_TITLE_RE = re.compile(r"^\s*(?:▲\s*)?(?:表\s*[一二三四五六七八九十\d]+|Table\s*\d+)", re.IGNORECASE)


class HybridSearchEngine:
    """Two-route search engine combining Route 1 (Text Hybrid) and Route 2 (Visual Embedding) with cross-verification."""

    def __init__(
        self,
        data_dir: str = "image_data",
        cache_dir: str = "index_cache",
        model_manager: Optional[ModelManager] = None,
        tokenizer: Optional[JiebaTokenizer] = None
    ):
        self.data_dir = data_dir
        self.cache_dir = cache_dir
        self.model_manager = model_manager or default_model_manager
        self.tokenizer = tokenizer or default_tokenizer

        # Sub-modules
        self.data_loader = DataLoader(data_dir=self.data_dir)
        self.bm25_retriever = BM25Retriever(tokenizer=self.tokenizer)
        self.dense_retriever = DenseRetriever(model_manager=self.model_manager)
        self.vision_retriever = VisionRetriever(model_manager=self.model_manager)
        self.reranker = CrossEncoderReranker(model_manager=self.model_manager)
        self.fusion = RRFHybridFusion()

        # Engine state
        self.documents: List[ImageDocument] = []
        self.doc_id_to_index: Dict[str, int] = {}
        self.distinctive_topic_tokens: set = set()
        self.topic_token_df: Dict[str, int] = {}
        self.is_indexed: bool = False

    def _build_topic_vocabulary(self) -> None:
        """Extracts low-document-frequency subject tokens from indexed document titles (domain-agnostic)."""
        if not self.documents:
            self.distinctive_topic_tokens = set()
            self.topic_token_df = {}
            return
        unique_topics = {d.doc_topic for d in self.documents if d.doc_topic}
        num_docs = len(unique_topics)
        if num_docs <= 1:
            self.distinctive_topic_tokens = set()
            self.topic_token_df = {}
            return
        df: Dict[str, int] = {}
        for topic in unique_topics:
            seen = {t.lower() for t in self.tokenizer.tokenize_query(topic) if len(t.strip()) >= 2}
            for t in seen:
                df[t] = df.get(t, 0) + 1
        max_df = max(2, int(0.08 * num_docs))
        self.topic_token_df = {t: c for t, c in df.items() if 1 <= c < num_docs and c <= max_df}
        self.distinctive_topic_tokens = set(self.topic_token_df.keys())

    def build_or_load_index(
        self,
        max_documents: Optional[int] = None,
        max_images: Optional[int] = None,
        force_rebuild: bool = False,
        save_to_cache: bool = True,
        build_vision: bool = True,
        cache_dir: Optional[str] = None,
        data_dir: Optional[str] = None
    ) -> "HybridSearchEngine":
        """Loads pre-computed text & visual index caches if available; otherwise builds from image_data/."""
        if cache_dir is not None:
            self.cache_dir = cache_dir
        if data_dir is not None:
            self.data_dir = data_dir
            self.data_loader.data_dir = data_dir
        os.makedirs(self.cache_dir, exist_ok=True)
        docs_cache_file = os.path.join(self.cache_dir, "documents.pkl")
        bm25_cache_file = os.path.join(self.cache_dir, "bm25_index.pkl")
        dense_cache_file = os.path.join(self.cache_dir, "dense_embeddings.npz")
        vision_cache_file = os.path.join(self.cache_dir, "vision_embeddings.npz")

        text_cache_exists = (
            os.path.exists(docs_cache_file)
            and os.path.exists(bm25_cache_file)
            and os.path.exists(dense_cache_file)
        )

        if text_cache_exists and not force_rebuild and max_documents is None and max_images is None:
            logger.info(f"Loading engine index from cache directory: {self.cache_dir}")
            with open(docs_cache_file, "rb") as f:
                self.documents = pickle.load(f)
            self.bm25_retriever.load(bm25_cache_file)
            self.dense_retriever.load(dense_cache_file)
            if os.path.exists(vision_cache_file):
                self.vision_retriever.load(vision_cache_file)
            elif build_vision:
                self.vision_retriever.fit(self.documents)
                if save_to_cache and self.vision_retriever.is_ready():
                    self.vision_retriever.save(vision_cache_file)

            self.doc_id_to_index = {doc.image_id: i for i, doc in enumerate(self.documents)}
            self._build_topic_vocabulary()
            self.is_indexed = True
            logger.info(
                f"Engine initialized with {len(self.documents)} documents "
                f"(vision_ready={self.vision_retriever.is_ready()})."
            )
            return self

        # Otherwise build from scratch
        logger.info("Building index from source data...")
        self.documents = self.data_loader.load_documents(
            max_documents=max_documents,
            max_images=max_images
        )
        self.doc_id_to_index = {doc.image_id: i for i, doc in enumerate(self.documents)}

        if not self.documents:
            logger.warning("No documents found to index.")
            self.is_indexed = False
            return self

        # 1. Fit Route 1 Text Indices (BM25 + Dense)
        self.bm25_retriever.fit(self.documents)
        self.dense_retriever.fit(self.documents)

        # 2. Fit Route 2 Visual Embeddings (Qwen3-VL-Embedding, zero LLM tokens)
        if build_vision:
            self.vision_retriever.fit(self.documents)

        self._build_topic_vocabulary()
        self.is_indexed = True

        if save_to_cache and (max_documents is None and max_images is None):
            logger.info(f"Saving generated index to {self.cache_dir}...")
            with open(docs_cache_file, "wb") as f:
                pickle.dump(self.documents, f, protocol=pickle.HIGHEST_PROTOCOL)
            self.bm25_retriever.save(bm25_cache_file)
            self.dense_retriever.save(dense_cache_file)
            if self.vision_retriever.is_ready():
                self.vision_retriever.save(vision_cache_file)
            logger.info("Index cache saved successfully.")

        return self

    def search(
        self,
        query: Union[str, SearchQuery],
        search_mode: Optional[SearchMode] = None,
        top_n: Optional[int] = None,
        recall_k: Optional[int] = None,
        enable_rerank: Optional[bool] = None,
        enable_vision: Optional[bool] = None,
        bm25_weight: Optional[float] = None,
        dense_weight: Optional[float] = None,
        caption_weight: Optional[float] = None,
        context_weight: Optional[float] = None,
        rrf_k: Optional[int] = None,
        score_threshold: Optional[float] = None,
        dense_threshold: Optional[float] = None
    ) -> SearchResponse:
        """Executes Two-Route Hybrid Image Search (or single-route/vision-only modes)."""
        start_time = time.perf_counter()
        breakdown_time: Dict[str, float] = {}

        if isinstance(query, str):
            sq = SearchQuery(
                query=query,
                search_mode=search_mode if search_mode is not None else "two_route",
                top_n=top_n if top_n is not None else 10,
                recall_k=recall_k if recall_k is not None else 30,
                enable_rerank=enable_rerank if enable_rerank is not None else True,
                enable_vision=enable_vision if enable_vision is not None else True,
                bm25_weight=bm25_weight if bm25_weight is not None else 1.0,
                dense_weight=dense_weight if dense_weight is not None else 1.0,
                caption_weight=caption_weight if caption_weight is not None else 2.0,
                context_weight=context_weight if context_weight is not None else 1.0,
                rrf_k=rrf_k if rrf_k is not None else 60,
                score_threshold=score_threshold if score_threshold is not None else 0.72,
                dense_threshold=dense_threshold if dense_threshold is not None else 0.45,
            )
        else:
            updates: Dict[str, Any] = {}
            if search_mode is not None:
                updates["search_mode"] = search_mode
            if top_n is not None:
                updates["top_n"] = top_n
            if recall_k is not None:
                updates["recall_k"] = recall_k
            if enable_rerank is not None:
                updates["enable_rerank"] = enable_rerank
            if enable_vision is not None:
                updates["enable_vision"] = enable_vision
            if score_threshold is not None:
                updates["score_threshold"] = score_threshold
            if dense_threshold is not None:
                updates["dense_threshold"] = dense_threshold
            sq = query.model_copy(update=updates) if updates else query

        if not self.is_indexed or not self.documents:
            return SearchResponse(
                query=sq.query,
                total_recalled=0,
                returned_count=0,
                latency_ms=round((time.perf_counter() - start_time) * 1000, 2),
                breakdown_latency_ms={},
                results=[]
            )

        mode = sq.search_mode
        if mode == "vision_only":
            return self._vision_only_response(sq, breakdown_time, start_time)

        stage1_route_label = "stage1_only"
        if mode == "bm25_only":
            sq = sq.model_copy(update={
                "bm25_weight": sq.bm25_weight if sq.bm25_weight > 0 else 1.0,
                "dense_weight": 0.0,
                "enable_rerank": False,
                "enable_vision": False,
            })
            stage1_route_label = "bm25_only"
        elif mode == "dense_only":
            sq = sq.model_copy(update={
                "bm25_weight": 0.0,
                "dense_weight": sq.dense_weight if sq.dense_weight > 0 else 1.0,
                "enable_rerank": False,
                "enable_vision": False,
            })
            stage1_route_label = "dense_only"
        elif mode == "text_hybrid":
            sq = sq.model_copy(update={"enable_rerank": False, "enable_vision": False})
            stage1_route_label = "text_hybrid"
        elif mode == "text_only":
            sq = sq.model_copy(update={"enable_vision": False})

        # ----------------------------------------------------
        # Route 1 Retrieval: BM25 + Text Dense + RRF
        # ----------------------------------------------------
        t0 = time.perf_counter()
        bm25_scores = self.bm25_retriever.get_scores(sq.query)
        breakdown_time["bm25_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        t0 = time.perf_counter()
        dense_scores, cap_sims, ctx_sims = self.dense_retriever.get_scores(
            sq.query,
            caption_weight=sq.caption_weight,
            context_weight=sq.context_weight
        )
        breakdown_time["dense_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        t0 = time.perf_counter()
        self.fusion.rrf_k = sq.rrf_k
        fused_candidates = self.fusion.fuse(
            bm25_scores=bm25_scores,
            dense_scores=dense_scores,
            bm25_weight=sq.bm25_weight,
            dense_weight=sq.dense_weight,
            recall_k=sq.recall_k
        )
        breakdown_time["rrf_fusion_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # Ablation / legacy single-stage mode when Cross-Encoder reranking is off
        if not sq.enable_rerank:
            return self._legacy_stage1_response(
                sq, fused_candidates, bm25_scores, dense_scores, cap_sims, ctx_sims,
                breakdown_time, start_time, route_label=stage1_route_label
            )

        # ----------------------------------------------------
        # Route 2 Retrieval: Visual Embedding Search (CLIP / Qwen3-VL)
        # ----------------------------------------------------
        use_vision = bool(sq.enable_vision and self.vision_retriever.is_ready())
        vision_scores: Optional[np.ndarray] = None
        vision_rank_map: Dict[int, int] = {}
        route2_indices: List[int] = []

        if use_vision:
            t0 = time.perf_counter()
            vision_scores = self.vision_retriever.get_scores(sq.query)
            vis_sorted = np.argsort(vision_scores)[::-1]
            vision_rank_map = {int(idx): r + 1 for r, idx in enumerate(vis_sorted)}
            route2_indices = [
                int(idx) for idx in vis_sorted[:sq.visual_k]
                if float(vision_scores[idx]) >= sq.vision_recall_threshold
            ]
            breakdown_time["vision_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # ----------------------------------------------------
        # Bidirectional Cross-Verification Scoring (Batched Cross-Encoder)
        # ----------------------------------------------------
        t0 = time.perf_counter()
        fused_map: Dict[int, Tuple[int, Dict[str, Any]]] = {
            c["doc_index"]: (rank_pos + 1, c)
            for rank_pos, c in enumerate(fused_candidates)
        }
        all_candidate_indices = list(dict.fromkeys(list(fused_map.keys()) + route2_indices))

        already_prob = self.model_manager.is_cross_encoder_probability()
        title_probs, full_probs, raw_title_scores, raw_full_scores = self._batch_cross_encode(
            sq.query, all_candidate_indices, already_prob=already_prob
        )
        breakdown_time["rerank_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        disable_gate = (sq.score_threshold is not None and sq.score_threshold <= 0.0)
        title_thresh = sq.score_threshold if (sq.score_threshold is not None and sq.score_threshold > 0.0) else 0.72

        accepted: Dict[int, Dict[str, Any]] = {}
        filtered_out_count = 0

        # Evaluate Route 1 Candidates
        for doc_idx, (rrf_rank_pos, fused_item) in fused_map.items():
            doc = self.documents[doc_idx]
            if not disable_gate and self._is_modality_conflict(sq.query, doc):
                filtered_out_count += 1
                continue

            t_prob = title_probs.get(doc_idx)
            f_prob = full_probs.get(doc_idx)
            v_score = float(vision_scores[doc_idx]) if vision_scores is not None else None
            has_title = bool(doc.title_only_text.strip())

            route_tag: Optional[str] = None
            title_consistent = (
                (f_prob is None)
                or (f_prob >= 0.55)
                or (v_score is not None and v_score >= 0.47 and t_prob is not None and t_prob >= 0.79)
            )
            if disable_gate:
                route_tag = "route1_title" if has_title else "route1_vision_verified"
            elif has_title and t_prob is not None and t_prob >= title_thresh and title_consistent:
                # Route 1A: Figure title / inline cross-reference matches query with topic or visual agreement
                route_tag = "route1_title"
            elif use_vision and v_score is not None:
                # Route 1B: Title missing or didn't match -> verify via visual vector similarity
                text_ok = (f_prob is None) or (f_prob >= 0.70)
                if v_score >= sq.vision_verify_threshold and text_ok:
                    route_tag = "route1_vision_verified"
            elif f_prob is not None and f_prob >= title_thresh:
                # Graceful fallback when visual embeddings are unavailable (e.g. unit tests)
                route_tag = "route1_text_fallback"

            if route_tag is not None and not disable_gate:
                # Apply corpus subject-conflict guard only when both text & visual confidence are marginal
                if (f_prob is not None and f_prob < 0.78) and (v_score is None or v_score < 0.45) and self._has_subject_conflict(sq.query, doc):
                    route_tag = None

            if route_tag is None:
                filtered_out_count += 1
                continue

            best_prob = (
                t_prob if (route_tag == "route1_title" and t_prob is not None)
                else (f_prob if f_prob is not None else (t_prob or 0.0))
            )
            raw_title_val = raw_title_scores.get(doc_idx)
            logit_tie = (
                0.008 * float(raw_title_val)
                if (route_tag == "route1_title" and not already_prob and raw_title_val is not None)
                else 0.0
            )
            rank_score = (
                best_prob + logit_tie + (0.015 * max(v_score, 0.0) if v_score is not None else 0.0)
                if route_tag == "route1_title"
                else 0.62 * (f_prob or 0.0) + 0.30 * max(v_score or 0.0, 0.0)
            )
            accepted[doc_idx] = {
                "route": route_tag,
                "title_prob": t_prob,
                "full_prob": f_prob,
                "raw_score": raw_title_scores.get(doc_idx) if route_tag == "route1_title" else raw_full_scores.get(doc_idx),
                "display_prob": best_prob,
                "rank_score": rank_score,
                "rrf_rank": rrf_rank_pos,
                "rrf_score": float(fused_item["rrf_score"]),
            }

        # Evaluate Route 2 Candidates (Visual Search -> Verify with Topic / Title / Surrounding Text)
        for doc_idx in route2_indices:
            doc = self.documents[doc_idx]
            if not disable_gate and self._is_modality_conflict(sq.query, doc):
                if doc_idx not in accepted:
                    filtered_out_count += 1
                continue

            v_score = float(vision_scores[doc_idx])
            f_prob = full_probs.get(doc_idx)
            t_prob = title_probs.get(doc_idx)
            title_len = len(doc.title_only_text.strip())
            has_text = bool(doc.figure_title or doc.surrounding_texts or doc.cross_references)

            if disable_gate:
                r2_ok = True
            elif (f_prob is not None and f_prob < 0.78) and (v_score < 0.45) and self._has_subject_conflict(sq.query, doc):
                r2_ok = False
            elif title_len >= 12 and t_prob is not None and t_prob < 0.25 and v_score < 0.48:
                # Route 1 evaluated an explicit descriptive title and rejected it; block context-padding rescue
                r2_ok = False
            elif has_text:
                # Route 2 verification: recorded topic + title + surrounding texts must agree with query
                r2_ok = (f_prob is not None and f_prob >= sq.vision_context_threshold)
            else:
                # Isolated image (neither title nor surrounding texts): require strong visual match + compatible topic
                r2_ok = (
                    v_score >= max(sq.vision_recall_threshold + 0.05, 0.42)
                    and (f_prob is None or f_prob >= 0.40)
                )

            if not r2_ok:
                if doc_idx not in accepted:
                    filtered_out_count += 1
                continue

            if doc_idx in accepted:
                # Confirmed independently by BOTH Route 1 and Route 2
                accepted[doc_idx]["route"] = "dual_confirmed"
                accepted[doc_idx]["rank_score"] += 0.01
            else:
                fused_rank_pos = fused_map[doc_idx][0] if doc_idx in fused_map else None
                fused_rrf_score = float(fused_map[doc_idx][1]["rrf_score"]) if doc_idx in fused_map else 0.0
                d_prob = f_prob if f_prob is not None else v_score
                accepted[doc_idx] = {
                    "route": "route2_visual_text_verified",
                    "title_prob": t_prob,
                    "full_prob": f_prob,
                    "raw_score": raw_full_scores.get(doc_idx),
                    "display_prob": d_prob,
                    "rank_score": 0.55 * (f_prob or 0.0) + 0.35 * v_score,
                    "rrf_rank": fused_rank_pos,
                    "rrf_score": fused_rrf_score,
                }

        # Sort merged unique candidates by verified confidence descending
        ordered = sorted(accepted.items(), key=lambda kv: kv[1]["rank_score"], reverse=True)[:sq.top_n]
        final_ranked_candidates = [
            self._build_result_item(
                rank=rank_idx,
                doc_idx=doc_idx,
                meta=meta,
                query=sq.query,
                bm25_scores=bm25_scores,
                dense_scores=dense_scores,
                cap_sims=cap_sims,
                ctx_sims=ctx_sims,
                vision_scores=vision_scores,
                vision_rank_map=vision_rank_map,
                bm25_ranks=fused_map,
            )
            for rank_idx, (doc_idx, meta) in enumerate(ordered, start=1)
        ]

        total_latency = round((time.perf_counter() - start_time) * 1000, 2)
        breakdown_time["total_pipeline_ms"] = total_latency

        return SearchResponse(
            query=sq.query,
            total_recalled=len(all_candidate_indices),
            returned_count=len(final_ranked_candidates),
            filtered_out_count=filtered_out_count,
            latency_ms=total_latency,
            breakdown_latency_ms=breakdown_time,
            results=final_ranked_candidates
        )

    def _batch_cross_encode(
        self,
        query: str,
        candidate_indices: List[int],
        already_prob: bool
    ) -> Tuple[Dict[int, float], Dict[int, float], Dict[int, float], Dict[int, float]]:
        """Scores (query, title_only_text) and (query, full_text) in one batched Cross-Encoder pass."""
        pairs: List[Tuple[str, str]] = []
        meta_keys: List[Tuple[str, int]] = []

        for idx in candidate_indices:
            doc = self.documents[idx]
            if doc.title_only_text.strip():
                pairs.append((query, doc.title_only_text[:500]))
                meta_keys.append(("title", idx))
            if doc.full_text.strip():
                pairs.append((query, doc.full_text[:500]))
                meta_keys.append(("full", idx))

        title_probs: Dict[int, float] = {}
        full_probs: Dict[int, float] = {}
        raw_title: Dict[int, float] = {}
        raw_full: Dict[int, float] = {}

        if not pairs:
            return title_probs, full_probs, raw_title, raw_full

        scores = self.reranker.predict_scores(pairs)
        for (kind, idx), raw_val in zip(meta_keys, scores):
            fval = float(raw_val)
            prob = self.reranker.to_probability(fval, already_prob=already_prob)
            if kind == "title":
                raw_title[idx] = fval
                title_probs[idx] = prob
            else:
                raw_full[idx] = fval
                full_probs[idx] = prob

        return title_probs, full_probs, raw_title, raw_full

    @staticmethod
    def _is_modality_conflict(query: str, doc: ImageDocument) -> bool:
        """Detects explicit modality mismatches (e.g. querying numeric 'Table X' while figure title is 'Figure Y')."""
        if _TABLE_QUERY_RE.search(query):
            title = (doc.figure_title or "").strip()
            if not _TABLE_TITLE_RE.match(title):
                return True
        return False

    def _has_subject_conflict(self, query: str, doc: ImageDocument) -> bool:
        """Detects corpus-distinctive subject mismatches (domain-agnostic via doc_topic IDF)."""
        if not self.topic_token_df or not query:
            return False

        q_subj = {
            t.lower() for t in self.tokenizer.tokenize_query(query)
            if len(t.strip()) >= 2 and t.lower() in self.topic_token_df
        }
        if not q_subj:
            return False

        doc_haystack = f"{doc.doc_topic} {doc.full_text}".lower()
        missing_from_doc = {t for t in q_subj if t not in doc_haystack}
        if not missing_from_doc:
            return False
        if len(missing_from_doc) == len(q_subj):
            return True

        d_subj = {
            t.lower() for t in self.tokenizer.tokenize_query(doc.doc_topic or "")
            if len(t.strip()) >= 2 and t.lower() in self.topic_token_df
        }
        if not d_subj:
            return False

        min_q_df = min(self.topic_token_df[t] for t in q_subj)
        min_d_df = min(self.topic_token_df[t] for t in d_subj)
        primary_q_missing = any(self.topic_token_df[t] == min_q_df for t in missing_from_doc)
        primary_d_in_query = any(
            self.topic_token_df[t] == min_d_df and t in query.lower()
            for t in d_subj
        )
        return primary_q_missing and not primary_d_in_query

    def _vision_only_response(
        self,
        sq: SearchQuery,
        breakdown_time: Dict[str, float],
        start_time: float,
    ) -> SearchResponse:
        """Pure CLIP / Qwen3-VL visual search without text retrieval or Cross-Encoder verification."""
        if not self.vision_retriever.is_ready():
            logger.warning("Vision-only search requested, but visual index is not loaded.")
            total_latency = round((time.perf_counter() - start_time) * 1000, 2)
            breakdown_time["total_pipeline_ms"] = total_latency
            return SearchResponse(
                query=sq.query,
                total_recalled=0,
                returned_count=0,
                filtered_out_count=0,
                latency_ms=total_latency,
                breakdown_latency_ms=breakdown_time,
                results=[]
            )

        t0 = time.perf_counter()
        vision_scores = self.vision_retriever.get_scores(sq.query)
        vis_sorted = np.argsort(vision_scores)[::-1]
        breakdown_time["vision_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        pool_limit = min(len(vis_sorted), max(sq.visual_k, sq.top_n))
        candidate_pool = vis_sorted[:pool_limit]
        thresh = max(0.0, float(sq.vision_recall_threshold))

        final_items: List[SearchResultItem] = []
        filtered_out = 0
        for rank_pos, idx_raw in enumerate(candidate_pool, start=1):
            doc_idx = int(idx_raw)
            v_score = float(vision_scores[doc_idx])
            if thresh > 0.0 and v_score < thresh:
                filtered_out += 1
                continue
            if len(final_items) >= sq.top_n:
                continue

            doc = self.documents[doc_idx]
            scores = ScoreBreakdown(
                vision_score=round(v_score, 4),
                vision_rank=rank_pos,
                matched_route="vision_only",
                final_score=round(v_score, 4),
            )
            final_items.append(
                SearchResultItem(
                    rank=len(final_items) + 1,
                    image_id=doc.image_id,
                    uid=doc.uid,
                    doc_name=doc.doc_name,
                    image_name=doc.image_name,
                    file_path=doc.file_path,
                    page=doc.page,
                    coordinate=doc.coordinate,
                    figure_title=doc.figure_title,
                    surrounding_texts=doc.surrounding_texts,
                    scores=scores,
                    matched_snippet=self._extract_snippet(doc, sq.query),
                )
            )

        total_latency = round((time.perf_counter() - start_time) * 1000, 2)
        breakdown_time["total_pipeline_ms"] = total_latency
        return SearchResponse(
            query=sq.query,
            total_recalled=pool_limit,
            returned_count=len(final_items),
            filtered_out_count=filtered_out,
            latency_ms=total_latency,
            breakdown_latency_ms=breakdown_time,
            results=final_items,
        )

    def _legacy_stage1_response(
        self,
        sq: SearchQuery,
        fused_candidates: List[Dict[str, Any]],
        bm25_scores: np.ndarray,
        dense_scores: np.ndarray,
        cap_sims: np.ndarray,
        ctx_sims: np.ndarray,
        breakdown_time: Dict[str, float],
        start_time: float,
        route_label: str = "stage1_only",
    ) -> SearchResponse:
        """Preserves Stage-1-only ablation behavior when Cross-Encoder reranking is disabled."""
        final_items: List[SearchResultItem] = []
        filtered_out = 0
        for rrf_rank_pos, fused_item in enumerate(fused_candidates[:sq.top_n], start=1):
            doc_idx = fused_item["doc_index"]
            cap_sim = float(cap_sims[doc_idx]) if len(cap_sims) > 0 else 0.0
            ctx_sim = float(ctx_sims[doc_idx]) if len(ctx_sims) > 0 else 0.0
            bm25_val = float(bm25_scores[doc_idx])

            if not self._passes_legacy_threshold(sq, bm25_val, cap_sim, ctx_sim):
                filtered_out += 1
                continue

            doc = self.documents[doc_idx]
            rrf_val = float(fused_item["rrf_score"])
            scores = ScoreBreakdown(
                bm25_score=round(bm25_val, 4),
                bm25_rank=fused_item.get("bm25_rank"),
                dense_score=round(float(dense_scores[doc_idx]), 4),
                dense_rank=fused_item.get("dense_rank"),
                caption_sim=round(cap_sim, 4),
                context_sim=round(ctx_sim, 4),
                rrf_score=round(rrf_val, 6),
                rrf_rank=rrf_rank_pos,
                matched_route=route_label,
                final_score=round(rrf_val, 6)
            )
            final_items.append(
                SearchResultItem(
                    rank=len(final_items) + 1,
                    image_id=doc.image_id,
                    uid=doc.uid,
                    doc_name=doc.doc_name,
                    image_name=doc.image_name,
                    file_path=doc.file_path,
                    page=doc.page,
                    coordinate=doc.coordinate,
                    figure_title=doc.figure_title,
                    surrounding_texts=doc.surrounding_texts,
                    scores=scores,
                    matched_snippet=self._extract_snippet(doc, sq.query)
                )
            )
        total_latency = round((time.perf_counter() - start_time) * 1000, 2)
        breakdown_time["total_pipeline_ms"] = total_latency
        return SearchResponse(
            query=sq.query,
            total_recalled=len(fused_candidates),
            returned_count=len(final_items),
            filtered_out_count=filtered_out,
            latency_ms=total_latency,
            breakdown_latency_ms=breakdown_time,
            results=final_items
        )

    def _build_result_item(
        self,
        rank: int,
        doc_idx: int,
        meta: Dict[str, Any],
        query: str,
        bm25_scores: np.ndarray,
        dense_scores: np.ndarray,
        cap_sims: np.ndarray,
        ctx_sims: np.ndarray,
        vision_scores: Optional[np.ndarray],
        vision_rank_map: Dict[int, int],
        bm25_ranks: Dict[int, Tuple[int, Dict[str, Any]]],
    ) -> SearchResultItem:
        doc = self.documents[doc_idx]
        fused_entry = bm25_ranks.get(doc_idx)
        bm25_rk = fused_entry[1].get("bm25_rank") if fused_entry else None
        dense_rk = fused_entry[1].get("dense_rank") if fused_entry else None
        cap_sim = float(cap_sims[doc_idx]) if len(cap_sims) > 0 else 0.0
        ctx_sim = float(ctx_sims[doc_idx]) if len(ctx_sims) > 0 else 0.0
        v_score = round(float(vision_scores[doc_idx]), 4) if vision_scores is not None else None

        scores = ScoreBreakdown(
            bm25_score=round(float(bm25_scores[doc_idx]), 4),
            bm25_rank=bm25_rk,
            dense_score=round(float(dense_scores[doc_idx]), 4),
            dense_rank=dense_rk,
            caption_sim=round(cap_sim, 4),
            context_sim=round(ctx_sim, 4),
            rrf_score=round(meta["rrf_score"], 6),
            rrf_rank=meta["rrf_rank"],
            vision_score=v_score,
            vision_rank=vision_rank_map.get(doc_idx),
            title_rerank_prob=round(meta["title_prob"], 4) if meta["title_prob"] is not None else None,
            rerank_score=round(meta["raw_score"], 4) if meta["raw_score"] is not None else None,
            rerank_prob=round(meta["display_prob"], 4) if meta["display_prob"] is not None else None,
            matched_route=meta["route"],
            final_score=round(meta["rank_score"], 4),
        )
        return SearchResultItem(
            rank=rank,
            image_id=doc.image_id,
            uid=doc.uid,
            doc_name=doc.doc_name,
            image_name=doc.image_name,
            file_path=doc.file_path,
            page=doc.page,
            coordinate=doc.coordinate,
            figure_title=doc.figure_title,
            surrounding_texts=doc.surrounding_texts,
            scores=scores,
            matched_snippet=self._extract_snippet(doc, query)
        )

    @staticmethod
    def _active_dense_similarity(
        cap_sim: float,
        ctx_sim: float,
        caption_weight: float,
        context_weight: float
    ) -> float:
        """Returns the highest cosine similarity across active dense channels."""
        sims = []
        if caption_weight > 0:
            sims.append(cap_sim)
        if context_weight > 0:
            sims.append(ctx_sim)
        return max(sims) if sims else 0.0

    @classmethod
    def _passes_legacy_threshold(
        cls,
        sq: SearchQuery,
        bm25_score: float,
        cap_sim: float,
        ctx_sim: float
    ) -> bool:
        """Threshold helper when Cross-Encoder reranker is disabled (Stage-1 ablation)."""
        if sq.dense_threshold is None or sq.dense_threshold <= 0.0:
            return True
        if sq.dense_weight <= 0.0:
            return bm25_score > 0.0
        semantic_sim = cls._active_dense_similarity(
            cap_sim, ctx_sim, sq.caption_weight, sq.context_weight
        )
        return semantic_sim >= sq.dense_threshold

    def _extract_snippet(self, doc: ImageDocument, query: str, max_chars: int = 200) -> str:
        """Extracts the most relevant snippet highlighting query tokens."""
        tokens = self.tokenizer.tokenize_query(query)
        full = doc.context_text or doc.full_text
        if not full:
            return doc.caption_text

        lower_full = full.lower()
        best_pos = 0
        for t in tokens:
            pos = lower_full.find(t.lower())
            if pos != -1:
                best_pos = max(0, pos - 40)
                break

        snippet = full[best_pos:best_pos + max_chars].strip()
        if best_pos > 0:
            snippet = f"...{snippet}"
        if best_pos + max_chars < len(full):
            snippet = f"{snippet}..."
        return snippet

    def get_document(self, image_id: str) -> Optional[ImageDocument]:
        """Retrieves an ImageDocument by its unique image_id."""
        idx = self.doc_id_to_index.get(image_id)
        if idx is not None and 0 <= idx < len(self.documents):
            return self.documents[idx]
        return None

    def get_status(self) -> EngineStatus:
        """Returns comprehensive engine and system health status."""
        m_status = self.model_manager.get_status()
        docs_cache_file = os.path.join(self.cache_dir, "documents.pkl")
        return EngineStatus(
            ready=self.is_indexed,
            total_documents=len(set(d.uid for d in self.documents)),
            total_images=len(self.documents),
            dense_model_name=m_status["bi_encoder_name"],
            reranker_model_name=m_status["cross_encoder_name"],
            vision_model_name=m_status["visual_encoder_name"],
            device=m_status["device"],
            models_loaded=(m_status["bi_encoder_loaded"] and m_status["cross_encoder_loaded"]),
            vision_loaded=(m_status["visual_encoder_loaded"] and self.vision_retriever.is_ready()),
            index_cache_available=os.path.exists(docs_cache_file)
        )

    # ----------------------------------------------------
    # Standalone Isolated Debugging Helpers
    # ----------------------------------------------------
    def debug_tokenize(self, text: str) -> TokenizeResponse:
        """Standalone Tokenizer debug inspector."""
        tokens = self.tokenizer.tokenize(text)
        return TokenizeResponse(text=text, tokens=tokens, token_count=len(tokens))

    def debug_bm25(self, query: str, top_k: int = 10) -> StandaloneBM25Response:
        """Standalone BM25 retriever debug inspector."""
        tokens = self.tokenizer.tokenize_query(query)
        search_res = self.bm25_retriever.search(query, top_k=top_k)
        results = []
        for idx, score in search_res:
            doc = self.documents[idx]
            explanation = self.bm25_retriever.explain(query, idx)
            results.append({
                "doc_index": idx,
                "image_id": doc.image_id,
                "doc_name": doc.doc_name,
                "figure_title": doc.figure_title,
                "bm25_score": round(score, 4),
                "matched_tokens": explanation.get("matched_tokens", [])
            })
        return StandaloneBM25Response(query=query, tokens=tokens, results=results)

    def debug_dense(self, query: str, top_k: int = 10) -> StandaloneDenseResponse:
        """Standalone Dense Vector retriever debug inspector."""
        search_res = self.dense_retriever.search(query, top_k=top_k)
        results = []
        for idx, score in search_res:
            doc = self.documents[idx]
            explanation = self.dense_retriever.explain(query, idx)
            results.append({
                "doc_index": idx,
                "image_id": doc.image_id,
                "doc_name": doc.doc_name,
                "figure_title": doc.figure_title,
                "dense_score": round(score, 4),
                "caption_similarity": round(explanation.get("caption_similarity", 0.0), 4),
                "context_similarity": round(explanation.get("context_similarity", 0.0), 4)
            })
        return StandaloneDenseResponse(query=query, results=results)

    def debug_rerank(self, query: str, candidate_texts: List[str]) -> StandaloneRerankResponse:
        """Standalone Cross-Encoder reranker debug inspector."""
        pairs = [(query, text) for text in candidate_texts]
        scores = self.reranker.predict_scores(pairs)
        already_prob = self.model_manager.is_cross_encoder_probability()
        ranked = np.argsort(scores)[::-1]
        results = []
        for rank, idx in enumerate(ranked, start=1):
            val = float(scores[idx])
            results.append({
                "rank": rank,
                "text": candidate_texts[idx],
                "rerank_score": round(val, 4),
                "sigmoid_prob": round(self.reranker.to_probability(val, already_prob=already_prob), 4)
            })
        return StandaloneRerankResponse(query=query, results=results)


# Global default engine instance
engine = HybridSearchEngine()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Initializing HybridSearchEngine on sample docs...")
    engine.build_or_load_index(max_documents=5, save_to_cache=False, build_vision=False)

    test_q = "山藥 晚熟 避開盛產期 收益"
    res = engine.search(test_q, top_n=2, recall_k=5)
    print(f"\nSearch Results for '{test_q}' (Latency: {res.latency_ms}ms):")
    for item in res.results:
        print(f"[Rank {item.rank}] {item.image_id} - {item.figure_title}")
        print(f"  Doc: {item.doc_name} | Route: {item.scores.matched_route}")
        print(f"  Scores: Final={item.scores.final_score:.4f}, BM25={item.scores.bm25_score}, Dense={item.scores.dense_score}")
        print(f"  Snippet: {item.matched_snippet}")
