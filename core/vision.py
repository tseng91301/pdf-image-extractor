"""Visual Embedding Retrieval module using Qwen3-VL-Embedding (Route 2 & Visual Verification)."""

import logging
import os
from typing import List, Tuple, Optional
import numpy as np
from PIL import Image

from core.models import ImageDocument
from core.model_manager import ModelManager, default_model_manager

logger = logging.getLogger(__name__)


class VisionRetriever:
    """Standalone multimodal visual retriever encoding image pixels directly into vector space."""

    def __init__(self, model_manager: Optional[ModelManager] = None):
        self.model_manager = model_manager or default_model_manager
        self.image_embeddings: Optional[np.ndarray] = None
        self.valid_mask: Optional[np.ndarray] = None
        self.num_documents: int = 0
        self.embedding_dim: int = 0

    @staticmethod
    def _load_pil(file_path: str, max_side: int = 1024) -> Optional[Image.Image]:
        if not file_path or not os.path.exists(file_path):
            return None
        try:
            im = Image.open(file_path).convert("RGB")
            w, h = im.size
            if max(w, h) > max_side:
                scale = max_side / max(w, h)
                im = im.resize(
                    (max(16, int(w * scale)), max(16, int(h * scale))),
                    Image.Resampling.BICUBIC
                )
            return im
        except Exception as e:
            logger.warning(f"Failed to load image '{file_path}': {e}")
            return None

    def is_ready(self) -> bool:
        """Returns True when visual embeddings are loaded for the corpus."""
        return (
            self.image_embeddings is not None
            and self.num_documents > 0
            and self.image_embeddings.shape[0] == self.num_documents
        )

    def fit(
        self,
        documents: List[ImageDocument],
        batch_size: int = 8,
        max_side: int = 1024,
        show_progress_bar: bool = False
    ) -> "VisionRetriever":
        """Encodes all valid ImageDocuments into L2-normalized visual embeddings."""
        self.num_documents = len(documents)
        if self.num_documents == 0:
            self.image_embeddings = np.empty((0, 0), dtype=np.float32)
            self.valid_mask = np.zeros(0, dtype=bool)
            return self

        valid_indices: List[int] = []
        valid_images: List[Image.Image] = []
        for idx, doc in enumerate(documents):
            pil_im = self._load_pil(doc.file_path, max_side=max_side)
            if pil_im is not None:
                valid_indices.append(idx)
                valid_images.append(pil_im)

        self.valid_mask = np.zeros(self.num_documents, dtype=bool)
        if not valid_images:
            logger.warning("No readable image files found for VisionRetriever; visual channel disabled.")
            self.image_embeddings = None
            return self

        logger.info(f"Generating visual embeddings for {len(valid_images)}/{self.num_documents} images...")
        encoded = self.model_manager.encode_visual(
            valid_images,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar
        )
        self.embedding_dim = int(encoded.shape[1])
        full_matrix = np.zeros((self.num_documents, self.embedding_dim), dtype=np.float32)
        for pos, doc_idx in enumerate(valid_indices):
            full_matrix[doc_idx] = encoded[pos]
            self.valid_mask[doc_idx] = True

        self.image_embeddings = full_matrix
        logger.info(f"Visual embeddings built successfully. Shape: {self.image_embeddings.shape}")
        return self

    def get_scores(self, query: str) -> np.ndarray:
        """Computes visual cosine similarities between query text and all indexed image pixels."""
        if not self.is_ready():
            return np.zeros(self.num_documents, dtype=np.float32)
        q_vec = self.model_manager.encode_visual([query], batch_size=1)[0]
        sims = np.dot(self.image_embeddings, q_vec).flatten()
        if self.valid_mask is not None and len(self.valid_mask) == len(sims):
            sims = np.where(self.valid_mask, sims, -1.0)
        return np.asarray(sims, dtype=np.float32)

    def search(self, query: str, top_k: int = 20) -> List[Tuple[int, float]]:
        """Returns top_k (doc_index, vision_similarity) pairs ranked by visual match."""
        sims = self.get_scores(query)
        if len(sims) == 0:
            return []
        ranked = np.argsort(sims)[::-1][:top_k]
        return [(int(idx), float(sims[idx])) for idx in ranked if sims[idx] > -0.5]

    def save(self, file_path: str) -> None:
        """Saves visual embeddings and validity mask to compressed .npz archive."""
        if not self.is_ready():
            return
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        np.savez_compressed(
            file_path,
            image_embeddings=self.image_embeddings,
            valid_mask=self.valid_mask,
            num_documents=self.num_documents,
            embedding_dim=self.embedding_dim,
            model_name=self.model_manager.visual_encoder_name,
        )
        logger.info(f"Visual embeddings saved to {file_path}")

    def load(self, file_path: str) -> "VisionRetriever":
        """Loads visual embeddings from .npz archive."""
        data = np.load(file_path, allow_pickle=False)
        self.image_embeddings = data["image_embeddings"]
        self.valid_mask = data["valid_mask"]
        self.num_documents = int(data["num_documents"])
        self.embedding_dim = int(data["embedding_dim"])
        logger.info(f"Visual embeddings loaded from {file_path} with {self.num_documents} items.")
        return self
