import os
from typing import List

from sentence_transformers import SentenceTransformer
import numpy as np

from src.config import (
    EMBEDDING_BATCH_SIZE, EMBEDDING_DEVICE, EMBEDDING_MAX_SEQ_LENGTH,
    EMBEDDING_MODEL_NAME, EMBEDDING_MODEL_REVISION,
)


def resolve_device(setting: str = EMBEDDING_DEVICE) -> str:
    """'auto' -> 'cuda' if a CUDA build of torch sees a GPU, otherwise 'cpu'. 'cpu'/'cuda' are used as given."""
    setting = (setting or "auto").strip().lower()
    if setting != "auto":
        return setting
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(device: str) -> SentenceTransformer:
    """The pinned revision from the local Hugging Face cache, without contacting the Hub. Only when it is not
    cached yet (first run, or a new EMBEDDING_MODEL_REVISION) is it downloaded. Loading with network access used to
    query the Hub on every start, even with the revision cached (pentest 2026-12-16, F4).

    bge-m3 at the pinned revision ships only pytorch_model.bin, so transformers also starts a background thread
    that asks the Hub for a safetensors conversion, ignoring local_files_only. DISABLE_SAFETENSORS_CONVERSION is
    transformers' own switch for it (setdefault: an explicit value in the environment wins)."""
    os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
    try:
        return SentenceTransformer(EMBEDDING_MODEL_NAME, device=device, revision=EMBEDDING_MODEL_REVISION,
                                   local_files_only=True)
    except (OSError, ValueError):
        print(f"  {EMBEDDING_MODEL_NAME} (revisi {EMBEDDING_MODEL_REVISION[:7]}) belum ada di cache lokal: mengunduh...")
        return SentenceTransformer(EMBEDDING_MODEL_NAME, device=device, revision=EMBEDDING_MODEL_REVISION)


class EmbeddingClient:
    def __init__(self):
        # Local model (bge-m3) pinned to an exact hub revision; GPU when available (see EMBEDDING_DEVICE)
        self.device = resolve_device()
        print(f"Loading local embedding model: {EMBEDDING_MODEL_NAME} on {self.device}...")
        self.model = load_model(self.device)
        # Never above the model's own limit (bge-small: 512; bge-m3: 8192 -> capped to save memory/time)
        self.model.max_seq_length = min(EMBEDDING_MAX_SEQ_LENGTH, self.model.max_seq_length)

    def embed_text(self, text: str) -> List[float]:
        """
        Embeds a single string.
        """
        embedding = self.model.encode(text, normalize_embeddings=True)
        return embedding.tolist()

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Embeds a list of strings.
        """
        embeddings = self.model.encode(texts, normalize_embeddings=True, batch_size=EMBEDDING_BATCH_SIZE)
        return embeddings.tolist()

    def cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """
        Compute cosine similarity between two normalized vectors.
        """
        return float(np.dot(vec1, vec2))
