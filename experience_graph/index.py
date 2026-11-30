# index.py
from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import config


def load_embedding_model(model_name: Optional[str] = None) -> SentenceTransformer:
    name = model_name or config.EMBED_MODEL
    local_path = Path(name).expanduser()
    if local_path.exists():
        return SentenceTransformer(str(local_path))

    strict_local = bool(getattr(config, "EMBED_LOCAL_FILES_ONLY", False))
    local_first = strict_local or bool(getattr(config, "EMBED_LOCAL_FIRST", True))
    allow_download = (not strict_local) and bool(getattr(config, "EMBED_ALLOW_DOWNLOAD", True))
    local_error: Optional[Exception] = None

    if local_first:
        try:
            return SentenceTransformer(name, local_files_only=True)
        except Exception as e:
            local_error = e
            if not allow_download:
                raise RuntimeError(
                    f"Embedding model {name!r} was not available from the local Hugging Face cache. "
                    "Set EMBED_ALLOW_DOWNLOAD=1 or EMBED_LOCAL_FILES_ONLY=0 for a one-time download, "
                    "or set EMBED_MODEL to a local sentence-transformers model path."
                ) from e

    try:
        return SentenceTransformer(name, local_files_only=False)
    except Exception as e:
        if local_error is not None:
            raise RuntimeError(
                f"Embedding model {name!r} was not available locally, and the Hugging Face "
                "download fallback also failed. Keep EMBED_LOCAL_FIRST=1 for cache priority, "
                "or set EMBED_MODEL to a local sentence-transformers model path."
            ) from e
        raise


class FaissIndex:
    def __init__(self):
        self.model = load_embedding_model()
        self.dim = self.model.get_sentence_embedding_dimension()
        self.index = faiss.IndexFlatIP(self.dim)  # cosine via normalized vectors
        self.case_ids: List[str] = []
        self.texts: List[str] = []

    def _embed(self, texts: List[str]) -> np.ndarray:
        emb = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(emb, dtype=np.float32)

    def add_cases(self, cases: List[Dict[str, Any]], text_fn) -> None:
        texts = [text_fn(c) for c in cases]
        vecs = self._embed(texts)
        self.index.add(vecs)
        self.case_ids.extend([c["case_id"] for c in cases])
        self.texts.extend(texts)

    def search(self, query_text: str, k: int) -> List[Tuple[str, float]]:
        q = self._embed([query_text])
        scores, idx = self.index.search(q, k)
        out = []
        for j, s in zip(idx[0], scores[0]):
            if j < 0:
                continue
            out.append((self.case_ids[j], float(s)))
        return out
