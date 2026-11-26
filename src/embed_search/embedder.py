"""EmbeddingGemma 2 wrapper with auto-device, selective loading, and MRL truncation."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from embed_search.config import (
    VALID_MRL_DIMS,
    VALID_TASKS,
    detect_device,
    resolve_model_path,
)


class EmbedderProtocol(Protocol):
    """Minimal interface expected by IndexBuilder and SearchEngine."""

    @property
    def model_name(self) -> str: ...

    @property
    def embedding_dim(self) -> int: ...

    @property
    def device(self) -> str: ...

    def encode_documents(
        self,
        texts: Sequence[str],
        titles: Sequence[str | None] | None = None,
        batch_size: int = 8,
        show_progress: bool = False,
    ) -> np.ndarray: ...

    def encode_query(
        self,
        query: str,
        task: str = "search",
    ) -> np.ndarray: ...


def _select_safe_dtype(device: str):
    """Choose a numerically safe dtype for EmbeddingGemma 2.

    EmbeddingGemma 2's activation range exceeds float16 and can silently
    produce NaN or degraded vectors in float16. Always use bfloat16 (when
    supported on CUDA) or float32.
    """
    import torch

    if device == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32


class EmbeddingGemmaEmbedder:
    """SentenceTransformers wrapper tailored for EmbeddingGemma 2.

    Features:
    - Automatic device detection (CUDA > Apple Silicon MPS > CPU)
    - Selective text-only encoder loading (270M vs 740M parameters)
    - Matryoshka Representation Learning (MRL) dimension truncation (128/256/512/768)
    - Task-steered query prompts and document title formatting
    - Safe bfloat16 / float32 precision (never float16)
    """

    def __init__(
        self,
        model: str | Path | None = None,
        device: str | None = None,
        truncate_dim: int | None = None,
        text_only: bool = True,
    ) -> None:
        if truncate_dim is not None and truncate_dim not in VALID_MRL_DIMS:
            raise ValueError(
                f"truncate_dim must be one of {VALID_MRL_DIMS}, got {truncate_dim}"
            )

        from sentence_transformers import SentenceTransformer

        self._model_name = resolve_model_path(model)
        self._device = detect_device(device)
        self._truncate_dim = truncate_dim
        self._text_only = text_only

        dtype = _select_safe_dtype(self._device)
        model_kwargs = {"torch_dtype": dtype}
        config_kwargs = (
            {"vision_config": None, "audio_config": None} if text_only else None
        )

        try:
            self._model = SentenceTransformer(
                self._model_name,
                device=self._device,
                truncate_dim=truncate_dim,
                model_kwargs=model_kwargs,
                config_kwargs=config_kwargs,
            )
        except TypeError:
            # Fallback for non-multimodal SentenceTransformer models that don't
            # accept vision_config/audio_config overrides.
            self._model = SentenceTransformer(
                self._model_name,
                device=self._device,
                truncate_dim=truncate_dim,
                model_kwargs=model_kwargs,
            )

        get_dim = getattr(
            self._model,
            "get_embedding_dimension",
            getattr(self._model, "get_sentence_embedding_dimension", None),
        )
        native_dim = get_dim() if callable(get_dim) else None
        self._embedding_dim = int(truncate_dim or native_dim or 768)

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    @property
    def device(self) -> str:
        return self._device

    @property
    def prompts(self) -> dict[str, str]:
        return dict(getattr(self._model, "prompts", {}) or {})

    def _supports_titled_documents(self) -> bool:
        doc_prompt = self.prompts.get("document") or self.prompts.get("Document") or ""
        return "title:" in doc_prompt and "| text:" in doc_prompt

    def encode_documents(
        self,
        texts: Sequence[str],
        titles: Sequence[str | None] | None = None,
        batch_size: int = 8,
        show_progress: bool = False,
    ) -> np.ndarray:
        """Encode document chunks into L2-normalized float32 embeddings."""
        if not texts:
            return np.empty((0, self._embedding_dim), dtype=np.float32)

        if titles is not None and len(titles) != len(texts):
            raise ValueError("titles must have the same length as texts")

        if titles is not None and self._supports_titled_documents():
            formatted = [
                f"title: {title if title else 'none'} | text: {text}"
                for title, text in zip(titles, texts)
            ]
            vectors = self._model.encode(
                formatted,
                batch_size=batch_size,
                normalize_embeddings=True,
                truncate_dim=self._truncate_dim,
                show_progress_bar=show_progress,
                convert_to_numpy=True,
            )
        else:
            vectors = self._model.encode_document(
                list(texts),
                batch_size=batch_size,
                normalize_embeddings=True,
                truncate_dim=self._truncate_dim,
                show_progress_bar=show_progress,
                convert_to_numpy=True,
            )

        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        return matrix

    def encode_query(
        self,
        query: str,
        task: str = "search",
    ) -> np.ndarray:
        """Encode a search query into a 1D L2-normalized float32 vector."""
        task_key = task.lower()
        if task_key not in VALID_TASKS:
            raise ValueError(
                f"Unsupported task '{task}'. Choose from: {', '.join(VALID_TASKS)}"
            )

        prompt_name = VALID_TASKS[task_key]
        available_prompts = self.prompts

        if prompt_name in available_prompts:
            vector = self._model.encode(
                query,
                prompt_name=prompt_name,
                normalize_embeddings=True,
                truncate_dim=self._truncate_dim,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        else:
            vector = self._model.encode_query(
                query,
                normalize_embeddings=True,
                truncate_dim=self._truncate_dim,
                show_progress_bar=False,
                convert_to_numpy=True,
            )

        return np.asarray(vector, dtype=np.float32).reshape(-1)
