from __future__ import annotations

import functools
import os
import re
import zlib
from pathlib import Path
from typing import Callable

import numpy as np

DEFAULT_MODEL = Path(__file__).resolve().parents[3] / "models" / "minilm"
Embed = Callable[[str], np.ndarray]


class MiniLMEmbedder:
    """Sentence embedding on the local CPU (all-MiniLM-L6-v2 in ONNX form). Nothing leaves here."""

    def __init__(self, folder: Path):
        import onnxruntime
        from tokenizers import Tokenizer

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        self._tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self._tokenizer.enable_truncation(256)
        self._session = onnxruntime.InferenceSession(str(folder / "model.onnx"), options)
        self._inputs = {i.name for i in self._session.get_inputs()}
        self._cache: dict[str, np.ndarray] = {}

    def __call__(self, text: str) -> np.ndarray:
        if text not in self._cache:
            ids = np.array([self._tokenizer.encode(text).ids])
            feed = {"input_ids": ids, "attention_mask": np.ones_like(ids),
                    "token_type_ids": np.zeros_like(ids)}
            hidden = self._session.run(None, {k: v for k, v in feed.items() if k in self._inputs})
            vector = hidden[0][0].mean(0)
            self._cache[text] = vector / np.linalg.norm(vector)
        return self._cache[text]


def hashing_embedder(text: str, size: int = 512) -> np.ndarray:
    """Word-and-trigram fallback for machines without the model file. Weaker but deterministic."""
    vector = np.zeros(size)
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        padded = f"#{word}#"
        for piece in [word] + [padded[i:i + 3] for i in range(len(padded) - 2)]:
            vector[zlib.crc32(piece.encode()) % size] += 1
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector


@functools.lru_cache(maxsize=1)
def load_embedder() -> tuple[str, Embed]:
    """Return (name, embedder), loaded once per process. A calibration is tied to the name."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    folder = Path(os.environ.get("RAGOV_EMBEDDER", DEFAULT_MODEL))
    if (folder / "model.onnx").exists():
        return "all-MiniLM-L6-v2", MiniLMEmbedder(folder)
    return "hashing", hashing_embedder
