"""minilm_embedder.py - Frozen INT8 ONNX all-MiniLM-L6-v2 Embedder.

Phase 12 Core Component:
- Pure ONNX Runtime INT8 inference (<= 23 MB RAM, zero PyTorch dependency).
- Produces L2-normalized 384-dimensional sentence embeddings via mean pooling.
- Shared singleton embed_fn across MemoryManager, LearnedPatternStore, and SemanticToolRouter.
- Auto-downloads and caches model_quantized.onnx and tokenizer.json on first run.
- Seamless fallback to 128-dim hash embedder if offline before first download.
"""

import hashlib
import logging
import os
from pathlib import Path
import threading
import urllib.request
from typing import Any, List, Optional, Union

import numpy as np

logger = logging.getLogger("minilm_embedder")

ROOT_DIR = Path(__file__).parent.resolve()
MODEL_DIR = ROOT_DIR / "model" / "minilm"
ONNX_MODEL_PATH = MODEL_DIR / "model_quantized.onnx"
TOKENIZER_JSON_PATH = MODEL_DIR / "tokenizer.json"

ONNX_DOWNLOAD_URL = "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/onnx/model_quantized.onnx"
TOKENIZER_DOWNLOAD_URL = "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/tokenizer.json"


def fallback_128_hash_embed(text: str) -> np.ndarray:
    """Zero-dependency 128-dim hash embedding fallback for offline / constrained cold-start."""
    clean = (text or "").lower().strip()
    dim = 128
    vec = np.zeros(dim, dtype=np.float32)
    for w in clean.split():
        h = int(hashlib.md5(w.encode("utf-8")).hexdigest()[:8], 16) % dim
        vec[h] += 1.0
    for i in range(max(0, len(clean) - 2)):
        tri = clean[i : i + 3]
        h = int(hashlib.sha256(tri.encode("utf-8")).hexdigest()[:8], 16) % dim
        vec[h] += 0.5
    norm = float(np.linalg.norm(vec))
    if norm > 1e-9:
        vec /= norm
    return vec


class MiniLMEmbedder:
    """Thread-safe singleton INT8 ONNX MiniLM embedder with mean pooling and L2 normalization."""

    _instance: Optional["MiniLMEmbedder"] = None
    _init_lock = threading.Lock()

    def __init__(self, auto_init: bool = True):
        self._lock = threading.RLock()
        self.session: Optional[Any] = None
        self.tokenizer: Optional[Any] = None
        self.is_ready: bool = False
        self.dim: int = 384

        if auto_init:
            self.initialize()

    @classmethod
    def get_instance(cls, auto_init: bool = True) -> "MiniLMEmbedder":
        if cls._instance is None:
            with cls._init_lock:
                if cls._instance is None:
                    cls._instance = cls(auto_init=auto_init)
        return cls._instance

    def _download_file(self, url: str, target_path: Path, expected_min_bytes: int = 1000) -> bool:
        """Download file with chunked streaming and atomic file replacement."""
        temp_path = target_path.with_name(f"{target_path.stem}_{os.getpid()}_{threading.get_ident()}.tmp")
        try:
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) JarvisAssistant/1.0"},
            )
            with urllib.request.urlopen(req, timeout=45.0) as resp:
                with open(temp_path, "wb") as out_f:
                    while True:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        out_f.write(chunk)

            if temp_path.exists() and temp_path.stat().st_size >= expected_min_bytes:
                temp_path.replace(target_path)
                return True
        except Exception as e:
            logger.warning(f"Download failed for {url}: {e}")
            if temp_path.exists():
                try:
                    temp_path.unlink()
                except OSError:
                    pass
        return False

    def ensure_files(self) -> bool:
        """Ensure ONNX quantized model and tokenizer.json are downloaded and cached."""
        if ONNX_MODEL_PATH.exists() and TOKENIZER_JSON_PATH.exists():
            return True

        print("  -> [MiniLM Embedder] First-time setup: checking local model files in model/minilm/...")
        if not TOKENIZER_JSON_PATH.exists():
            print("  -> [MiniLM Embedder] Downloading tokenizer.json (~711KB)...")
            if not self._download_file(TOKENIZER_DOWNLOAD_URL, TOKENIZER_JSON_PATH, expected_min_bytes=100000):
                print("  -> [MiniLM Embedder] Notice: Tokenizer download failed. Will use fallback embedder.")
                return False

        if not ONNX_MODEL_PATH.exists():
            print("  -> [MiniLM Embedder] Downloading quantized INT8 all-MiniLM-L6-v2 ONNX (~23MB)...")
            if not self._download_file(ONNX_DOWNLOAD_URL, ONNX_MODEL_PATH, expected_min_bytes=5000000):
                print("  -> [MiniLM Embedder] Notice: ONNX model download failed. Will use fallback embedder.")
                return False

        return ONNX_MODEL_PATH.exists() and TOKENIZER_JSON_PATH.exists()

    def initialize(self) -> bool:
        """Load tokenizer and ONNX Runtime session with intra_op_num_threads=2."""
        with self._lock:
            if self.is_ready:
                return True

            if not self.ensure_files():
                self.is_ready = False
                self.dim = 128
                return False

            try:
                import onnxruntime as ort
                from tokenizers import Tokenizer

                # 1. Load Tokenizer
                self.tokenizer = Tokenizer.from_file(str(TOKENIZER_JSON_PATH))
                self.tokenizer.enable_truncation(max_length=128)
                self.tokenizer.enable_padding(length=128)

                # 2. Configure ONNX Runtime Session Options
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 2
                opts.inter_op_num_threads = 1
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

                self.session = ort.InferenceSession(
                    str(ONNX_MODEL_PATH),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                self.dim = 384
                self.is_ready = True
                print("  -> [MiniLM Embedder] Loaded frozen INT8 ONNX all-MiniLM-L6-v2 embedder (384-dim, <=23MB RAM).")
                return True
            except Exception as e:
                print(f"  -> [MiniLM Embedder Warning] Failed to initialize ONNX session: {e}")
                self.session = None
                self.tokenizer = None
                self.is_ready = False
                self.dim = 128
                return False

    def embed(self, text: str) -> np.ndarray:
        """Compute L2-normalized 384-dim embedding for a single text query."""
        if not text or not str(text).strip():
            return np.zeros(self.dim, dtype=np.float32)

        if not self.is_ready:
            with self._lock:
                if not self.is_ready:
                    self.initialize()

        if not self.is_ready or self.session is None or self.tokenizer is None:
            return fallback_128_hash_embed(text)

        with self._lock:
            try:
                enc = self.tokenizer.encode(str(text))
                input_ids = np.array([enc.ids], dtype=np.int64)
                attention_mask = np.array([enc.attention_mask], dtype=np.int64)
                token_type_ids = np.array([enc.type_ids], dtype=np.int64)

                inputs = {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                }
                # Include token_type_ids if model expects it
                input_names = [inp.name for inp in self.session.get_inputs()]
                if "token_type_ids" in input_names:
                    inputs["token_type_ids"] = token_type_ids

                outputs = self.session.run(None, inputs)
                last_hidden_state = outputs[0]  # Shape: (1, seq_len, 384)

                # Mean pooling with attention mask
                mask_expanded = np.expand_dims(attention_mask, axis=-1).astype(np.float32)
                sum_embeddings = np.sum(last_hidden_state * mask_expanded, axis=1)
                sum_mask = np.clip(np.sum(mask_expanded, axis=1), a_min=1e-9, a_max=None)
                mean_pooled = sum_embeddings / sum_mask

                # L2 normalize
                vec = mean_pooled[0].astype(np.float32)
                norm = float(np.linalg.norm(vec))
                if norm > 1e-9:
                    vec /= norm
                return vec
            except Exception as e:
                logger.warning(f"ONNX inference failed, using fallback: {e}")
                return fallback_128_hash_embed(text)

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        """Compute embeddings for a batch of strings, returning shape (N, dim)."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = [self.embed(t) for t in texts]
        return np.stack(vectors, axis=0)


def get_minilm_embedder() -> MiniLMEmbedder:
    """Return the shared singleton MiniLMEmbedder instance."""
    return MiniLMEmbedder.get_instance()
