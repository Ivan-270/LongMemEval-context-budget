"""Normalized BGE embeddings with a reusable, disk-backed cache."""
import hashlib
import json
import sqlite3
from time import perf_counter

import numpy as np

from retrieval_methods import QUERY_PREFIX_BGE

BGE_MODEL = "BAAI/bge-small-en-v1.5"
BGE_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
QWEN_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
QWEN_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"


class Embedder:
    def __init__(self, device, precision, batch_size):
        import torch
        from sentence_transformers import SentenceTransformer

        if device == "auto":
            if torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("Metal unavailable. Run from native macOS Terminal or specify --device cpu.")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable.")
        if precision == "auto":
            precision = "float16" if device in {"mps", "cuda"} else "float32"
        if device == "cpu" and precision == "float16":
            raise ValueError("Use --precision float32 on CPU.")
        self.batch_size = batch_size
        self.model = SentenceTransformer(BGE_MODEL, revision=BGE_REVISION, device=device)
        if precision == "float16":
            self.model.half()
        self.model.max_seq_length = 512
        self.dim = self.model.get_embedding_dimension()
        self.signature = {
            "model": BGE_MODEL, "revision": BGE_REVISION, "device": device,
            "precision": precision, "max_length": 512, "cache_dtype": "float16",
        }

    def encode(self, texts):
        return self.model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        )

    def query(self, question):
        return self.encode([QUERY_PREFIX_BGE + question])[0].astype(np.float32)


class EmbeddingCache:
    def __init__(self, directory, embedder, versions):
        self.embedder = embedder
        directory.mkdir(parents=True, exist_ok=True)
        identity = json.dumps({**embedder.signature, "versions": versions,
                               "batch_size": embedder.batch_size}, sort_keys=True)
        namespace = hashlib.sha256(identity.encode()).hexdigest()[:20]
        self.path = directory / f"bge-{namespace}.sqlite3"
        self.db = sqlite3.connect(self.path, timeout=60)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA cache_size=-32768")
        self.db.execute("CREATE TABLE IF NOT EXISTS vectors (key BLOB PRIMARY KEY, vector BLOB NOT NULL)"
                        " WITHOUT ROWID")

    def close(self):
        self.db.close()

    def encode(self, texts):
        keys = [hashlib.blake2b(text.encode(), digest_size=20).digest() for text in texts]
        unique = dict(zip(keys, texts))
        vectors = {}
        unique_keys = list(unique)
        for i in range(0, len(unique_keys), 500):
            batch = unique_keys[i:i + 500]
            parameters = ",".join("?" for _ in batch)
            for key, vector in self.db.execute(
                f"SELECT key, vector FROM vectors WHERE key IN ({parameters})", batch
            ):
                vectors[key] = np.frombuffer(vector, dtype="<f2")
        missing = sorted((key for key in unique if key not in vectors),
                         key=lambda key: len(unique[key]))
        encode_seconds = 0.0
        step = self.embedder.batch_size * 12
        for i in range(0, len(missing), step):
            batch = missing[i:i + step]
            start = perf_counter()
            encoded = self.embedder.encode([unique[key] for key in batch]).astype("<f2")
            encode_seconds += perf_counter() - start
            with self.db:
                self.db.executemany(
                    "INSERT OR IGNORE INTO vectors VALUES (?, ?)",
                    ((key, vector.tobytes()) for key, vector in zip(batch, encoded)),
                )
            vectors.update(zip(batch, encoded))
        if not keys:
            return np.empty((0, self.embedder.dim), dtype=np.float32), 0, 0, 0.0
        matrix = np.stack([vectors[key] for key in keys]).astype(np.float32)
        return matrix, len(unique), len(missing), encode_seconds
