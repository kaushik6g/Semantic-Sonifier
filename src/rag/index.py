"""Section-level retrieval with a persistent content-addressed embedding cache."""

import hashlib
import json
import os
import tempfile
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np

from src.llm.schemas import Document
from src.llm.settings import Settings

KB = Path(__file__).parent / "knowledge_base"
LOCK = Lock()


def chunks(folder):
    for path in sorted(folder.glob("*.md")):
        for section in path.read_text(encoding="utf8").split("## "):
            if not section.strip():
                continue
            title, _, body = section.partition("\n")
            for i, block in enumerate(body.split("\n\n")):
                text = " ".join(block.split())
                if text:
                    yield {
                        "id": f"{path.stem}-{title.lower().replace(' ', '-')}-{i}",
                        "source": path.name,
                        "text": text,
                        "metadata": {"topic": title},
                    }


@lru_cache(maxsize=1)
def model(name):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name, device="cpu", trust_remote_code=False)


def search(query, c, folder=KB, cache=Path(".cache/knowledge.npz"), encoder=None):
    import faiss

    with LOCK:
        docs = list(chunks(folder))
        if not docs:
            return []
        keys = [
            hashlib.sha256(
                (c.embedding_model + json.dumps(d, sort_keys=True)).encode()
            ).hexdigest()
            for d in docs
        ]
        old = {}
        if cache.exists():
            with np.load(cache, allow_pickle=False) as data:
                old = dict(zip(data["keys"], data["vectors"]))

        def embed(strings):
            arr = np.array(
                (encoder or model(c.embedding_model)).encode(strings),
                dtype="float32",
                order="C",
            )
            faiss.normalize_L2(arr)
            return arr

        if list(old) != keys:
            missing = [i for i, k in enumerate(keys) if k not in old]
            if missing:
                fresh = embed(
                    [
                        docs[i]["metadata"]["topic"] + " " + docs[i]["text"]
                        for i in missing
                    ]
                )
                old.update((keys[i], v) for i, v in zip(missing, fresh))
            vectors = np.stack([old[k] for k in keys])
            cache.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=cache.parent, delete=False) as f:
                np.savez(f, keys=keys, vectors=vectors)
            os.replace(f.name, cache)
        else:
            vectors = np.stack(list(old.values()))
        # Flat inner product uses the normalized matrix itself as its index.
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        if not query:
            return []
        scores, ids = index.search(embed([query]), c.rag_top_k)
        return [
            Document(**docs[i], score=float(s))
            for s, i in zip(scores[0], ids[0])
            if i >= 0 and s >= c.rag_threshold
        ]


if __name__ == "__main__":
    search("", Settings.load())
    print("Knowledge index ready")
