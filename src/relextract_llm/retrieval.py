"""Embedding-based demonstration retrieval.

Training texts (the entity-marked variant) are embedded once per
(dataset, fold) with a local embedding model served by Ollama and cached under
``results/cache/``. Nearest neighbours are by cosine similarity.

Used by two selection strategies (see ``demos.py``):

* ``retrieval``      the n nearest training examples to the evaluated text
* ``hard_negative``  for each positive demonstration, the nearest training
                     example labelled with the null type
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import ollama

from relextract_llm.data import ROOT, RelationExample, load_train

EMBED_MODEL = "nomic-embed-text"
CACHE_DIR = ROOT / "results" / "cache"
BATCH = 256


class Embedder:
    def __init__(self, model: str = EMBED_MODEL, client: Optional[ollama.Client] = None,
                 exclude_texts: Optional[Dict[Optional[int], set]] = None):
        self.model = model
        self.client = client or ollama.Client(timeout=600)
        # fold -> texts of the evaluation sample in that fold (None for datasets without folds);
        # these are never retrieved as demonstrations
        self.exclude_texts: Dict[Optional[int], set] = exclude_texts or {}
        self._pools: Dict[Tuple[str, Optional[int]], Tuple[List[RelationExample], np.ndarray]] = {}
        self._lock = threading.Lock()   # the runner calls nearest() from several threads

    # -- embeddings ------------------------------------------------------------

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), BATCH):
            r = self.client.embed(model=self.model, input=texts[i:i + BATCH])
            out.extend(r.embeddings)
        m = np.asarray(out, dtype=np.float32)
        m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-9
        return m

    def _pool(self, dataset: str, fold: Optional[int]) -> Tuple[List[RelationExample], np.ndarray]:
        key = (dataset, fold)
        if key in self._pools:
            return self._pools[key]
        with self._lock:
            if key in self._pools:
                return self._pools[key]
            train = load_train(dataset, fold)
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            path = CACHE_DIR / f"emb__{self.model}__{dataset}__train_{fold if fold is not None else 0}.npz"
            if path.exists():
                z = np.load(path, allow_pickle=False)
                ids, M = list(z["ids"]), z["M"]
                if ids != [e.id for e in train]:
                    path.unlink()
            if not path.exists():
                print(f"[retrieval] embedding {len(train)} training texts for {dataset} fold={fold}")
                M = self.embed_texts([e.text_with_entity_marker for e in train])
                np.savez(path, ids=np.array([e.id for e in train]), M=M)
            self._pools[key] = (train, M)
            return self._pools[key]

    def _excluded(self, train: List[RelationExample], fold: Optional[int]) -> np.ndarray:
        texts = self.exclude_texts.get(fold)
        if not texts:
            return np.zeros(len(train), dtype=bool)
        return np.array([e.text in texts for e in train])

    # -- queries ---------------------------------------------------------------

    def nearest(self, dataset: str, fold: Optional[int], ex: RelationExample, n: int) -> List[RelationExample]:
        train, M = self._pool(dataset, fold)
        q = self.embed_texts([ex.text_with_entity_marker])[0]
        sims = M @ q
        sims[self._excluded(train, fold)] = -np.inf
        idx = [i for i in np.argsort(-sims)[:n] if sims[i] > -np.inf]
        # most similar last, so it sits closest to the query in the prompt
        return [train[i] for i in idx[::-1]]

    def nearest_with_type(self, dataset: str, fold: Optional[int], anchors: List[RelationExample],
                          relation_type: str, per_anchor: int = 1) -> List[RelationExample]:
        """For each anchor, its nearest training examples with the given label."""
        train, M = self._pool(dataset, fold)
        mask = np.array([e.relation.relation_type == relation_type for e in train])
        mask &= ~self._excluded(train, fold)
        if not mask.any():
            return []
        Q = self.embed_texts([a.text_with_entity_marker for a in anchors])
        sims = Q @ M.T
        sims[:, ~mask] = -np.inf
        chosen: List[RelationExample] = []
        seen = {a.id for a in anchors}
        for row in sims:
            for i in np.argsort(-row):
                if row[i] == -np.inf:
                    break
                if train[i].id not in seen:
                    chosen.append(train[i]); seen.add(train[i].id)
                    if sum(1 for _ in chosen) % per_anchor == 0:
                        break
        return chosen
