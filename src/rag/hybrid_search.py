"""
RECUPERACIÓN HÍBRIDA BM25 + DENSA.

Corresponde a §5.4.2 y a los Anexos D/E. Para cada par (regla r, llamada c) se
recuperan candidatos mediante BM25 (léxico) y similitud densa (HNSW), se
normalizan ambas puntuaciones de forma independiente por consulta con min-max,
y se combinan linealmente:

    s_hybrid(d,q) = α · s̃_bm25(d,q) + (1-α) · s̃_densa(d,q)

Hiperparámetros (Anexo E — Tabla A4):
  - Peso BM25 α                 : 0,54  (calibrado en D_rag por búsqueda en grilla)
  - Candidatos por método k'    : 20
  - Normalización               : min-max por consulta

Prefiltro de metadatos (§5.4.3):
  - call_id = c          -> aislamiento de evidencia por llamada
  - speaker_role = ADVISOR -> solo fragmentos del asesor son evidencia potencial
  - doc_type = transcript_chunk

El prefiltrado Lucene HNSW ocurre ANTES del cómputo de similitud, por lo que una
consulta filtrada por call_id nunca puntúa fragmentos de otra llamada.

Dependencias:
  pip install opensearch-py>=2.5.0 numpy>=1.26.0

"""

from __future__ import annotations

from typing import Any

import numpy as np

from config import IndexingConfig, RetrievalConfig
from logging_utils import configure_logging, get_logger
from rag.embed_index import INDEX_NAME, COHERE_INPUT_TYPE_QUERY, EmbedIndexer

logger = get_logger(__name__)


class HybridSearcher:
    """
    Encapsula la recuperación híbrida BM25 + densa del PASO 8 (§5.4.2, Anexos D/E).

    Combina BM25 (léxico) y similitud densa (HNSW) con normalización min-max
    independiente y mezcla lineal ponderada por α=0,54 calibrado en D_rag.
    Aplica prefiltros de metadatos (call_id, speaker_role, doc_type) antes del
    cómputo de similitud para garantizar el aislamiento de evidencia.
    """

    def __init__(
        self,
        client,
        retrieval_cfg: RetrievalConfig | None = None,
        indexing_cfg: IndexingConfig | None = None,
        region_name: str = "us-east-1",
    ) -> None:
        self.client = client
        self.retrieval_cfg = retrieval_cfg or RetrievalConfig.from_yaml()
        self.indexing_cfg = indexing_cfg or IndexingConfig.from_yaml()
        self.region_name = region_name
        self._embedder = EmbedIndexer(self.indexing_cfg, region_name)

    # ===========================================================================
    # Normalización min-max por consulta
    # ===========================================================================

    @staticmethod
    def _minmax_normalize(scores: dict[str, float]) -> dict[str, float]:
        """
        Normaliza puntuaciones al rango [0,1] mediante min-max dentro del conjunto
        de candidatos de la consulta. Si todos los valores son iguales -> 1.0.
        """
        if not scores:
            return {}
        values = np.array(list(scores.values()), dtype=float)
        lo, hi = values.min(), values.max()
        if hi - lo < 1e-12:
            return {k: 1.0 for k in scores}
        return {k: float((v - lo) / (hi - lo)) for k, v in scores.items()}

    # ===========================================================================
    # Recuperación léxica (BM25) y densa (kNN HNSW) con prefiltro
    # ===========================================================================

    @staticmethod
    def _build_prefilter(call_id: str, speaker_role: str = "ADVISOR") -> list[dict[str, Any]]:
        """Prefiltro de metadatos: aísla la llamada y restringe al rol del asesor."""
        return [
            {"term": {"call_id": call_id}},
            {"term": {"speaker_role": speaker_role}},
            {"term": {"doc_type": "transcript_chunk"}},
        ]

    def _bm25_search(
        self,
        query_text: str,
        call_id: str,
        k_prime: int,
        index_name: str = INDEX_NAME,
        speaker_role: str = "ADVISOR",
    ) -> dict[str, float]:
        """Recuperación léxica BM25 sobre el campo de texto con analizador español."""
        body = {
            "size": k_prime,
            "query": {
                "bool": {
                    "must": {"match": {"text_indexable": query_text}},
                    "filter": self._build_prefilter(call_id, speaker_role),
                }
            },
        }
        resp = self.client.search(index=index_name, body=body)
        return {h["_source"]["chunk_id"]: h["_score"] for h in resp["hits"]["hits"]}

    def _dense_search(
        self,
        query_vector: list[float],
        call_id: str,
        k_prime: int,
        index_name: str = INDEX_NAME,
        speaker_role: str = "ADVISOR",
    ) -> dict[str, float]:
        """Recuperación densa kNN sobre el campo vector (Lucene HNSW), con prefiltro."""
        body = {
            "size": k_prime,
            "query": {
                "knn": {
                    "embedding": {
                        "vector": query_vector,
                        "k": k_prime,
                        "filter": {"bool": {"filter": self._build_prefilter(call_id, speaker_role)}},
                    }
                }
            },
        }
        resp = self.client.search(index=index_name, body=body)
        return {h["_source"]["chunk_id"]: h["_score"] for h in resp["hits"]["hits"]}

    def _attach_source_text(
        self, candidates: list[dict[str, Any]], index_name: str
    ) -> None:
        """Recupera el texto y metadatos de cada candidato por chunk_id."""
        if not candidates:
            return
        ids = [c["chunk_id"] for c in candidates]
        resp = self.client.mget(index=index_name, body={"ids": ids})
        by_id = {d["_id"]: d.get("_source", {}) for d in resp["docs"]}
        for c in candidates:
            src = by_id.get(c["chunk_id"], {})
            c["text"] = src.get("text", "")
            c["speaker_role"] = src.get("speaker_role")
            c["t_start_s"] = src.get("t_start_s")
            c["t_end_s"] = src.get("t_end_s")
            c["confidence_min"] = src.get("confidence_min")
            c["low_confidence"] = src.get("low_confidence", False)

    # ===========================================================================
    # Recuperación híbrida
    # ===========================================================================

    def run(
        self,
        rule_query_text: str,
        call_id: str,
        speaker_role: str = "ADVISOR",
        fetch_full_docs: bool = True,
        index_name: str = INDEX_NAME,
    ) -> list[dict[str, Any]]:
        """
        Ejecuta la recuperación híbrida para un par (regla, llamada).

        `rule_query_text` es el texto de la regla usado como consulta. Devuelve la
        lista de candidatos ordenada por s_hybrid descendente, con sus componentes.
        """
        k_prime = self.retrieval_cfg.candidates_per_method   # 20
        alpha = self.retrieval_cfg.hybrid_alpha              # 0.54

        query_vec = self._embedder.embed_texts(
            [rule_query_text], input_type=COHERE_INPUT_TYPE_QUERY
        )[0]

        bm25_scores = self._bm25_search(rule_query_text, call_id, k_prime,
                                        index_name, speaker_role)
        dense_scores = self._dense_search(query_vec, call_id, k_prime,
                                          index_name, speaker_role)

        bm25_norm = self._minmax_normalize(bm25_scores)
        dense_norm = self._minmax_normalize(dense_scores)

        all_ids = set(bm25_norm) | set(dense_norm)
        candidates = []
        for cid in all_ids:
            s_bm25 = bm25_norm.get(cid, 0.0)
            s_dense = dense_norm.get(cid, 0.0)
            s_hybrid = alpha * s_bm25 + (1.0 - alpha) * s_dense
            candidates.append({
                "chunk_id": cid,
                "s_bm25_norm": round(s_bm25, 4),
                "s_dense_norm": round(s_dense, 4),
                "s_hybrid": round(s_hybrid, 4),
            })

        candidates.sort(key=lambda c: c["s_hybrid"], reverse=True)

        if fetch_full_docs:
            self._attach_source_text(candidates, index_name)

        return candidates


if __name__ == "__main__":
    # Demostración de la combinación híbrida con puntuaciones sintéticas
    # (no requiere conexión a OpenSearch).
    configure_logging()
    cfg = RetrievalConfig.from_yaml()
    logger.info("α (peso BM25) = %s | k' = %s", cfg.hybrid_alpha, cfg.candidates_per_method)

    bm25 = {"c1": 14.2, "c2": 9.1, "c3": 3.5}
    dense = {"c1": 0.81, "c2": 0.88, "c4": 0.62}

    bm25_n = HybridSearcher._minmax_normalize(bm25)
    dense_n = HybridSearcher._minmax_normalize(dense)
    alpha = cfg.hybrid_alpha
    for cid in sorted(set(bm25_n) | set(dense_n)):
        s = alpha * bm25_n.get(cid, 0.0) + (1 - alpha) * dense_n.get(cid, 0.0)
        logger.info(
            "  %s: bm25_n=%.2f dense_n=%.2f -> s_hybrid=%.4f",
            cid,
            bm25_n.get(cid, 0),
            dense_n.get(cid, 0),
            s,
        )
