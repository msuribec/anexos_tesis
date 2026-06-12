"""
RERANKING con CROSS-ENCODER.

Tras la recuperación híbrida (k'=20 candidatos),
el codificador cruzado (cross-encoder) modela explícitamente la interacción entre
la consulta (regla) y cada candidato, produciendo una puntuación de relevancia
más precisa para reordenar y seleccionar los k=5 fragmentos finales.

A diferencia de BM25/denso, que evalúan consulta y documento de forma
independiente, el cross-encoder ψ(q,d) procesa la concatenación en un único paso.

Hiperparámetros (Anexo E, Tabla A4):
  - Candidatos de entrada k'  : 20
  - Candidatos finales k      : 5

Dependencias (alternativas):
  - Amazon Bedrock Rerank (Cohere Rerank multilingüe), o
  - sentence-transformers CrossEncoder (modelo multilingüe local).

"""

from __future__ import annotations

from typing import Any

from config import RetrievalConfig
from logging_utils import configure_logging, get_logger
from sentence_transformers import CrossEncoder
logger = get_logger(__name__)

DEFAULT_LOCAL_CROSS_ENCODER = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
BEDROCK_RERANK_MODEL = "cohere.rerank-v3-5:0"


class Reranker:
    """
    Encapsula el reranking con cross-encoder del PASO 9 (§4.7, Anexo E).

    Soporta dos backends: cross-encoder local (sentence-transformers) o
    Cohere Rerank vía Amazon Bedrock. Selecciona los k=5 candidatos finales
    entre los k'=20 recuperados por la búsqueda híbrida.
    """

    def __init__(
        self,
        retrieval_cfg: RetrievalConfig | None = None,
        backend: str = "local",
        region_name: str = "us-east-1",
    ) -> None:
        self.retrieval_cfg = retrieval_cfg or RetrievalConfig.from_yaml()
        self.backend = backend
        self.region_name = region_name

    # ===========================================================================
    # Opción A — Cross-encoder local (sentence-transformers)
    # ===========================================================================

    def _rerank_local(
        self,
        rule_query_text: str,
        candidates: list[dict[str, Any]],
        top_k: int,
        model_name: str = DEFAULT_LOCAL_CROSS_ENCODER,
    ) -> list[dict[str, Any]]:
        """Reordena candidatos con un CrossEncoder local y devuelve los top_k."""
        

        model = CrossEncoder(model_name)
        pairs = [(rule_query_text, c.get("text", "")) for c in candidates]
        scores = model.predict(pairs)

        for c, s in zip(candidates, scores):
            c["rerank_score"] = float(s)

        ranked = sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)
        for pos, c in enumerate(ranked[:top_k], start=1):
            c["rerank_position"] = pos
        return ranked[:top_k]

    # ===========================================================================
    # Opción B — Cohere Rerank vía Amazon Bedrock
    # ===========================================================================

    def _rerank_bedrock(
        self,
        rule_query_text: str,
        candidates: list[dict[str, Any]],
        top_k: int,
        model_id: str = BEDROCK_RERANK_MODEL,
    ) -> list[dict[str, Any]]:
        """Reordena candidatos con Cohere Rerank vía Bedrock (bedrock-agent-runtime)."""
        import boto3

        client = boto3.client("bedrock-agent-runtime", region_name=self.region_name)
        documents = [c.get("text", "") for c in candidates]

        response = client.rerank(
            queries=[{"type": "TEXT", "textQuery": {"text": rule_query_text}}],
            sources=[
                {"type": "INLINE", "inlineDocumentSource": {"type": "TEXT", "textDocument": {"text": d}}}
                for d in documents
            ],
            rerankingConfiguration={
                "type": "BEDROCK_RERANKING_MODEL",
                "bedrockRerankingConfiguration": {
                    "numberOfResults": top_k,
                    "modelConfiguration": {"modelArn": self._model_arn(model_id)},
                },
            },
        )

        ranked: list[dict[str, Any]] = []
        for pos, result in enumerate(response["results"], start=1):
            idx = result["index"]
            c = dict(candidates[idx])
            c["rerank_score"] = float(result["relevanceScore"])
            c["rerank_position"] = pos
            ranked.append(c)
        return ranked

    def _model_arn(self, model_id: str) -> str:
        return f"arn:aws:bedrock:{self.region_name}::foundation-model/{model_id}"

    # ===========================================================================
    # Interfaz unificada
    # ===========================================================================

    def run(
        self,
        rule_query_text: str,
        candidates: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Reordena los candidatos y devuelve los k finales (Anexo E: k=5).

        backend: "local" (sentence-transformers) o "bedrock" (Cohere Rerank).
        """
        top_k = self.retrieval_cfg.final_candidates_k   # 5

        if not candidates:
            return []

        if self.backend == "bedrock":
            return self._rerank_bedrock(rule_query_text, candidates, top_k)
        return self._rerank_local(rule_query_text, candidates, top_k)


if __name__ == "__main__":
    configure_logging()
    cfg = RetrievalConfig.from_yaml()
    logger.info("Reranking: k'=%s -> k=%s", cfg.candidates_per_method, cfg.final_candidates_k)
    logger.info("Backends disponibles: 'local' (sentence-transformers), 'bedrock' (Cohere Rerank).")
