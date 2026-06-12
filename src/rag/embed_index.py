"""
EMBEBIMIENTO (Cohere v3) + INDEXACIÓN (OpenSearch HNSW).

Corresponde a §5.4.2 y al Anexo D. Embebe los fragmentos con Cohere Embed
Multilingual v3 (dimensión 1024) vía Amazon Bedrock y los indexa en un único
índice de Amazon OpenSearch Service con motor Lucene HNSW para el vector y el
analizador español incorporado para el campo de texto BM25.

Hiperparámetros (Anexo D — Tabla A3):
  - Modelo de embedding   : cohere.embed-multilingual-v3
  - Dimensión             : 1024
  - Motor vectorial       : Lucene HNSW
  - HNSW m                : 16
  - HNSW ef_construction  : 128
  - Analizador BM25       : español (OpenSearch built-in)
  - Campo doc_type        : transcript_chunk | manual_rule

El motor Lucene HNSW aplica los prefiltros de metadatos ANTES del cómputo de
similitud vectorial (pre-filtrado genuino), garantizando el aislamiento de
evidencia por call_id (§5.4.2).

Dependencias:
  pip install opensearch-py>=2.5.0 boto3>=1.34.0

"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from config import IndexingConfig
from logging_utils import configure_logging, get_logger

logger = get_logger(__name__)

INDEX_NAME = "compliance_chunks"
COHERE_EMBED_MODEL = "cohere.embed-multilingual-v3"
COHERE_INPUT_TYPE_DOC = "search_document"
COHERE_INPUT_TYPE_QUERY = "search_query"


class EmbedIndexer:
    """
    Encapsula el embebimiento Cohere v3 e indexación OpenSearch HNSW del PASO 7 (§5.4.2, Anexo D).

    Embebe con Cohere Embed Multilingual v3 (dim 1024) vía Bedrock e indexa en
    OpenSearch con Lucene HNSW y analizador español para BM25.
    """

    def __init__(
        self,
        cfg: IndexingConfig | None = None,
        region_name: str = "us-east-1",
    ) -> None:
        self.cfg = cfg or IndexingConfig.from_yaml()
        self.region_name = region_name

    # ===========================================================================
    # 1. Embebimiento con Cohere Embed Multilingual v3 (Bedrock)
    # ===========================================================================

    def embed_texts(
        self,
        texts: list[str],
        input_type: str = COHERE_INPUT_TYPE_DOC,
        batch_size: int = 96,
    ) -> list[list[float]]:
        """
        Embebe una lista de textos con Cohere v3 vía Bedrock. Devuelve vectores de
        dimensión 1024. `input_type` debe ser search_document al indexar y
        search_query al consultar.
        """
        import boto3

        client = boto3.client("bedrock-runtime", region_name=self.region_name)
        vectors: list[list[float]] = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            body = json.dumps({"texts": batch, "input_type": input_type})
            response = client.invoke_model(modelId=self.cfg.embedding_model, body=body)
            payload = json.loads(response["body"].read())
            vectors.extend(payload["embeddings"])

        return vectors

    # ===========================================================================
    # 2. Creación del índice OpenSearch (Lucene HNSW + analizador español)
    # ===========================================================================

    def _build_index_mapping(self) -> dict[str, Any]:
        """
        Construye el mapping del índice con:
          - campo vector knn_vector (Lucene HNSW, m y ef_construction del Anexo D)
          - campo de texto con analizador español (BM25)
          - metadatos para prefiltrado: call_id, speaker_role, doc_type
        """
        return {
            "settings": {
                "index": {
                    "knn": True,
                    "knn.algo_param.ef_search": 100,
                },
                "analysis": {"analyzer": {"default": {"type": self.cfg.text_analyzer}}},
            },
            "mappings": {
                "properties": {
                    "chunk_id": {"type": "keyword"},
                    "call_id": {"type": "keyword"},
                    "doc_type": {"type": "keyword"},
                    "rule_id": {"type": "keyword"},
                    "speaker_role": {"type": "keyword"},
                    "t_start_s": {"type": "float"},
                    "t_end_s": {"type": "float"},
                    "confidence_min": {"type": "float"},
                    "low_confidence": {"type": "boolean"},
                    "text": {"type": "text", "analyzer": self.cfg.text_analyzer},
                    "text_indexable": {"type": "text", "analyzer": self.cfg.text_analyzer},
                    "embedding": {
                        "type": "knn_vector",
                        "dimension": self.cfg.embedding_dimension,
                        "method": {
                            "name": "hnsw",
                            "engine": "lucene",
                            "space_type": "cosinesimil",
                            "parameters": {
                                "m": self.cfg.hnsw_m,
                                "ef_construction": self.cfg.hnsw_ef_construction,
                            },
                        },
                    },
                }
            },
        }

    def _create_index(self, client, index_name: str = INDEX_NAME) -> None:
        """Crea el índice si no existe."""
        if not client.indices.exists(index=index_name):
            client.indices.create(index=index_name, body=self._build_index_mapping())

    # ===========================================================================
    # 3. Indexación de fragmentos (transcripción + manual)
    # ===========================================================================

    def run(
        self,
        client,
        chunks: list[dict[str, Any]],
        index_name: str = INDEX_NAME,
    ) -> int:
        """
        Embebe e indexa una lista de fragmentos (transcripción o manual).

        Para fragmentos de transcripción se embebe `text_indexable` (con cabecera);
        para reglas del manual se embebe `text_indexable` de la regla.
        Devuelve el número de documentos indexados.
        """
        from opensearchpy import helpers

        self._create_index(client, index_name)

        texts = [c["text_indexable"] for c in chunks]
        vectors = self.embed_texts(texts, input_type=COHERE_INPUT_TYPE_DOC)

        actions = []
        for chunk, vec in zip(chunks, vectors):
            doc = {
                "chunk_id": chunk["chunk_id"],
                "call_id": chunk.get("call_id"),
                "doc_type": chunk["doc_type"],
                "rule_id": chunk.get("rule_id"),
                "speaker_role": chunk.get("speaker_role"),
                "t_start_s": chunk.get("t_start_s"),
                "t_end_s": chunk.get("t_end_s"),
                "confidence_min": chunk.get("confidence_min"),
                "low_confidence": chunk.get("low_confidence", False),
                "text": chunk.get("text", chunk.get("text_indexable")),
                "text_indexable": chunk["text_indexable"],
                "embedding": vec,
            }
            actions.append({"_index": index_name, "_id": chunk["chunk_id"], "_source": doc})

        helpers.bulk(client, actions)
        client.indices.refresh(index=index_name)
        return len(actions)

    @staticmethod
    def make_opensearch_client(
        host: str,
        port: int = 443,
        region_name: str = "us-east-1",
        service: str = "es",
    ):
        """Crea un cliente de OpenSearch autenticado con SigV4 (IAM)."""
        import boto3
        from opensearchpy import OpenSearch, RequestsHttpConnection, AWSV4SignerAuth

        credentials = boto3.Session().get_credentials()
        auth = AWSV4SignerAuth(credentials, region_name, service)
        return OpenSearch(
            hosts=[{"host": host, "port": port}],
            http_auth=auth,
            use_ssl=True,
            verify_certs=True,
            connection_class=RequestsHttpConnection,
            pool_maxsize=20,
        )


if __name__ == "__main__":
    import argparse

    configure_logging()
    parser = argparse.ArgumentParser(description="Embebido Cohere v3 + índice HNSW (Anexo D).")
    parser.add_argument("--chunks-json", required=True, help="Salida de rag_p1_chunk.py.")
    parser.add_argument("--opensearch-host", required=True)
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--manual-json", default=None,
                        help="(Opcional) JSON con las 10 reglas para indexar el manual.")
    args = parser.parse_args()

    indexer = EmbedIndexer(region_name=args.region)
    client = EmbedIndexer.make_opensearch_client(args.opensearch_host, region_name=args.region)

    with open(args.chunks_json, encoding="utf-8") as f:
        call_chunks = json.load(f)["chunks"]

    n = indexer.run(client, call_chunks)
    logger.info("Fragmentos de transcripción indexados: %s", n)

    if args.manual_json:
        from rag.chunk import TranscriptChunker
        with open(args.manual_json, encoding="utf-8") as f:
            rules = json.load(f)
        manual_chunks = TranscriptChunker.chunk_manual(rules)
        m = indexer.run(client, manual_chunks)
        logger.info("Reglas del manual indexadas: %s", m)
