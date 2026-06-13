import json
import argparse
import sys
from src.logging_utils import configure_logging,get_logger
from src.asr.device import DEFAULT_DEVICE


configure_logging()
logger = get_logger(__name__)

def demo_chunk(parser: argparse.ArgumentParser, remaining_args: list[str]):
    from src.rag.chunk import TranscriptChunker
    

    parser.add_argument("--gold-json", required=True, help="Salida de asr_p5_assign_roles.py.")
    parser.add_argument("--output-dir", default="data/chunks")
    parser.add_argument("--no-summary", action="store_true",
                        help="No llamar a Nova Pro (resumen vacío, útil para pruebas).")
    args = parser.parse_args(remaining_args)

    with open(args.gold_json, encoding="utf-8") as f:
        gold = json.load(f)

    chunker = TranscriptChunker()
    res = chunker.run(gold, args.output_dir, compute_summary=not args.no_summary)
    logger.info("Fragmentos generados: %s", res["n_chunks"])


def demo_embed_index(parser: argparse.ArgumentParser, remaining_args: list[str]):

    import src.rag.embed_index as EmbedIndexer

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
        from src.rag.chunk import TranscriptChunker
        with open(args.manual_json, encoding="utf-8") as f:
            rules = json.load(f)
        manual_chunks = TranscriptChunker.chunk_manual(rules)
        m = indexer.run(client, manual_chunks)
        logger.info("Reglas del manual indexadas: %s", m)


def hybrid_search_demo():

    from src.config import IndexingConfig, RetrievalConfig
    from src.rag.hybrid_search import HybridSearcher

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





if __name__ == "__main__":
    first_parser = argparse.ArgumentParser(add_help=False)
    first_parser.add_argument("--demo", choices=["chunk", "embed_index", "hybrid_search", "rerank"], required=True,)
    first_args, remaining_args = first_parser.parse_known_args()

    second_parser = argparse.ArgumentParser(
        prog=f"{sys.argv[0]} {first_args.demo}"
    )


    match first_args.demo:
        case "chunk":
            demo_chunk(second_parser,remaining_args)
        case "embed_index":
            demo_embed_index(second_parser,remaining_args)
        case "hybrid_search":
            hybrid_search_demo()