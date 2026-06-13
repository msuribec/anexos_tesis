"""
ORQUESTADOR de extremo a extremo del sistema ASR + Diarización + RAG para
monitoreo de cumplimiento normativo en banca privada colombiana.

Encadena los pasos de los dos pipelines descritos en la tesis y aplica las
métricas de los artefactos de reproducibilidad publicados (metrics_*.py):

  PIPELINE ASR + DIARIZACIÓN (Gold JSON)
    AudioPreprocessor  -> SpeakerDiarizer -> WhisperTranscriber
    -> ForcedAligner   -> RoleAssigner  (Gold JSON)

  PIPELINE RAG (por par llamada-regla)
    TranscriptChunker -> EmbedIndexer -> HybridSearcher
    -> Reranker -> CallAdjudicator

  EVALUACIÓN / PRIORIZACIÓN
    SeverityEvaluator (severidad G-Eval)
    metrics_ragas (cobertura de contexto, fidelidad)
    metrics_rrf   (fusión RRF, ganancia, lift)
    metrics_classification (precision/recall/F1/bal.acc por regla)
    metrics_asr   (WER, FTWER, DER)

Los modelos de habla/LLM y los servicios cloud (Bedrock, OpenSearch) requieren
credenciales e infraestructura; este orquestador deja puntos de integración
claros y permite ejecutar por etapas. El audio real no se publica (privacidad).

Uso:
  python -m anexos_tesis.pipeline.run_pipeline --calls-manifest data/test_calls.jsonl \
      --rules-json data/rules.json \
      --lora-adapter checkpoints/whisper_largev3_lora_fin/best_lora_adapter \
      --opensearch-host my-domain.us-east-1.es.amazonaws.com \
      --output-dir runs/test
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.config import (
    AdjudicationConfig,
    EvaluationConfig,
    RetrievalConfig,
    get_config,
    set_global_seeds,
)
from src.logging_utils import configure_logging, get_logger
from src.asr.device import DEFAULT_DEVICE

logger = get_logger(__name__)


class PipelineOrchestrator:
    """
    Orquesta de extremo a extremo el pipeline ASR + RAG + evaluación (tesis EAFIT).

    Encadena las clases de cada paso del pipeline y expone tres métodos principales:
      - _run_asr: Gold JSON por llamada (pasos 1-5)
      - _run_rag: adjudicación por regla (pasos 6-11)
      - _evaluate: métricas globales de priorización y clasificación
    """

    def __init__(
        self,
        output_dir: str | Path,
        lora_adapter_dir: str | None = None,
        opensearch_host: str | None = None,
        device: str = DEFAULT_DEVICE,
        region_name: str = "us-east-1",
        rerank_backend: str = "local",
        hf_token: str | None = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.lora_adapter_dir = lora_adapter_dir
        self.device = device
        self.region_name = region_name
        self.rerank_backend = rerank_backend
        self.hf_token = hf_token

        self.opensearch_client = None
        if opensearch_host:
            from src.rag.embed_index import EmbedIndexer
            self.opensearch_client = EmbedIndexer.make_opensearch_client(
                opensearch_host, region_name=region_name
            )

    # ===========================================================================
    # PIPELINE ASR + DIARIZACIÓN -> Gold JSON
    # ===========================================================================

    def _run_asr(
        self,
        call: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Ejecuta los 5 pasos del pipeline de transcripción/diarización para una
        llamada y devuelve la Transcripción Gold JSON.

        `call` requiere: call_id, audio_path (WAV original), direction, caller_id,
        callee_id.
        """
        from src.asr.preprocess import AudioPreprocessor
        from src.asr.diarize import SpeakerDiarizer
        from src.asr.transcribe import WhisperTranscriber
        from src.asr.align import ForcedAligner
        from src.asr.assign_roles import RoleAssigner

        call_id = call["call_id"]
        d = self.output_dir

        pre = AudioPreprocessor(hf_token=self.hf_token).run(
            call_id, call["audio_path"], d / "preprocessed"
        )
        diar = SpeakerDiarizer(hf_token=self.hf_token).run(
            call_id, pre.output_path, d / "diarization"
        )
        tr = WhisperTranscriber(device=self.device).run(
            call_id, pre.output_path, d / "transcripts",
            lora_adapter_dir=self.lora_adapter_dir,
        )
        whisperx_result = {"segments": tr["_whisperx_raw"]["segments"], "language": "es"}
        aligned = ForcedAligner(device=self.device).run(
            call_id, pre.output_path, whisperx_result, diar["segments"],
            d / "aligned",
        )
        gold = RoleAssigner(region_name=self.region_name).run(
            call_id, aligned["segments"],
            call_metadata={
                "direction": call.get("direction", "Unknown"),
                "caller_id": call.get("caller_id", ""),
                "callee_id": call.get("callee_id", ""),
            },
            output_dir=d / "gold",
        )
        return gold

    # ===========================================================================
    # PIPELINE RAG -> adjudicación por regla + severidad
    # ===========================================================================

    def _run_rag(
        self,
        gold: dict[str, Any],
        rules: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Ejecuta el pipeline RAG para una llamada: fragmenta, indexa, recupera,
        reordena y adjudica las 10 reglas. Anota la severidad G-Eval.
        """
        from src.rag.chunk import TranscriptChunker
        from src.rag.embed_index import EmbedIndexer
        from src.rag.hybrid_search import HybridSearcher
        from src.rag.rerank import Reranker
        from src.rag.adjudicate import CallAdjudicator
        from src.eval.severity_geval import SeverityEvaluator

        call_id = gold["call_id"]
        retrieval_cfg = RetrievalConfig.from_yaml()
        adjud_cfg = AdjudicationConfig.from_yaml()
        eval_cfg = EvaluationConfig.from_yaml()

        call_chunks = TranscriptChunker(region_name=self.region_name).run(
            gold, self.output_dir / "chunks"
        )

        indexer = EmbedIndexer(region_name=self.region_name)
        indexer.run(self.opensearch_client, call_chunks["chunks"])

        searcher = HybridSearcher(
            self.opensearch_client,
            retrieval_cfg=retrieval_cfg,
            region_name=self.region_name,
        )
        reranker = Reranker(
            retrieval_cfg=retrieval_cfg,
            backend=self.rerank_backend,
            region_name=self.region_name,
        )

        evidence_by_rule: dict[str, list[dict[str, Any]]] = {}
        for rule in rules:
            rule_query = rule.get("full_text", rule.get("internal_description", rule.get("title", "")))
            candidates = searcher.run(rule_query, call_id)
            evidence_by_rule[rule["rule_id"]] = reranker.run(rule_query, candidates)

        adjudications = CallAdjudicator(adjud_cfg).run(
            call_id=call_id,
            call_direction=gold["call_metadata"].get("direction", "Unknown"),
            call_summary_global=call_chunks.get("resumen_global", ""),
            evidence_by_rule=evidence_by_rule,
            rules=rules,
            output_dir=self.output_dir / "adjudication",
        )

        rules_by_id = {r["rule_id"]: r for r in rules}
        adjudications = SeverityEvaluator(eval_cfg, region_name=self.region_name).run(
            adjudications, rules_by_id
        )
        return adjudications

    # ===========================================================================
    # EVALUACIÓN GLOBAL: RAGAS + RRF + clasificación
    # ===========================================================================

    def _evaluate(
        self,
        all_adjudications: list[dict[str, Any]],
        ground_truth: dict[tuple[str, str], int] | None,
    ) -> dict[str, Any]:
        """
        Aplica los artefactos de métricas publicados sobre las adjudicaciones:
          - RRF (severity, faithfulness, context_coverage), ganancia y lift
          - clasificación por regla (si hay ground truth)
        """
        import pandas as pd
        from src.eval.metrics_rrf import (
            compute_prioritization_metrics_by_rule,
            rank_by_rrf,
        )

        eval_cfg = EvaluationConfig.from_yaml()
        output_dir = self.output_dir

        rows = []
        for adj in all_adjudications:
            ragas = adj.get("ragas_metrics") or {}
            rows.append({
                "call_id": adj["call_id"],
                "rule_id": adj["rule_id"],
                "verdict": adj["verdict"],
                "verdict_binary": int(adj["verdict"] == "INFRACTION"),
                "severity_score": adj.get("severity_score"),
                "faithfulness": ragas.get("faithfulness"),
                "context_coverage": ragas.get("context_coverage"),
            })
        df = pd.DataFrame(rows)

        df_rrf = rank_by_rrf(
            df.fillna({"severity_score": 0, "faithfulness": 0, "context_coverage": 0}),
            score_cols=["severity_score", "faithfulness", "context_coverage"],
            k=eval_cfg.rrf_k_smoothing,
        )
        df_rrf.to_csv(output_dir / "ranking_rrf.csv", index=False)

        summary: dict[str, Any] = {"n_pairs": len(df_rrf)}

        if ground_truth:
            df_rrf["label"] = df_rrf.apply(
                lambda r: ground_truth.get((r["call_id"], r["rule_id"]), 0), axis=1
            )
            prioritization = compute_prioritization_metrics_by_rule(
                df_rrf, rule_col="rule_id", true_col="label", rrf_col="rrf_score",
                severity_col="severity_score",
                review_thresholds=[p / 100 for p in eval_cfg.review_thresholds_pct],
            )
            prioritization.to_csv(output_dir / "prioritization_by_rule.csv", index=False)
            summary["prioritization_csv"] = str(output_dir / "prioritization_by_rule.csv")

            from src.eval.metrics_classification import compute_metrics_by_rule
            clf = compute_metrics_by_rule(
                df_rrf, rule_col="rule_id", true_col="label",
                pred_col="verdict_binary", score_col="severity_score",
            )
            clf.to_csv(output_dir / "classification_by_rule.csv", index=False)
            summary["classification_csv"] = str(output_dir / "classification_by_rule.csv")

        with open(output_dir / "evaluation_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        return summary

    # ===========================================================================
    # MAIN
    # ===========================================================================

    def run(
        self,
        calls: list[dict[str, Any]],
        rules: list[dict[str, Any]],
        ground_truth: dict[tuple[str, str], int] | None = None,
    ) -> dict[str, Any] | None:
        """Ejecuta el pipeline completo sobre todas las llamadas y retorna el resumen."""
        self.output_dir.mkdir(parents=True, exist_ok=True)

        all_adjudications: list[dict[str, Any]] = []
        for call in calls:
            logger.info("=== Procesando llamada %s ===", call["call_id"])
            gold = self._run_asr(call)
            if self.opensearch_client is not None:
                adjudications = self._run_rag(gold, rules)
                all_adjudications.extend(adjudications)

        if all_adjudications:
            summary = self._evaluate(all_adjudications, ground_truth)
            logger.info("Evaluación completada: %s", summary)
            return summary

        logger.info("Pipeline ASR completado (sin etapa RAG: no se indicó --opensearch-host).")
        return None


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="Orquestador del pipeline")
    parser.add_argument("--calls-manifest", required=True,
                        help="JSONL con llamadas: call_id, audio_path, direction, caller_id, callee_id.")
    parser.add_argument("--rules-json", required=True,
                        help="JSON con las 10 reglas: rule_id, title, internal_description, full_text.")
    parser.add_argument("--lora-adapter", default=None,
                        help="Directorio best_lora_adapter (finetune_whisper_lora.py).")
    parser.add_argument("--opensearch-host", default=None,
                        help="Host de Amazon OpenSearch (omitir para solo-ASR).")
    parser.add_argument("--ground-truth-json", default=None,
                        help="(Opcional) JSON {call_id: {rule_id: 0/1}} para métricas.")
    parser.add_argument("--output-dir", default="runs/default")
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--rerank-backend", default="local", choices=["local", "bedrock"])
    parser.add_argument("--hf-token", default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    set_global_seeds(args.seed)
    get_config()

    with open(args.rules_json, encoding="utf-8") as f:
        rules = json.load(f)
    calls = [json.loads(line) for line in open(args.calls_manifest, encoding="utf-8") if line.strip()]

    ground_truth = None
    if args.ground_truth_json:
        with open(args.ground_truth_json, encoding="utf-8") as f:
            gt_raw = json.load(f)
        ground_truth = {
            (cid, rid): int(v)
            for cid, rules_map in gt_raw.items()
            for rid, v in rules_map.items()
        }

    orchestrator = PipelineOrchestrator(
        output_dir=args.output_dir,
        lora_adapter_dir=args.lora_adapter,
        opensearch_host=args.opensearch_host,
        device=args.device,
        region_name=args.region,
        rerank_backend=args.rerank_backend,
        hf_token=args.hf_token,
    )
    orchestrator.run(calls, rules, ground_truth)
