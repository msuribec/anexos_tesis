"""
FRAGMENTACIÓN DE TEXTO + CABECERAS CONTEXTUALES.

Corresponde a §5.4.1 y al Anexo D. Fragmenta tanto la transcripción Gold JSON
como el manual de cumplimiento, e inyecta una cabecera contextual a cada
fragmento antes del embebimiento.

Reglas de fragmentación de transcripciones (Anexo D — Tabla A3):
  1. Se respetan los límites de cambio de hablante: cada cambio de rol inicia
     un nuevo fragmento indexable.
  2. Dentro de una secuencia continua del mismo hablante, los segmentos
     contiguos se fusionan hasta alcanzar un máximo de 220 palabras o hasta
     detectar un silencio > 30 s entre segmentos.
  3. Tras la primera fase, se fusionan pares consecutivos del mismo hablante
     donde alguno tenga menos de 15 palabras.

Manual de cumplimiento:
  - Se fragmenta a nivel de regla: cada una de las 10 reglas produce al menos
    un fragmento indexable. Sin solapamiento ni umbral de confianza.

Cabecera contextual (§5.4.1):
  [RESUMEN DE LLAMADA: {resumen_global}]
  [{ROL} | {t_inicio}s-{t_fin}s | conf:{conf_min:.2f}]
  [CONTEXTO | turno cliente anterior] {turno_cliente}

Los fragmentos con low_confidence heredan el marcador textual
[BAJA CONFIANZA ASR, no usar como evidencia primaria].

Dependencias:
  pip install boto3>=1.34.0   (Nova Pro para resumen_global)

"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.config import ChunkingConfig
from src.logging_utils import configure_logging, get_logger

logger = get_logger(__name__)

LOW_CONFIDENCE_MARKER = "[BAJA CONFIANZA ASR, no usar como evidencia primaria]"

CHUNK_HEADER_TEMPLATE = (
    "[RESUMEN DE LLAMADA: {resumen_global}]\n"
    "[{ROL} | {t_inicio}s-{t_fin}s | conf:{conf_min:.2f}]\n"
    "[CONTEXTO | turno cliente anterior] {turno_cliente}"
)


class TranscriptChunker:
    """
    Encapsula la fragmentación de texto y generación de cabeceras del PASO 6 (§5.4.1, Anexo D).

    Fragmenta la transcripción Gold JSON respetando cambios de hablante,
    tope de 220 palabras y silencios > 30 s. Inyecta cabeceras contextuales
    con resumen global (Nova Pro) antes del embebimiento.
    """

    def __init__(
        self,
        cfg: ChunkingConfig | None = None,
        region_name: str = "us-east-1",
    ) -> None:
        self.cfg = cfg or ChunkingConfig.from_yaml()
        self.region_name = region_name

    # ===========================================================================
    # Utilidades internas
    # ===========================================================================

    @staticmethod
    def _word_count(text: str) -> int:
        return len(text.split())

    @staticmethod
    def _new_chunk(seg: dict[str, Any]) -> dict[str, Any]:
        return {
            "role": seg["role"],
            "t_start_s": seg["t_start_s"],
            "t_end_s": seg["t_end_s"],
            "text": seg["text"],
            "confidence_min": seg.get("confidence_min", 1.0),
            "low_confidence": bool(seg.get("low_confidence", False)),
            "source_segment_ids": [seg.get("segment_id")],
        }

    @staticmethod
    def _extend_chunk(chunk: dict[str, Any], seg: dict[str, Any], text_key: str = "text") -> None:
        chunk["text"] = (chunk["text"] + " " + seg[text_key]).strip()
        chunk["t_end_s"] = seg["t_end_s"]
        chunk["confidence_min"] = min(chunk["confidence_min"], seg.get("confidence_min", 1.0))
        chunk["low_confidence"] = chunk["low_confidence"] or bool(seg.get("low_confidence", False))
        chunk["source_segment_ids"] = chunk.get("source_segment_ids", []) + seg.get(
            "source_segment_ids", [seg.get("segment_id")]
        )

    # ===========================================================================
    # 1. Fragmentación de transcripciones (respeta hablante / 220 palabras / 30 s)
    # ===========================================================================

    def _chunk_transcript(self, segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        Fragmenta los segmentos Gold JSON de una llamada según las reglas del Anexo D.
        """
        # ---- Fase 1: fusión por hablante con tope de 220 palabras y silencio 30 s ----
        chunks: list[dict[str, Any]] = []
        current: dict[str, Any] | None = None

        for seg in segments:
            if current is None:
                current = self._new_chunk(seg)
                continue

            same_speaker = seg["role"] == current["role"]
            gap = seg["t_start_s"] - current["t_end_s"]
            would_exceed = self._word_count(current["text"] + " " + seg["text"]) > self.cfg.max_chunk_words
            long_silence = gap > self.cfg.silence_threshold_for_new_chunk_s

            if same_speaker and not would_exceed and not long_silence:
                self._extend_chunk(current, seg)
            else:
                chunks.append(current)
                current = self._new_chunk(seg)

        if current is not None:
            chunks.append(current)

        # ---- Fase 2: fusionar pares consecutivos del mismo hablante si alguno < 15 palabras ----
        merged: list[dict[str, Any]] = []
        for chunk in chunks:
            if (
                merged
                and merged[-1]["role"] == chunk["role"]
                and (
                    self._word_count(merged[-1]["text"]) < self.cfg.min_chunk_words_for_fusion
                    or self._word_count(chunk["text"]) < self.cfg.min_chunk_words_for_fusion
                )
            ):
                self._extend_chunk(merged[-1], chunk, text_key="text")
            else:
                merged.append(chunk)

        for i, chunk in enumerate(merged):
            chunk["chunk_index"] = i
        return merged

    # ===========================================================================
    # 2. Resumen global de la llamada (Nova Pro) para la cabecera
    # ===========================================================================

    def _generate_summary(self, segments: list[dict[str, Any]]) -> str:
        """
        Genera un resumen factual de 2-3 oraciones del propósito de la llamada con
        Amazon Nova Pro (temperatura 0). Solo se usa como contexto auxiliar de
        indexación; NUNCA como evidencia primaria de una infracción (§5.4.1).
        """
        import boto3

        transcript = "\n".join(f"[{s['role']}] {s['text']}" for s in segments)[:12000]
        prompt = (
            "Resume en máximo "
            f"{self.cfg.summary_max_sentences} oraciones, de forma factual y neutral, el "
            "propósito principal de la siguiente llamada de asesoría financiera. No "
            "emitas juicios de cumplimiento ni inventes información.\n\n"
            f"{transcript}\n\nResumen:"
        )

        client = boto3.client("bedrock-runtime", region_name=self.region_name)
        response = client.converse(
            modelId=self.cfg.summary_model,
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"temperature": 0.0, "maxTokens": 160},
        )
        return response["output"]["message"]["content"][0]["text"].strip()

    # ===========================================================================
    # 3. Inyección de cabecera contextual
    # ===========================================================================

    @staticmethod
    def _inject_header(
        chunk: dict[str, Any],
        resumen_global: str,
        turno_cliente_anterior: str,
    ) -> str:
        """Construye el texto indexable: cabecera contextual + texto del fragmento."""
        header = CHUNK_HEADER_TEMPLATE.format(
            resumen_global=resumen_global,
            ROL=chunk["role"],
            t_inicio=int(chunk["t_start_s"]),
            t_fin=int(chunk["t_end_s"]),
            conf_min=chunk.get("confidence_min", 1.0),
            turno_cliente=turno_cliente_anterior or "(sin turno previo)",
        )
        body = chunk["text"]
        if chunk.get("low_confidence"):
            body = f"{LOW_CONFIDENCE_MARKER} {body}"
        return f"{header}\n{body}"

    # ===========================================================================
    # 4. Fragmentación del manual de cumplimiento (a nivel de regla)
    # ===========================================================================

    @staticmethod
    def chunk_manual(rules: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        Fragmenta el manual a nivel de regla. Cada regla:
          {rule_id, title, internal_description, full_text}
        produce un fragmento indexable de doc_type=manual_rule.
        """
        manual_chunks = []
        for rule in rules:
            manual_chunks.append({
                "chunk_id": f"RULE-{rule['rule_id']}",
                "doc_type": "manual_rule",
                "rule_id": rule["rule_id"],
                "title": rule.get("title", ""),
                "text_indexable": (
                    f"[REGLA {rule['rule_id']}] {rule.get('title', '')}\n"
                    f"{rule.get('full_text', rule.get('internal_description', ''))}"
                ),
            })
        return manual_chunks

    # ===========================================================================
    # Orquestación por llamada
    # ===========================================================================

    def run(
        self,
        gold_json: dict[str, Any],
        output_dir: str | Path,
        compute_summary: bool = True,
    ) -> dict[str, Any]:
        """
        Construye los fragmentos indexables de una llamada a partir de su Gold JSON.

        Solo los fragmentos del ASESOR son evidencia potencial (§5.4.3), pero se
        indexan todos los roles para cobertura de contexto; el filtro por rol se
        aplica en la recuperación (rag_p3_hybrid_search.py).
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        call_id = gold_json["call_id"]
        segments = gold_json["segments"]

        resumen_global = self._generate_summary(segments) if compute_summary else ""

        raw_chunks = self._chunk_transcript(segments)

        indexable_chunks = []
        last_client_turn = ""
        for chunk in raw_chunks:
            text_indexable = self._inject_header(chunk, resumen_global, last_client_turn)
            indexable_chunks.append({
                "chunk_id": f"{call_id}-chunk-{chunk['chunk_index']:04d}",
                "call_id": call_id,
                "doc_type": "transcript_chunk",
                "speaker_role": chunk["role"],
                "t_start_s": chunk["t_start_s"],
                "t_end_s": chunk["t_end_s"],
                "confidence_min": chunk.get("confidence_min", 1.0),
                "low_confidence": chunk.get("low_confidence", False),
                "text": chunk["text"],
                "text_indexable": text_indexable,
                "source_segment_ids": chunk.get("source_segment_ids", []),
            })
            if chunk["role"] == "CLIENTE":
                last_client_turn = chunk["text"][:400]

        out = {
            "call_id": call_id,
            "resumen_global": resumen_global,
            "n_chunks": len(indexable_chunks),
            "chunks": indexable_chunks,
        }
        with open(output_dir / f"{call_id}.chunks.json", "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        return out


if __name__ == "__main__":
    import argparse

    configure_logging()
    parser = argparse.ArgumentParser(description="Fragmentación + cabeceras (Anexo D).")
    parser.add_argument("--gold-json", required=True, help="Salida de asr_p5_assign_roles.py.")
    parser.add_argument("--output-dir", default="data/chunks")
    parser.add_argument("--no-summary", action="store_true",
                        help="No llamar a Nova Pro (resumen vacío, útil para pruebas).")
    args = parser.parse_args()

    with open(args.gold_json, encoding="utf-8") as f:
        gold = json.load(f)

    chunker = TranscriptChunker()
    res = chunker.run(gold, args.output_dir, compute_summary=not args.no_summary)
    logger.info("Fragmentos generados: %s", res["n_chunks"])
