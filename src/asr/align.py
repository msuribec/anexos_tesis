"""
ALINEACIÓN FORZADA (wav2vec2) + ASIGNACIÓN DE HABLANTE A NIVEL DE PALABRA.

La alineación forzada con wav2vec2 refina las marcas
temporales a nivel de palabra y provee puntuaciones de confianza por palabra
(framework WhisperX). Posteriormente, cada palabra se asocia al hablante
correspondiente combinando los tiempos de palabra con los segmentos de
diarización del PASO 2.

Se marca `low_confidence = true` en los segmentos cuya confianza media cae por
debajo de un umbral, heredando el marcador textual
`[BAJA CONFIANZA ASR, no usar como evidencia primaria]` (§5.3.1).

Entrada:
  - Resultado de WhisperX (PASO 3) con segmentos transcritos.
  - Segmentos de diarización (PASO 2) con etiquetas SPEAKER_xx.

Salida: segmentos con palabras alineadas, confianza y hablante asignado.

Modelo:
  - Alineación : wav2vec2 (alineación forzada, marcas a nivel de palabra)

Dependencias:
  pip install whisperx>=3.1.1 torch>=2.2.0

"""

from __future__ import annotations

import json
import argparse
from pathlib import Path
from typing import Any
import pandas as pd
import whisperx
from src.logging_utils import  get_logger
from src.asr.device import DEFAULT_DEVICE, resolve_whisperx_device

logger = get_logger(__name__)

# Umbral de confianza media por debajo del cual un segmento se marca como
# baja confianza ASR. La tesis define el marcador pero no un valor numérico
# único; 0,55 es un valor operativo conservador y configurable.
LOW_CONFIDENCE_THRESHOLD = 0.55
LOW_CONFIDENCE_MARKER = "[BAJA CONFIANZA ASR, no usar como evidencia primaria]"


class ForcedAligner:
    """
    Encapsula la alineación forzada y asignación de hablantes del PASO 4 (§5.2).

    Usa wav2vec2 (vía WhisperX) para refinar las marcas temporales a nivel de
    palabra y asignar cada palabra al hablante correcto según los segmentos de
    diarización del PASO 2.
    """

    def __init__(
        self,
        device: str = DEFAULT_DEVICE,
        low_confidence_threshold: float = LOW_CONFIDENCE_THRESHOLD,
    ) -> None:
        self.requested_device = device
        self.device = resolve_whisperx_device(device, logger)
        self.low_confidence_threshold = low_confidence_threshold
        logger.info("WhisperX alignment runtime: device=%s", self.device)

    @staticmethod
    def _majority_speaker(words: list[dict[str, Any]]) -> str | None:
        """Devuelve el hablante mayoritario entre las palabras de un segmento."""
        counts: dict[str, int] = {}
        for w in words:
            spk = w.get("speaker")
            if spk:
                counts[spk] = counts.get(spk, 0) + 1
        if not counts:
            return None
        return max(counts, key=counts.get)

    def run(
        self,
        call_id: str,
        audio_path: str | Path,
        whisperx_result: dict[str, Any],
        diarization_segments: list[dict[str, Any]],
        output_dir: str | Path,
    ) -> dict[str, Any]:
        """
        Alinea con wav2vec2 y asigna hablantes a cada palabra/segmento.

        Devuelve los segmentos enriquecidos con: palabras (texto, t_start, t_end,
        score), confianza media del segmento, hablante (SPEAKER_xx) y bandera
        low_confidence.
        """


        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        audio = whisperx.load_audio(str(audio_path))

        # 1) Alineación forzada con wav2vec2 (marcas y confianza por palabra)
        align_model, metadata = whisperx.load_align_model(
            language_code="es", device=self.device
        )
        aligned = whisperx.align(
            whisperx_result["segments"],
            align_model,
            metadata,
            audio,
            self.device,
            return_char_alignments=False,
        )

        # 2) Asignación de hablante por palabra usando los segmentos de diarización
        diar_df = pd.DataFrame(diarization_segments)
        if not diar_df.empty:
            diar_df = diar_df.rename(columns={"t_start": "start", "t_end": "end"})
            aligned = whisperx.assign_word_speakers(diar_df, aligned)

        # 3) Construir segmentos finales con confianza media y bandera low_confidence
        segments_out: list[dict[str, Any]] = []
        for i, seg in enumerate(aligned.get("segments", [])):
            words = seg.get("words", [])
            scores = [w["score"] for w in words if "score" in w and w["score"] is not None]
            conf_mean = float(sum(scores) / len(scores)) if scores else 0.0
            conf_min = float(min(scores)) if scores else 0.0

            speaker = seg.get("speaker") or self._majority_speaker(words)
            low_conf = conf_mean < self.low_confidence_threshold

            text = seg.get("text", "").strip()
            if low_conf:
                text = f"{LOW_CONFIDENCE_MARKER} {text}"

            segments_out.append({
                "id": i,
                "t_start": round(seg.get("start", 0.0), 3),
                "t_end": round(seg.get("end", 0.0), 3),
                "speaker": speaker,
                "text": text,
                "confidence_mean": round(conf_mean, 4),
                "confidence_min": round(conf_min, 4),
                "low_confidence": low_conf,
                "words": [
                    {
                        "word": w.get("word", ""),
                        "t_start": round(w.get("start", 0.0), 3) if w.get("start") is not None else None,
                        "t_end": round(w.get("end", 0.0), 3) if w.get("end") is not None else None,
                        "score": round(w.get("score", 0.0), 4) if w.get("score") is not None else None,
                        "speaker": w.get("speaker"),
                    }
                    for w in words
                ],
            })

        result = {
            "call_id": call_id,
            "audio_path": str(audio_path),
            "alignment_model": "wav2vec2",
            "low_confidence_threshold": self.low_confidence_threshold,
            "n_segments": len(segments_out),
            "n_low_confidence_segments": sum(s["low_confidence"] for s in segments_out),
            "segments": segments_out,
        }

        with open(output_dir / f"{call_id}.aligned.json", "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        return result

