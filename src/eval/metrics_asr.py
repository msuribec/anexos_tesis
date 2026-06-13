"""
Cálculo de WER, FTWER y DER para el pipeline de transcripción
y diarización de banca privada colombiana.

Fuente metodológica:
  Uribe Cano, M.S. (2026). Integración de ASR y RAG para
  monitoreo de cumplimiento normativo. Universidad EAFIT.
  Ecuaciones 3, 4 y 5 de la tesis.

Dependencias:
  pip install jiwer>=3.0.0 pandas>=2.2.0 numpy>=1.26.0
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from src.logging_utils import configure_logging, get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Dependencia: jiwer para alineación de Levenshtein (WER base)
# ---------------------------------------------------------------------------
try:
    import jiwer
except ImportError as e:
    raise ImportError("Instala jiwer: pip install jiwer>=3.0.0") from e


# ===========================================================================
# 1. WER — Tasa de Error de Palabras (Word Error Rate)
# Ecuación 3: WER = (S + D + I) / N
# ===========================================================================

def compute_wer(
    references: list[str],
    hypotheses: list[str],
    return_counts: bool = False,
) -> float | dict:
    """
    Calcula el WER global sobre una lista de pares (referencia, hipótesis).

    Parámetros
    ----------
    references  : lista de transcripciones de referencia (ground truth).
    hypotheses  : lista de hipótesis del sistema ASR.
    return_counts : si True, devuelve también S, D, I, N.

    Retorna
    -------
    WER ∈ [0, ∞) como fracción (0.073 = 7,3 %).
    Si return_counts=True, devuelve un dict con 'wer', 'S', 'D', 'I', 'N'.
    """
    assert len(references) == len(hypotheses), (
        f"Longitudes distintas: {len(references)} referencias vs "
        f"{len(hypotheses)} hipótesis."
    )

    measures = jiwer.compute_measures(references, hypotheses)
    wer = measures["wer"]

    if return_counts:
        return {
            "wer": wer,
            "S": measures["substitutions"],
            "D": measures["deletions"],
            "I": measures["insertions"],
            "N": measures["hits"] + measures["substitutions"] + measures["deletions"],
        }
    return wer


# ===========================================================================
# 2. FTWER — Tasa de Error en Palabras Financieras
# Ecuación 4: FTWER = Σ_{i ∈ T} 1[e_i = 1] / |T|
# donde T es el lexicón de términos financieros y e_i ∈ {0,1}
# ===========================================================================

def compute_ftwer(
    references: list[str],
    hypotheses: list[str],
    financial_lexicon: set[str],
    normalize: bool = True,
) -> float:
    """
    Calcula el FTWER restringido al lexicón de términos financieros.

    Para cada término del lexicón que aparece en la referencia se verifica
    si fue correctamente transcrito en la hipótesis. Un error (e_i=1) se
    registra cuando el término no aparece en el fragmento de hipótesis
    correspondiente (comparación por ventana de alineación Levenshtein).

    Implementación simplificada: se alinean los tokens con jiwer y se
    filtran los errores de sustitución/deleción cuya referencia pertenece
    al lexicón financiero.

    Parámetros
    ----------
    references       : transcripciones de referencia.
    hypotheses       : hipótesis ASR.
    financial_lexicon: conjunto de términos financieros (en minúsculas,
                       sin signos de puntuación). Ver lexicon_financiero().
    normalize        : si True, normaliza el texto antes de comparar.

    Retorna
    -------
    FTWER ∈ [0, 1].
    """
    if normalize:
        references = [_normalize_text(r) for r in references]
        hypotheses = [_normalize_text(h) for h in hypotheses]
        financial_lexicon = {_normalize_text(t) for t in financial_lexicon}

    total_financial_terms = 0
    error_financial_terms = 0

    for ref, hyp in zip(references, hypotheses):
        ref_tokens = ref.split()
        hyp_tokens = hyp.split()

        # Alineación token a token con jiwer
        ops = jiwer.process_words(ref, hyp)
        alignment = ops.alignments[0]  # primera (y única) secuencia de alineación

        ref_idx = 0
        hyp_idx = 0

        for chunk in alignment:
            op_type = chunk.type  # "equal", "substitute", "delete", "insert"
            ref_len = chunk.ref_end_idx - chunk.ref_start_idx
            hyp_len = chunk.hyp_end_idx - chunk.hyp_start_idx

            if op_type == "equal":
                for i in range(ref_len):
                    tok = ref_tokens[chunk.ref_start_idx + i]
                    if tok in financial_lexicon:
                        total_financial_terms += 1
                        # e_i = 0 (correcto)

            elif op_type in ("substitute", "delete"):
                for i in range(ref_len):
                    tok = ref_tokens[chunk.ref_start_idx + i]
                    if tok in financial_lexicon:
                        total_financial_terms += 1
                        error_financial_terms += 1  # e_i = 1

            # "insert" no contribuye a errores de términos de referencia

    if total_financial_terms == 0:
        return 0.0

    return error_financial_terms / total_financial_terms


def lexicon_financiero() -> set[str]:
    """
    Lexicón de ejemplo de términos financieros y regulatorios relevantes
    para la banca privada colombiana.

    En producción, este lexicón se construye a partir de la documentación
    interna del área de cumplimiento y el conocimiento experto acumulado
    durante la revisión manual de llamadas (§4.3 de la tesis).
    """
    return {
        # Productos de inversión
        "fondo", "fiducia", "portafolio", "cartera", "acción", "acciones",
        "bono", "bonos", "cdt", "cdts", "etf", "divisa", "divisas",
        "derivado", "derivados", "opción", "opciones", "futuro", "futuros",
        "swap", "commodities", "renta", "fija", "variable",
        # Riesgo y rentabilidad
        "rentabilidad", "rendimiento", "utilidad", "pérdida", "riesgo",
        "volatilidad", "liquidez", "diversificación", "benchmark",
        "garantizado", "garantía", "capital", "patrimonio",
        # Regulatorio
        "sarlaft", "sfc", "superfinanciera", "circular", "reglamento",
        "cumplimiento", "normativa", "infracción", "compliance",
        "idoneidad", "perfil", "kyc", "aml", "lavado", "activos",
        "financiación", "terrorismo", "sarlaft", "sipla",
        # Suitability y asesoría
        "adecuación", "asesor", "asesoría", "recomendación", "objetivo",
        "horizonte", "plazo", "tolerancia", "perfil", "inversionista",
        # Costos y comisiones
        "comisión", "spread", "tasa", "costo", "cargo", "administración",
        "gestión", "mantenimiento", "retiro", "penalidad",
    }


# ===========================================================================
# 3. DER — Tasa de Error de Diarización (Diarization Error Rate)
# Ecuación 5: DER = (t_FA + t_MISS + t_CONF) / t_ref
# ===========================================================================

def compute_der(
    reference_rttm: str | Path,
    hypothesis_rttm: str | Path,
    collar_s: float = 0.25,
    ignore_overlap: bool = False,
) -> dict:
    """
    Calcula el DER a partir de archivos RTTM (Rich Transcription Time Marked).

    DER = (t_FA + t_MISS + t_CONF) / t_ref

    donde:
      t_FA   = tiempo de falsa alarma (silencio clasificado como habla)
      t_MISS = tiempo de habla no detectada
      t_CONF = tiempo de confusión de hablante
      t_ref  = tiempo total de habla en la referencia

    Parámetros
    ----------
    reference_rttm  : ruta al archivo RTTM de referencia (anotación manual).
    hypothesis_rttm : ruta al archivo RTTM de la hipótesis (sistema).
    collar_s        : margen de tolerancia en segundos en los cambios de turno
                      (estándar NIST: 0.25 s).
    ignore_overlap  : si True, ignora segmentos con solapamiento de hablantes.

    Retorna
    -------
    Dict con claves: 'der', 'false_alarm', 'missed_speech',
                     'speaker_confusion', 'total_ref_time'.

    Nota: Esta función requiere la librería pyannote.metrics o dscore.
    Aquí se implementa una versión directa sobre segmentos RTTM.
    """
    try:
        from pyannote.metrics.diarization import DiarizationErrorRate
        from pyannote.core import Annotation, Segment
    except ImportError:
        raise ImportError(
            "Instala pyannote.metrics: pip install pyannote.metrics>=3.2"
        )

    def parse_rttm(path: str | Path) -> Annotation:
        annotation = Annotation()
        with open(path) as f:
            for line in f:
                parts = line.strip().split()
                if not parts or parts[0] != "SPEAKER":
                    continue
                # RTTM: SPEAKER file_id channel onset dur <NA> <NA> speaker_id <NA> <NA>
                onset = float(parts[3])
                dur = float(parts[4])
                speaker = parts[7]
                annotation[Segment(onset, onset + dur)] = speaker
        return annotation

    ref = parse_rttm(reference_rttm)
    hyp = parse_rttm(hypothesis_rttm)

    metric = DiarizationErrorRate(collar=collar_s, skip_overlap=ignore_overlap)
    components = metric(ref, hyp, detailed=True)

    der = components["diarization error rate"]
    false_alarm = components["false alarm"] / components["total"]
    missed_speech = components["missed detection"] / components["total"]
    speaker_confusion = components["confusion"] / components["total"]

    return {
        "der": der,
        "false_alarm_rate": false_alarm,
        "missed_speech_rate": missed_speech,
        "speaker_confusion_rate": speaker_confusion,
        "total_ref_time_s": components["total"],
    }


def compute_der_from_segments(
    reference_segments: list[dict],
    hypothesis_segments: list[dict],
) -> dict:
    """
    Versión alternativa que opera sobre listas de segmentos en formato dict.

    Cada segmento es: {"t_start": float, "t_end": float, "speaker": str}

    Esta implementación simplificada calcula DER como suma de tiempos mal
    asignados dividida por el tiempo total de referencia (sin collar).
    Para evaluación rigurosa usar compute_der() con archivos RTTM.
    """
    t_ref = sum(s["t_end"] - s["t_start"] for s in reference_segments)
    if t_ref == 0:
        return {"der": 0.0, "false_alarm_rate": 0.0,
                "missed_speech_rate": 0.0, "speaker_confusion_rate": 0.0,
                "total_ref_time_s": 0.0}

    # Construir timeline a resolución 10 ms (como en la tesis)
    resolution_s = 0.010
    t_max = max(
        max(s["t_end"] for s in reference_segments),
        max(s["t_end"] for s in hypothesis_segments),
    )
    n_frames = int(np.ceil(t_max / resolution_s))

    ref_labels = np.full(n_frames, "", dtype=object)
    hyp_labels = np.full(n_frames, "", dtype=object)

    for seg in reference_segments:
        s = int(seg["t_start"] / resolution_s)
        e = int(seg["t_end"] / resolution_s)
        ref_labels[s:e] = seg["speaker"]

    for seg in hypothesis_segments:
        s = int(seg["t_start"] / resolution_s)
        e = int(seg["t_end"] / resolution_s)
        hyp_labels[s:e] = seg["speaker"]

    ref_speech = ref_labels != ""
    hyp_speech = hyp_labels != ""

    t_fa = np.sum(~ref_speech & hyp_speech) * resolution_s
    t_miss = np.sum(ref_speech & ~hyp_speech) * resolution_s
    t_conf = np.sum(
        ref_speech & hyp_speech & (ref_labels != hyp_labels)
    ) * resolution_s

    der = (t_fa + t_miss + t_conf) / t_ref

    return {
        "der": der,
        "false_alarm_rate": t_fa / t_ref,
        "missed_speech_rate": t_miss / t_ref,
        "speaker_confusion_rate": t_conf / t_ref,
        "total_ref_time_s": t_ref,
    }


# ===========================================================================
# UTILIDADES INTERNAS
# ===========================================================================

def _normalize_text(text: str) -> str:
    """Normalización básica de texto para comparación."""
    import re
    text = text.lower()
    text = re.sub(r"[^a-záéíóúñü\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ===========================================================================
# EJECUCIÓN DE EJEMPLO
# ===========================================================================

if __name__ == "__main__":
    configure_logging()
    # --- WER ---
    refs = [
        "el producto tiene una rentabilidad esperada del ocho por ciento anual",
        "el cliente solicitó información sobre el fondo de renta fija",
    ]
    hyps = [
        "el producto tiene una rentabilidad esperada del ocho por siento anual",
        "el cliente solicitó información sobre el fondo de renta fija",
    ]

    wer = compute_wer(refs, hyps)
    wer_detail = compute_wer(refs, hyps, return_counts=True)
    logger.info("WER: %.4f (%.1f%%)", wer, wer * 100)
    logger.info(
        "  S=%s, D=%s, I=%s, N=%s",
        wer_detail["S"],
        wer_detail["D"],
        wer_detail["I"],
        wer_detail["N"],
    )

    # --- FTWER ---
    lexicon = lexicon_financiero()
    ftwer = compute_ftwer(refs, hyps, lexicon)
    logger.info("FTWER: %.4f (%.1f%%)", ftwer, ftwer * 100)

    # --- DER (versión simplificada sobre segmentos) ---
    ref_segs = [
        {"t_start": 0.0, "t_end": 5.2, "speaker": "ASESOR"},
        {"t_start": 5.5, "t_end": 10.1, "speaker": "CLIENTE"},
        {"t_start": 10.3, "t_end": 18.0, "speaker": "ASESOR"},
    ]
    hyp_segs = [
        {"t_start": 0.0, "t_end": 5.0, "speaker": "ASESOR"},
        {"t_start": 5.2, "t_end": 10.0, "speaker": "CLIENTE"},
        {"t_start": 10.2, "t_end": 18.1, "speaker": "ASESOR"},
    ]
    der_result = compute_der_from_segments(ref_segs, hyp_segs)
    logger.info("DER: %.4f (%.1f%%)", der_result["der"], der_result["der"] * 100)
    logger.info(
        "  FA=%.1f%%  MISS=%.1f%%  CONF=%.1f%%",
        der_result["false_alarm_rate"] * 100,
        der_result["missed_speech_rate"] * 100,
        der_result["speaker_confusion_rate"] * 100,
    )
    logger.info("  t_ref=%.1fs", der_result["total_ref_time_s"])
