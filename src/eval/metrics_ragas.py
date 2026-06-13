"""
Cálculo de métricas RAGAS (Cobertura de Contexto y Fidelidad)
y puntuación de severidad G-Eval para el pipeline de cumplimiento
normativo en banca privada colombiana.

Métricas (§3.8 y §4.5 de la tesis):
  - Cobertura de Contexto (CC):  Ecuación 9
  - Fidelidad (F):               Ecuación 10
  - Severidad G-Eval:            Ecuación 11 (via logits del LLM)

Fuente metodológica:
  Uribe Cano, M.S. (2026). Universidad EAFIT.
  Es et al. (2025). RAGAS. arXiv:2309.15217.
  Liu et al. (2023). G-Eval. arXiv:2303.16634.

Dependencias:
  pip install ragas>=0.1.9 pandas>=2.2.0 numpy>=1.26.0 boto3>=1.34.0
"""

from __future__ import annotations

import json
import math
from typing import Sequence

import numpy as np
import pandas as pd

from src.logging_utils import configure_logging, get_logger

logger = get_logger(__name__)


# ===========================================================================
# 1. Cobertura de Contexto (Context Coverage — CC)
# Ecuación 9: CC(q, C, r) = |{s ∈ sent(r) : ∃c ∈ C, s se infiere de c}| / |sent(r)|
# ===========================================================================

def compute_context_coverage_llm(
    query: str,
    retrieved_chunks: list[str],
    reference_answer: str,
    llm_client,
    model_id: str = "claude-sonnet-4-6",
) -> float:
    """
    Calcula la Cobertura de Contexto (CC) usando un LLM como juez.

    Para cada oración del contexto de referencia (notas del experto de
    cumplimiento), determina si puede inferirse de alguno de los fragmentos
    recuperados.

    Parámetros
    ----------
    query            : consulta de auditoría (regla evaluada).
    retrieved_chunks : fragmentos recuperados del índice.
    reference_answer : anotaciones del experto de cumplimiento (ground truth).
    llm_client       : cliente LLM (e.g., boto3 client para Bedrock).
    model_id         : modelo LLM para evaluación.

    Retorna
    -------
    CC ∈ [0, 1].
    """
    import re

    sentences = _split_sentences(reference_answer)
    if not sentences:
        return 1.0

    context = "\n\n".join(
        [f"[Fragmento {i+1}]: {c}" for i, c in enumerate(retrieved_chunks)]
    )

    covered = 0
    for sentence in sentences:
        prompt = f"""Determina si la siguiente afirmación puede inferirse directamente
de los fragmentos de evidencia proporcionados.

Afirmación: "{sentence}"

Fragmentos de evidencia:
{context}

Responde SOLO con "SI" si la afirmación puede inferirse de los fragmentos,
o "NO" si no puede inferirse. No incluyas ningún otro texto."""

        response = _call_llm(llm_client, model_id, prompt, max_tokens=10)
        if "SI" in response.upper():
            covered += 1

    return covered / len(sentences)


def compute_context_coverage_batch(
    records: list[dict],
    llm_client,
    model_id: str = "claude-sonnet-4-6",
) -> pd.DataFrame:
    """
    Calcula CC para una lista de registros {query, chunks, reference}.

    Parámetros
    ----------
    records : lista de dicts con claves:
              'call_id', 'rule_id', 'query', 'retrieved_chunks', 'reference_answer'

    Retorna
    -------
    DataFrame con call_id, rule_id y context_coverage.
    """
    results = []
    for rec in records:
        cc = compute_context_coverage_llm(
            query=rec["query"],
            retrieved_chunks=rec["retrieved_chunks"],
            reference_answer=rec["reference_answer"],
            llm_client=llm_client,
            model_id=model_id,
        )
        results.append({
            "call_id": rec["call_id"],
            "rule_id": rec["rule_id"],
            "context_coverage": cc,
        })
    return pd.DataFrame(results)


# ===========================================================================
# 2. Fidelidad (Faithfulness — F)
# Ecuación 10: F(y, C) = |{a ∈ afirmaciones(y) : a se infiere de C}| / |afirmaciones(y)|
# ===========================================================================

def compute_faithfulness_llm(
    generated_response: str,
    retrieved_chunks: list[str],
    llm_client,
    model_id: str = "claude-sonnet-4-6",
) -> float:
    """
    Calcula la Fidelidad (F) de la respuesta generada respecto al contexto.

    Descompone la respuesta en afirmaciones atómicas y verifica cuáles
    están sustentadas por los fragmentos recuperados.

    Parámetros
    ----------
    generated_response : respuesta generada por el adjudicador (justification).
    retrieved_chunks   : fragmentos de contexto usados para generar la respuesta.
    llm_client         : cliente LLM para el juez.
    model_id           : modelo LLM.

    Retorna
    -------
    F ∈ [0, 1]. Una baja fidelidad indica alucinaciones.
    """
    # Paso 1: Extraer afirmaciones atómicas
    decompose_prompt = f"""Descompone el siguiente texto en afirmaciones atómicas
independientes. Devuelve SOLO una lista JSON de strings.

Texto: "{generated_response}"

Responde SOLO con una lista JSON como: ["afirmación 1", "afirmación 2", ...]"""

    atomic_claims_str = _call_llm(llm_client, model_id, decompose_prompt, max_tokens=512)

    try:
        atomic_claims = json.loads(atomic_claims_str)
    except json.JSONDecodeError:
        # Fallback: dividir por puntos
        atomic_claims = [s.strip() for s in generated_response.split(".") if s.strip()]

    if not atomic_claims:
        return 1.0

    context = "\n\n".join(
        [f"[Fragmento {i+1}]: {c}" for i, c in enumerate(retrieved_chunks)]
    )

    # Paso 2: Verificar cada afirmación contra el contexto
    supported = 0
    for claim in atomic_claims:
        verify_prompt = f"""¿Puede inferirse la siguiente afirmación a partir de los
fragmentos de evidencia?

Afirmación: "{claim}"

Fragmentos:
{context}

Responde SOLO con "SI" o "NO"."""
        response = _call_llm(llm_client, model_id, verify_prompt, max_tokens=10)
        if "SI" in response.upper():
            supported += 1

    return supported / len(atomic_claims)


# ===========================================================================
# 3. Severidad G-Eval (Ecuación 11)
# Severidad_{c,r} = Σ_{s=1}^{S_max} s · p_s
# donde p_s = exp(ℓ_s) / Σ_{s'} exp(ℓ_{s'})
# ===========================================================================

def compute_severity_g_eval(
    call_id: str,
    rule_id: str,
    verdict: str,
    evidence_text: str,
    llm_client,
    model_id: str = "meta.llama3-1-70b-instruct-v1:0",
    s_max: int = 5,
) -> float | None:
    """
    Calcula la puntuación de severidad continua mediante G-Eval.

    Utiliza la distribución interna del modelo (logits) sobre tokens de
    puntuación {1, 2, 3, 4, 5} para derivar una puntuación continua.

    Parámetros
    ----------
    call_id       : identificador de la llamada.
    rule_id       : identificador de la regla.
    verdict       : veredicto del adjudicador ("INFRACTION", "NO_INFRACTION",
                    "INCONCLUSIVE").
    evidence_text : texto de evidencia citada en el veredicto.
    llm_client    : cliente boto3 para Amazon Bedrock.
    model_id      : modelo para G-Eval (Meta Llama 3.1 70B Instruct).
    s_max         : escala máxima de severidad (5 en la tesis).

    Retorna
    -------
    Puntuación continua en [1, s_max] si verdict=INFRACTION.
    None si verdict=NO_INFRACTION o INCONCLUSIVE.
    """
    if verdict != "INFRACTION":
        return None

    severity_prompt = f"""Evalúa la severidad de la siguiente infracción regulatoria
en una escala del 1 al {s_max}, donde 1 es mínima y {s_max} es máxima gravedad.

Regla infringida: {rule_id}
Evidencia: "{evidence_text}"

Responde SOLO con un número entero del 1 al {s_max}."""

    # En producción, extraer logits del payload de respuesta (Bedrock API)
    # y calcular la distribución de probabilidad sobre los tokens {1,...,S_max}.
    # Aquí se simula con la respuesta textual como fallback.
    response_text = _call_llm(
        llm_client, model_id, severity_prompt,
        max_tokens=5,
        extract_logits_for_tokens=[str(s) for s in range(1, s_max + 1)],
    )

    # Si los logits están disponibles (implementación real en Bedrock):
    if isinstance(response_text, dict) and "logits" in response_text:
        logits = response_text["logits"]  # dict: {"1": l1, "2": l2, ...}
        scores = list(range(1, s_max + 1))
        log_probs = np.array([logits.get(str(s), -100) for s in scores])
        probs = np.exp(log_probs - log_probs.max())
        probs /= probs.sum()
        severity = float(np.dot(scores, probs))
        return severity

    # Fallback: parsear la respuesta textual
    try:
        score = int(str(response_text).strip()[0])
        return float(max(1, min(s_max, score)))
    except (ValueError, IndexError):
        return float(s_max / 2)  # valor neutral como fallback


def compute_severity_batch(
    adjudication_results: list[dict],
    llm_client,
    model_id: str = "meta.llama3-1-70b-instruct-v1:0",
    s_max: int = 5,
) -> pd.DataFrame:
    """
    Calcula la severidad G-Eval para una lista de resultados del adjudicador.

    Parámetros
    ----------
    adjudication_results : lista de dicts del esquema adjudicator_output_v1.

    Retorna
    -------
    DataFrame con call_id, rule_id, verdict, severity_score.
    """
    rows = []
    for result in adjudication_results:
        evidence_text = " | ".join(
            c.get("text_excerpt", "") for c in result.get("evidence_citations", [])
        )
        severity = compute_severity_g_eval(
            call_id=result["call_id"],
            rule_id=result["rule_id"],
            verdict=result["verdict"],
            evidence_text=evidence_text,
            llm_client=llm_client,
            model_id=model_id,
            s_max=s_max,
        )
        rows.append({
            "call_id":        result["call_id"],
            "rule_id":        result["rule_id"],
            "verdict":        result["verdict"],
            "severity_score": severity,
        })
    return pd.DataFrame(rows)


# ===========================================================================
# UTILIDADES INTERNAS
# ===========================================================================

def _split_sentences(text: str) -> list[str]:
    """Divide un texto en oraciones."""
    import re
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in sentences if len(s.strip()) > 5]


def _call_llm(
    client,
    model_id: str,
    prompt: str,
    max_tokens: int = 512,
    extract_logits_for_tokens: list[str] | None = None,
) -> str | dict:
    """
    Wrapper genérico para llamadas a LLM vía Amazon Bedrock.
    En producción, usar boto3 client con invoke_model.
    """
    # Implementación real (boto3 Bedrock):
    # body = json.dumps({
    #     "prompt": prompt,
    #     "max_gen_len": max_tokens,
    #     "temperature": 0,
    # })
    # response = client.invoke_model(modelId=model_id, body=body)
    # result = json.loads(response["body"].read())
    # return result.get("generation", "")

    # Placeholder para entorno sin credenciales:
    raise NotImplementedError(
        "Configura un cliente boto3 real para Amazon Bedrock "
        "o un cliente Anthropic para usar esta función.\n"
        "Ejemplo:\n"
        "  import boto3\n"
        "  client = boto3.client('bedrock-runtime', region_name='us-east-1')\n"
        "  compute_context_coverage_llm(..., llm_client=client)"
    )


# ===========================================================================
# EJECUCIÓN DE EJEMPLO (sin llamadas LLM)
# ===========================================================================

if __name__ == "__main__":
    configure_logging()
    # Demostración de cálculo de CC y F usando datos sintéticos
    # con cálculo manual (sin LLM)

    logger.info("=== Ejemplo de cálculo RAGAS (sintético, sin LLM) ===")

    # CC sintético: 5 oraciones de referencia, 4 cubiertas
    n_sentences = 5
    n_covered = 4
    cc = n_covered / n_sentences
    logger.info(
        "Cobertura de Contexto (CC): %.2f  (%s/%s oraciones)",
        cc,
        n_covered,
        n_sentences,
    )

    # F sintético: 6 afirmaciones atómicas, 5 sustentadas
    n_claims = 6
    n_supported = 5
    f = n_supported / n_claims
    logger.info(
        "Fidelidad (F):              %.2f  (%s/%s afirmaciones)",
        f,
        n_supported,
        n_claims,
    )

    # G-Eval sintético: distribución sobre {1,...,5}
    logits = np.array([-1.2, -0.3, 0.5, 1.8, 0.9])  # scores brutos
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    severity = float(np.dot(np.arange(1, 6), probs))
    logger.info(
        "Severidad G-Eval:           %.2f  (distribución: %s)",
        severity,
        np.round(probs, 3),
    )

    logger.info("Resultados de la tesis (mediana sobre conjunto de prueba):")
    logger.info("  CC mediana = 0.87")
    logger.info("  F  mediana = 0.84")
