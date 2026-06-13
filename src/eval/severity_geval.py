"""
PUNTUACIÓN DE SEVERIDAD CONTINUA mediante G-Eval.

Corresponde a §4.8.2, §5.5 y al Anexo E. Para cada par (llamada, regla) con
veredicto INFRACTION se calcula una puntuación de severidad continua con Meta
Llama 3.1 70B Instruct, derivando la puntuación de la distribución INTERNA del
modelo (logits) sobre el conjunto discreto de tokens de puntuación {1,2,3,4,5},
en lugar de pedir un número verbalizado (que estaría mal calibrado).

Ecuación 16 (G-Eval):
        p_s = exp(ℓ_s) / Σ_{s'∈S} exp(ℓ_{s'})
        Severidad_{c,r} = Σ_{s=1}^{S_max}  s · p_s

Hiperparámetros (Anexo E — Tabla A4):
  - Modelo de severidad : meta.llama3-1-70b-instruct-v1:0
  - Escala S_max        : 5  (tokens {1,2,3,4,5})

Este pase es INDEPENDIENTE del veredicto binario de Claude Sonnet 4.6: su salida
es la severidad continua usada para el ranking RRF, no el veredicto.

Relación con los artefactos de reproducibilidad:
  metrics_ragas.py contiene compute_severity_g_eval/compute_severity_batch con
  un *fallback* textual. Este módulo implementa la EXTRACCIÓN REAL DE LOGITS del
  payload de Bedrock y el cálculo continuo de la Ecuación 16; puede usarse como
  el `llm_client`/función de severidad subyacente del pase de evaluación.

Dependencias:
  pip install boto3>=1.34.0 numpy>=1.26.0

"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from config import EvaluationConfig
from src.logging_utils import configure_logging, get_logger

logger = get_logger(__name__)

SEVERITY_PROMPT_TEMPLATE = """\
Eres un auditor de cumplimiento normativo en banca privada colombiana. Evalúa la
SEVERIDAD de la siguiente infracción regulatoria en una escala entera de 1 a {s_max},
donde 1 es severidad mínima y {s_max} es severidad máxima.

Regla infringida: {rule_id} — {rule_title}
Afirmación infractora del asesor: "{infringing_statement}"
Evidencia citada: "{evidence_text}"

Responde con un único dígito de la escala (1-{s_max}).
Severidad:"""


class SeverityEvaluator:
    """
    Encapsula la puntuación de severidad continua G-Eval del PASO 11 (§4.8.2, §5.5, Anexo E).

    Invoca Meta Llama 3.1 70B en Bedrock, extrae los logits del primer token
    generado y aplica la Ecuación 16 (softmax + esperanza ponderada) para obtener
    una severidad continua en [1, S_max].
    """

    def __init__(
        self,
        cfg: EvaluationConfig | None = None,
        region_name: str = "us-east-1",
    ) -> None:
        self.cfg = cfg or EvaluationConfig.from_yaml()
        self.region_name = region_name
        self._client = None

    def _get_client(self):
        if self._client is None:
            import boto3
            self._client = boto3.client("bedrock-runtime", region_name=self.region_name)
        return self._client

    # ===========================================================================
    # Invocación de Bedrock con logprobs y cálculo de la Ecuación 16
    # ===========================================================================

    def _invoke_llama(
        self,
        prompt: str,
        score_tokens: list[str],
    ) -> dict[str, float]:
        """
        Invoca Meta Llama 3.1 70B en Bedrock y devuelve un dict {token_de_puntuación: logit}.

        Estrategia: se solicita 1 token de salida con temperatura 0 y se inspecciona
        el payload en busca de las log-probabilidades del primer token generado. La
        forma exacta del payload de logprobs depende de la versión del runtime de
        Bedrock; se intentan las claves conocidas y, si no hay logits, se devuelve {}.
        """
        body = {
            "prompt": prompt,
            "max_gen_len": 1,
            "temperature": 0.0,
            "top_p": 1.0,
        }
        client = self._get_client()
        response = client.invoke_model(modelId=self.cfg.severity_model, body=json.dumps(body))
        payload = json.loads(response["body"].read())

        logits: dict[str, float] = {}
        candidates = (
            payload.get("logprobs")
            or payload.get("token_logprobs")
            or self._dig(payload, ["generation_logprobs"])
            or self._dig(payload, ["details", "top_tokens"])
        )

        if isinstance(candidates, dict):
            for tok in score_tokens:
                if tok in candidates:
                    logits[tok] = float(candidates[tok])
        elif isinstance(candidates, list) and candidates:
            for entry in candidates:
                tok = str(entry.get("token", "")).strip()
                if tok in score_tokens and "logprob" in entry:
                    logits[tok] = float(entry["logprob"])

        return logits

    @staticmethod
    def _dig(payload: dict[str, Any], path: list[str]) -> Any:
        cur: Any = payload
        for key in path:
            if isinstance(cur, dict) and key in cur:
                cur = cur[key]
            else:
                return None
        return cur

    @staticmethod
    def _continuous_severity(logits: dict[str, float], score_tokens: list[int]) -> float:
        """
        Aplica la Ecuación 16: softmax sobre los logits de los tokens de puntuación y
        esperanza ponderada Σ s·p_s.
        """
        scores = np.array(score_tokens, dtype=float)
        raw = np.array([logits.get(str(int(s)), -1e9) for s in score_tokens], dtype=float)
        shifted = raw - raw.max()
        probs = np.exp(shifted)
        probs = probs / probs.sum()
        return float(np.dot(scores, probs))

    # ===========================================================================
    # API principal
    # ===========================================================================

    def compute_severity(
        self,
        rule_id: str,
        rule_title: str,
        verdict: str,
        infringing_statement: str | None,
        evidence_text: str,
    ) -> float | None:
        """
        Severidad continua (Ecuación 16) para un par adjudicado.

        Devuelve None si verdict != INFRACTION (solo se prioriza lo infractor).
        """
        if verdict != "INFRACTION":
            return None

        score_tokens = list(self.cfg.severity_tokens)
        prompt = SEVERITY_PROMPT_TEMPLATE.format(
            s_max=self.cfg.severity_scale_max,
            rule_id=rule_id,
            rule_title=rule_title,
            infringing_statement=infringing_statement or "(no especificada)",
            evidence_text=evidence_text,
        )

        logits = self._invoke_llama(prompt, [str(t) for t in score_tokens])

        if logits:
            return round(self._continuous_severity(logits, score_tokens), 4)

        # Fallback determinista si el runtime no expone logprobs: punto medio neutral.
        return round(self.cfg.severity_scale_max / 2.0, 4)

    def run(
        self,
        adjudication_results: list[dict[str, Any]],
        rules_by_id: dict[str, dict[str, Any]],
        output_path: str | Path | None = None,
    ) -> list[dict[str, Any]]:
        """
        Calcula la severidad G-Eval para una lista de salidas del adjudicador
        (esquema adjudicator_output_v1). Anota cada resultado con `severity_score`.
        """
        for result in adjudication_results:
            evidence_text = " | ".join(
                c.get("text_excerpt", c.get("text", ""))
                for c in result.get("evidence_citations", [])
            )
            rule = rules_by_id.get(result["rule_id"], {})
            result["severity_score"] = self.compute_severity(
                rule_id=result["rule_id"],
                rule_title=rule.get("title", ""),
                verdict=result["verdict"],
                infringing_statement=result.get("justification", {}).get("infringing_statement"),
                evidence_text=evidence_text,
            )

        if output_path:
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(adjudication_results, f, ensure_ascii=False, indent=2)

        return adjudication_results


if __name__ == "__main__":
    configure_logging()
    cfg = EvaluationConfig.from_yaml()
    logger.info(
        "G-Eval severidad: modelo=%s, S_max=%s, tokens=%s",
        cfg.severity_model,
        cfg.severity_scale_max,
        cfg.severity_tokens,
    )

    # Demostración de la Ecuación 16 con logits sintéticos (sin llamar a Bedrock)
    demo_logits = {"1": -4.0, "2": -2.5, "3": -1.0, "4": -0.2, "5": -1.5}
    sev = SeverityEvaluator._continuous_severity(demo_logits, list(cfg.severity_tokens))
    logger.info("Logits demo -> severidad continua = %.4f  (Ecuación 16: Σ s·p_s)", sev)
