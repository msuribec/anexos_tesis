"""
ADJUDICACIÓN DE CUMPLIMIENTO con Claude Sonnet 4.6.

Corresponde a §5.4.3 y al Anexo E. Para cada par (llamada c, regla r) se realiza
una llamada independiente a Claude Sonnet 4.6, agregando como contexto la
plantilla de evaluación (evaluation_template.txt) y los k=5 fragmentos de
evidencia recuperados y reordenados. El modelo devuelve un objeto JSON con el
veredicto, citas de evidencia y justificación estructurada.

Hiperparámetros (Anexo E, Tabla A4):
  - Modelo                : claude-sonnet-4-6
  - Temperatura           : 0  (determinismo total)
  - Reintentos por esquema: 2  (luego -> revisión humana)
  - Reglas en paralelo    : sí (las 10 reglas por llamada se evalúan en paralelo)

Controles de alucinación (§5.4.3):
  - Prohibido usar información externa al contexto recuperado.
  - Prohibido inferir hechos no presentes en la evidencia.
  - El resumen global NO puede citarse como soporte de infracción.
  - Fragmentos low_confidence no constituyen evidencia primaria.

La salida se valida contra adjudicator_output_schema.json. Si tras 2 reintentos
el JSON no cumple el esquema, el par se remite a revisión humana
(escalated_to_human = true).

Dependencias:
  pip install anthropic>=0.25.0 jsonschema>=4.21.0
  # (o boto3>=1.34.0 si se accede a Claude vía Amazon Bedrock)

"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import AdjudicationConfig, ARTIFACTS_DIR
from src.logging_utils import configure_logging, get_logger

logger = get_logger(__name__)

EVALUATION_TEMPLATE_PATH = ARTIFACTS_DIR / "evaluation_template.txt"
ADJUDICATOR_SCHEMA_PATH = ARTIFACTS_DIR / "adjudicator_output_schema.json"


class CallAdjudicator:
    """
    Encapsula la adjudicación de cumplimiento del PASO 10 (§5.4.3, Anexo E).

    Llama a Claude Sonnet 4.6 (temperatura 0) para adjudicar cada par
    (llamada, regla), valida la salida contra el esquema JSON y evalúa las
    10 reglas en paralelo. Si tras 2 reintentos el JSON no cumple el esquema,
    el par se escala a revisión humana.
    """

    def __init__(self, cfg: AdjudicationConfig | None = None) -> None:
        self.cfg = cfg or AdjudicationConfig.from_yaml()
        self._schema: dict[str, Any] | None = None

    def _load_schema(self) -> dict[str, Any]:
        if self._schema is None:
            with open(ADJUDICATOR_SCHEMA_PATH, encoding="utf-8") as f:
                self._schema = json.load(f)
        return self._schema

    # ===========================================================================
    # Construcción del prompt
    # ===========================================================================

    @staticmethod
    def _format_evidence_block(evidence_chunks: list[dict[str, Any]]) -> str:
        """Renderiza los fragmentos de evidencia (Bloque 4 de la plantilla)."""
        lines = []
        n = len(evidence_chunks)
        for i, chunk in enumerate(evidence_chunks, start=1):
            lines.append(f"---\n[FRAGMENTO {i} de {n}]")
            lines.append(f"chunk_id      : {chunk.get('chunk_id')}")
            lines.append(f"speaker_role  : {chunk.get('speaker_role', 'ADVISOR')}")
            lines.append(f"t_inicio (s)  : {chunk.get('t_start_s')}")
            lines.append(f"t_fin (s)     : {chunk.get('t_end_s')}")
            conf = chunk.get("confidence_min")
            lines.append(f"confianza_min : {conf:.2f}" if isinstance(conf, (int, float)) else "confianza_min : N/A")
            if chunk.get("low_confidence"):
                lines.append("⚠️  [BAJA CONFIANZA ASR, no usar como evidencia primaria]")
            lines.append(f"Texto:\n{chunk.get('text', '')}")
        return "\n".join(lines)

    def _build_prompt(
        self,
        call_id: str,
        rule: dict[str, Any],
        call_direction: str,
        call_summary_global: str,
        evidence_chunks: list[dict[str, Any]],
        template_path: str | Path = EVALUATION_TEMPLATE_PATH,
    ) -> str:
        """
        Sustituye los marcadores de evaluation_template.txt con los valores del par
        (llamada, regla). El texto literal de la regla se inyecta en tiempo de
        ejecución (no se publica por confidencialidad).
        """
        with open(template_path, encoding="utf-8") as f:
            template = f.read()

        replacements = {
            "{{RULE_ID}}": rule["rule_id"],
            "{{RULE_TITLE}}": rule.get("title", ""),
            "{{RULE_INTERNAL_DESCRIPTION}}": rule.get("internal_description", ""),
            "{{RULE_FULL_TEXT}}": rule.get("full_text", rule.get("internal_description", "")),
            "{{CALL_ID}}": call_id,
            "{{CALL_DIRECTION}}": call_direction,
            "{{CALL_SUMMARY_GLOBAL}}": call_summary_global,
            "{{EVIDENCE_BLOCK}}": self._format_evidence_block(evidence_chunks),
        }
        for marker, value in replacements.items():
            template = template.replace(marker, str(value))

        return template

    # ===========================================================================
    # Llamada al modelo + validación de esquema
    # ===========================================================================

    def _call_claude(self, prompt: str) -> str:
        """Invoca Claude vía el SDK de Anthropic. Devuelve el texto de la respuesta."""
        import anthropic

        client = anthropic.Anthropic()
        message = client.messages.create(
            model=self.cfg.model,
            max_tokens=1024,
            temperature=self.cfg.temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in message.content if block.type == "text")

    @staticmethod
    def _extract_json(text: str) -> dict[str, Any]:
        """Extrae el primer objeto JSON del texto de respuesta."""
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1:
            raise ValueError("La respuesta no contiene un objeto JSON.")
        return json.loads(text[start : end + 1])

    def _validate(self, obj: dict[str, Any]) -> None:
        """Valida el objeto contra el esquema JSON del adjudicador."""
        from jsonschema import validate
        validate(instance=obj, schema=self._load_schema())

    # ===========================================================================
    # Adjudicación de un par (llamada, regla)
    # ===========================================================================

    def _adjudicate_pair(
        self,
        call_id: str,
        rule: dict[str, Any],
        call_direction: str,
        call_summary_global: str,
        evidence_chunks: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """
        Adjudica un par (llamada, regla). Reintenta hasta `max_schema_retries` veces
        si la salida no cumple el esquema; si persiste -> escalated_to_human=True.
        """
        schema = self._load_schema()
        prompt = self._build_prompt(call_id, rule, call_direction, call_summary_global, evidence_chunks)

        last_error: str | None = None
        for attempt in range(self.cfg.max_schema_retries + 1):
            try:
                raw = self._call_claude(prompt)
                obj = self._extract_json(raw)
                obj.setdefault("call_id", call_id)
                obj.setdefault("rule_id", rule["rule_id"])
                obj.setdefault("schema_version", "1.0")
                self._validate(obj)
                obj["processing_metadata"] = {
                    "adjudication_model": self.cfg.model,
                    "adjudication_timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "retry_count": attempt,
                    "escalated_to_human": False,
                }
                return obj
            except Exception as e:   # noqa: BLE001
                last_error = str(e)
                continue

        return {
            "call_id": call_id,
            "rule_id": rule["rule_id"],
            "verdict": "INCONCLUSIVE",
            "evidence_citations": [],
            "justification": {
                "reasoning": f"Salida no conforme al esquema tras {self.cfg.max_schema_retries} reintentos.",
                "rule_element_addressed": rule.get("title", ""),
                "infringing_statement": None,
                "inconclusive_reason": "AMBIGUOUS_EVIDENCE",
            },
            "low_confidence_flag": True,
            "schema_version": "1.0",
            "processing_metadata": {
                "adjudication_model": self.cfg.model,
                "adjudication_timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "retry_count": self.cfg.max_schema_retries,
                "escalated_to_human": True,
            },
            "_error": last_error,
        }

    # ===========================================================================
    # Adjudicación de las 10 reglas en paralelo por llamada
    # ===========================================================================

    def run(
        self,
        call_id: str,
        call_direction: str,
        call_summary_global: str,
        evidence_by_rule: dict[str, list[dict[str, Any]]],
        rules: list[dict[str, Any]],
        output_dir: str | Path | None = None,
    ) -> list[dict[str, Any]]:
        """
        Adjudica las 10 reglas de una llamada en paralelo (la latencia no es aditiva).

        `evidence_by_rule` mapea rule_id -> lista de k fragmentos reordenados
        (salida de rag_p4_rerank.py).
        """
        results: list[dict[str, Any]] = []
        max_workers = len(rules) if self.cfg.parallel_rules else 1

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    self._adjudicate_pair, call_id, rule, call_direction,
                    call_summary_global, evidence_by_rule.get(rule["rule_id"], []),
                ): rule["rule_id"]
                for rule in rules
            }
            for future in as_completed(futures):
                results.append(future.result())

        results.sort(key=lambda r: r["rule_id"])

        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            with open(output_dir / f"{call_id}.adjudication.json", "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)

        return results


if __name__ == "__main__":
    configure_logging()
    cfg = AdjudicationConfig.from_yaml()
    logger.info(
        "Adjudicación: modelo=%s, T=%s, reintentos=%s, paralelo=%s",
        cfg.model,
        cfg.temperature,
        cfg.max_schema_retries,
        cfg.parallel_rules,
    )
 
    adjudicator = CallAdjudicator(cfg)
    schema = adjudicator._load_schema()
    logger.info("Esquema cargado: %s v%s", schema["title"], schema.get("$id"))

    demo_rule = {"rule_id": "R7", "title": "Prohibición de garantizar rentabilidades",
                 "internal_description": "(texto confidencial)"}
    demo_chunks = [{
        "chunk_id": "SYN-001-chunk-004", "speaker_role": "ADVISOR",
        "t_start_s": 142.3, "t_end_s": 168.7, "confidence_min": 0.93,
        "low_confidence": False,
        "text": "Este producto le va a rentar mínimo un doce por ciento garantizado.",
    }]
    prompt = adjudicator._build_prompt("SYN-001", demo_rule, "Outbound",
                                       "Llamada sobre un fondo de inversión.", demo_chunks)
    logger.info("Prompt construido: %s caracteres", len(prompt))
