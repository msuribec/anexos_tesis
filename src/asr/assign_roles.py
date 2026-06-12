"""
ASIGNACIÓN DE ROLES (Amazon Nova Pro) + TRANSCRIPCIÓN GOLD JSON.

Transforma los identificadores anónimos de la diarización
(SPEAKER_00, SPEAKER_01, ...) en roles funcionales (ASESOR / CLIENTE / OTRO)
mediante una llamada a Amazon Nova Pro vía Amazon Bedrock. El modelo recibe los
metadatos de la llamada (dirección, IDs de emisor/receptor) y la transcripción
completa, y produce un mapa de roles en formato JSON.

La llamada se configura con TEMPERATURA 0 y versión fijada explícitamente para
garantizar reproducibilidad determinista.

El artefacto de salida es la TRANSCRIPCIÓN GOLD JSON, que para cada segmento
contiene: id, t_start, t_end, role (asesor/cliente/otro), text y confianza
media. Este artefacto es la entrada del pipeline RAG.

Modelo (Anexo / library_versions.yaml):
  - amazon.nova-pro-v1:0  (Amazon Bedrock), temperatura 0

Dependencias:
  pip install boto3>=1.34.0

"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from logging_utils import configure_logging, get_logger

logger = get_logger(__name__)

NOVA_PRO_MODEL_ID = "amazon.nova-pro-v1:0"
ROLE_MAP = {"advisor": "ASESOR", "client": "CLIENTE", "other": "OTRO"}

ROLE_ASSIGNMENT_PROMPT = """\
Eres un clasificador de roles en llamadas de asesoría financiera de banca
privada colombiana. Recibes los metadatos de una llamada y su transcripción con
hablantes anónimos (SPEAKER_00, SPEAKER_01, ...). Debes asignar a cada hablante
uno de los roles: ASESOR, CLIENTE u OTRO.

Pistas:
- El ASESOR suele iniciar en llamadas salientes (Outbound), presenta productos,
  da recomendaciones y usa lenguaje técnico-financiero.
- El CLIENTE pregunta, decide y aporta su situación personal.
- OTRO: terceros, IVR, mensajes automáticos.

Metadatos de la llamada:
- call_id: {call_id}
- Dirección: {direction}
- ID emisor: {caller_id}
- ID receptor: {callee_id}

Transcripción (por turnos):
{transcript}

Responde EXCLUSIVAMENTE con un objeto JSON con la forma:
{{"SPEAKER_00": "ASESOR", "SPEAKER_01": "CLIENTE", ...}}
No incluyas texto adicional.
"""


class RoleAssigner:
    """
    Encapsula la asignación de roles y construcción del Gold JSON del PASO 5 (§5.2).

    Llama a Amazon Nova Pro (Bedrock, temperatura 0) para transformar los
    identificadores anónimos SPEAKER_xx en roles funcionales ASESOR/CLIENTE/OTRO,
    y construye la Transcripción Gold JSON que alimenta el pipeline RAG.
    """

    def __init__(
        self,
        region_name: str = "us-east-1",
        model_id: str = NOVA_PRO_MODEL_ID,
    ) -> None:
        self.region_name = region_name
        self.model_id = model_id

    @staticmethod
    def _build_transcript_text(segments: list[dict[str, Any]], max_chars: int = 12000) -> str:
        """Construye una transcripción por turnos para el prompt de Nova Pro."""
        lines = []
        for seg in segments:
            spk = seg.get("speaker", "SPEAKER_?")
            lines.append(f"[{spk}] {seg.get('text', '').strip()}")
        text = "\n".join(lines)
        return text[:max_chars]

    def _call_nova_pro(
        self,
        call_id: str,
        direction: str,
        caller_id: str,
        callee_id: str,
        segments: list[dict[str, Any]],
    ) -> dict[str, str]:
        """
        Llama a Amazon Nova Pro (Bedrock) con temperatura 0 y devuelve el mapa
        {SPEAKER_xx: ROL}.
        """
        import boto3

        client = boto3.client("bedrock-runtime", region_name=self.region_name)
        prompt = ROLE_ASSIGNMENT_PROMPT.format(
            call_id=call_id,
            direction=direction,
            caller_id=caller_id,
            callee_id=callee_id,
            transcript=self._build_transcript_text(segments),
        )

        response = client.converse(
            modelId=self.model_id,
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"temperature": 0.0, "maxTokens": 512},
        )
        text = response["output"]["message"]["content"][0]["text"]
        return self._parse_role_map(text)

    @staticmethod
    def _parse_role_map(text: str) -> dict[str, str]:
        """Extrae el primer objeto JSON válido del texto de respuesta."""
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1:
            raise ValueError(f"Nova Pro no devolvió JSON de roles: {text[:200]}")
        role_map = json.loads(text[start : end + 1])
        valid = set(ROLE_MAP.values())
        return {
            spk: (role.upper() if role.upper() in valid else "OTRO")
            for spk, role in role_map.items()
        }

    def _build_gold_json(
        self,
        call_id: str,
        aligned_segments: list[dict[str, Any]],
        role_map: dict[str, str],
        call_metadata: dict[str, Any],
        output_dir: Path,
    ) -> dict[str, Any]:
        """
        Construye la TRANSCRIPCIÓN GOLD JSON (artefacto de entrada del pipeline RAG).

        Cada segmento contiene: segment_id, t_start, t_end, role, text,
        confidence_mean, low_confidence.
        """
        gold_segments = []
        for seg in aligned_segments:
            spk = seg.get("speaker")
            role = role_map.get(spk, "OTRO") if spk else "OTRO"
            gold_segments.append({
                "segment_id": f"{call_id}-seg-{seg['id']:04d}",
                "t_start_s": seg["t_start"],
                "t_end_s": seg["t_end"],
                "speaker_raw": spk,
                "role": role,
                "text": seg["text"],
                "confidence_mean": seg.get("confidence_mean"),
                "confidence_min": seg.get("confidence_min"),
                "low_confidence": seg.get("low_confidence", False),
            })

        gold = {
            "call_id": call_id,
            "schema_layer": "gold",
            "call_metadata": call_metadata,
            "role_assignment_model": self.model_id,
            "role_map": role_map,
            "segments": gold_segments,
        }

        with open(output_dir / f"{call_id}.gold.json", "w", encoding="utf-8") as f:
            json.dump(gold, f, ensure_ascii=False, indent=2)

        return gold

    def run(
        self,
        call_id: str,
        aligned_segments: list[dict[str, Any]],
        call_metadata: dict[str, Any],
        output_dir: str | Path,
    ) -> dict[str, Any]:
        """Orquesta el PASO 5: llama a Nova Pro y construye la Gold JSON."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        role_map = self._call_nova_pro(
            call_id=call_id,
            direction=call_metadata.get("direction", "Unknown"),
            caller_id=str(call_metadata.get("caller_id", "")),
            callee_id=str(call_metadata.get("callee_id", "")),
            segments=aligned_segments,
        )
        return self._build_gold_json(call_id, aligned_segments, role_map, call_metadata, output_dir)


if __name__ == "__main__":
    import argparse

    configure_logging()
    parser = argparse.ArgumentParser(
        description="Asignación de roles Nova Pro + Gold JSON (§5.2)."
    )
    parser.add_argument("--call-id", required=True)
    parser.add_argument("--aligned-json", required=True,
                        help="Salida de asr_p4_align.py (.aligned.json).")
    parser.add_argument("--metadata-json", required=True,
                        help="JSON con metadatos: direction, caller_id, callee_id.")
    parser.add_argument("--output-dir", default="data/gold")
    parser.add_argument("--region", default="us-east-1")
    args = parser.parse_args()

    with open(args.aligned_json, encoding="utf-8") as f:
        aligned = json.load(f)
    with open(args.metadata_json, encoding="utf-8") as f:
        metadata = json.load(f)

    assigner = RoleAssigner(region_name=args.region)
    gold = assigner.run(args.call_id, aligned["segments"], metadata, args.output_dir)
    logger.info("Gold JSON construido: %s segmentos", len(gold["segments"]))
    logger.info("Mapa de roles: %s", gold["role_map"])
