"""
TRANSCRIPCIÓN (ASR) con Whisper large-v3 + LoRA vía WhisperX.

Corresponde a §5.2. Transcribe cada segmento de audio incorporando como
contexto una lista de palabras clave con términos financieros frecuentes en la
banca privada colombiana (mejora el reconocimiento del vocabulario del dominio).
El adaptador LoRA producido por finetune_whisper_lora.py se carga sobre el
modelo base Whisper large-v3.

Modelo (Anexo B / library_versions.yaml):
  - Base       : openai/whisper-large-v3
  - Adaptador  : LoRA r=16 (best_lora_adapter de finetune_whisper_lora.py)
  - Framework  : WhisperX (ejecución GPU)
  - Idioma     : español

Salida: transcripción por segmentos con texto y confianza media. Las marcas
temporales a nivel de palabra se refinan en el PASO 4 (alineación forzada).

Dependencias:
  pip install whisperx>=3.1.1 transformers>=4.40.0 peft>=0.11.0 torch>=2.2.0

Fuente: Uribe Cano, M.S. (2026). Universidad EAFIT.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.config import ASRTrainingConfig, lexicon_financiero
from src.logging_utils import configure_logging, get_logger

from .device import (
    DEFAULT_COMPUTE_TYPE,
    DEFAULT_DEVICE,
    resolve_asr_runtime,
)

logger = get_logger(__name__)

DEFAULT_BATCH_SIZE = 16
HF_TO_FASTER_WHISPER_MODEL = {
    "openai/whisper-large-v3": "large-v3",
}


class WhisperTranscriber:
    """
    Encapsula la transcripción ASR del PASO 3 (§5.2).

    Carga Whisper large-v3 vía WhisperX, fusiona el adaptador LoRA entrenado
    (si se proporciona) e incorpora un prompt de vocabulario financiero.
    """

    def __init__(
        self,
        device: str = DEFAULT_DEVICE,
        batch_size: int = DEFAULT_BATCH_SIZE,
        compute_type: str = DEFAULT_COMPUTE_TYPE,
    ) -> None:
        self.requested_device = device
        self.requested_compute_type = compute_type
        self.device, self.compute_type = resolve_asr_runtime(device, compute_type, logger)
        self.batch_size = batch_size
        logger.info(
            "WhisperX ASR runtime: device=%s, compute_type=%s",
            self.device,
            self.compute_type,
        )

    def _build_initial_prompt(self, max_terms: int = 60) -> str:
        """
        Construye el prompt de contexto (keywords) con términos financieros del
        dominio. Whisper usa este texto como `initial_prompt` para sesgar la
        decodificación hacia el vocabulario especializado (§5.2).
        """
        terms = sorted(lexicon_financiero())[:max_terms]
        return (
            "Glosario de banca privada y cumplimiento normativo en Colombia: "
            + ", ".join(terms) + "."
        )

    def _merge_lora(self, base_model: str, lora_adapter_dir: str | Path) -> Path:
        """
        Fusiona los pesos LoRA en el modelo base de Hugging Face y exporta un
        modelo combinado. WhisperX/faster-whisper requiere un modelo CTranslate2;
        se realiza la conversión con `ct2-transformers-converter` si está disponible.

        Devuelve el directorio del modelo listo para WhisperX.
        """
        import subprocess

        from peft import PeftModel
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        lora_adapter_dir = Path(lora_adapter_dir)
        hf_merged_dir = lora_adapter_dir.parent / "whisper_largev3_merged_hf"
        ct2_dir = lora_adapter_dir.parent / "whisper_largev3_merged_ct2"

        if not ct2_dir.exists():
            base = WhisperForConditionalGeneration.from_pretrained(base_model)
            merged = PeftModel.from_pretrained(base, str(lora_adapter_dir)).merge_and_unload()
            merged.save_pretrained(hf_merged_dir)
            WhisperProcessor.from_pretrained(base_model).save_pretrained(hf_merged_dir)

            subprocess.run(
                [
                    "ct2-transformers-converter",
                    "--model", str(hf_merged_dir),
                    "--output_dir", str(ct2_dir),
                    "--copy_files", "tokenizer.json", "preprocessor_config.json",
                    "--quantization", "float16" if self.device == "cuda" else "int8",
                ],
                check=True,
            )
        return ct2_dir

    @staticmethod
    def _resolve_whisperx_model(base_model: str) -> str:
        """
        Resolve the ASR training model id to a WhisperX/faster-whisper model id.

        `openai/whisper-large-v3` is a Transformers checkpoint used for
        fine-tuning and LoRA merge. WhisperX transcription is backed by
        faster-whisper/CTranslate2, whose downloadable model is `large-v3`
        and contains the required `model.bin`.
        """
        return HF_TO_FASTER_WHISPER_MODEL.get(base_model, base_model)

    def _load_model(self, base_model: str, lora_adapter_dir: str | Path | None):
        """
        Carga Whisper large-v3 vía WhisperX y, si se proporciona, fusiona el
        adaptador LoRA entrenado.
        """
        import whisperx

        if lora_adapter_dir is not None:
            merged_dir = self._merge_lora(base_model, lora_adapter_dir)
            model_name_or_path = str(merged_dir)
        else:
            model_name_or_path = self._resolve_whisperx_model(base_model)

        return whisperx.load_model(
            model_name_or_path,
            device=self.device,
            compute_type=self.compute_type,
            language="es",
            asr_options={
                "initial_prompt": self._build_initial_prompt(),
                "word_timestamps": True,
            },
        )

    def run(
        self,
        call_id: str,
        audio_path: str | Path,
        output_dir: str | Path,
        lora_adapter_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """
        Transcribe una llamada preprocesada con Whisper large-v3 + LoRA.

        Devuelve un dict con los segmentos transcritos (texto + confianza) y la
        ruta del JSON resultante. Este artefacto alimenta el PASO 4 (alineación).
        """
        import whisperx

        cfg = ASRTrainingConfig.from_yaml()
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        model = self._load_model(cfg.base_model, lora_adapter_dir)

        audio = whisperx.load_audio(str(audio_path))
        result = model.transcribe(audio, batch_size=self.batch_size, language="es")

        segments = [
            {
                "id": i,
                "t_start": round(seg.get("start", 0.0), 3),
                "t_end": round(seg.get("end", 0.0), 3),
                "text": seg.get("text", "").strip(),
            }
            for i, seg in enumerate(result.get("segments", []))
        ]

        out = {
            "call_id": call_id,
            "audio_path": str(audio_path),
            "base_model": cfg.base_model,
            "lora_adapter_dir": str(lora_adapter_dir) if lora_adapter_dir else None,
            "language": result.get("language", "es"),
            "initial_prompt_terms": len(lexicon_financiero()),
            "segments": segments,
            # El resultado crudo de WhisperX se conserva para la alineación (PASO 4)
            "_whisperx_raw": result,
        }

        with open(output_dir / f"{call_id}.transcript.json", "w", encoding="utf-8") as f:
            serializable = {k: v for k, v in out.items() if k != "_whisperx_raw"}
            serializable["whisperx_segments"] = result.get("segments", [])
            json.dump(serializable, f, ensure_ascii=False, indent=2)

        return out
