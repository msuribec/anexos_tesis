"""
DIARIZACIÓN DE HABLANTES con Pyannote 3.1.

Agrupa los segmentos de habla activa en distintos hablantes mediante clustering aglomerativo sobre x-vectores
(ECAPA-TDNN). El número de hablantes se restringe al intervalo [2, 4] para
evitar fragmentaciones espurias.

Hiperparámetros (Anexo C, Tabla A2):
  - Modelo diarización  : pyannote/speaker-diarization-3.1
  - Modelo VAD          : pyannote/segmentation-3.0
  - Rango de hablantes  : [2, 4]
  - Clustering          : aglomerativo sobre x-vectores

Salida:
  - RTTM (Rich Transcription Time Marked) con marcas temporales por hablante.
  - Lista de segmentos en JSON: [{t_start, t_end, speaker}], con etiquetas
    SPEAKER_00, SPEAKER_01, ... (anonimizadas, §5.1.1).

El RTTM de hipótesis es la entrada para el cálculo de DER en metrics_asr.py.

Dependencias:
  pip install pyannote.audio>=3.1.0 torch>=2.2.0 soundfile>=0.12.1

"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.config import DiarizationConfig
from src.logging_utils import configure_logging, get_logger

logger = get_logger(__name__)


def _load_audio_for_pyannote(audio_path: str | Path, uri: str) -> dict[str, Any]:
    """
    Carga audio en memoria para evitar depender del decodificador TorchCodec.

    Pyannote acepta entradas {"waveform": tensor, "sample_rate": int}. En esta
    forma no llama AudioDecoder/torchcodec, que puede fallar si FFmpeg no esta
    disponible en el entorno local.
    """
    import soundfile as sf
    import torch

    audio_path = Path(audio_path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"No se encontro el audio para diarizacion: {audio_path}")

    samples, sample_rate = sf.read(str(audio_path), dtype="float32", always_2d=True)
    waveform = torch.from_numpy(samples.T.copy())

    return {
        "waveform": waveform,
        "sample_rate": int(sample_rate),
        "uri": uri,
    }


def _speaker_diarization_annotation(diarization_output: Any) -> Any:
    """
    Devuelve la Annotation de hablantes tanto en pyannote 3.x como en 4.x.

    Pyannote 3.x devolvia directamente una pyannote.core.Annotation. Pyannote
    4.x devuelve DiarizeOutput, que envuelve esa Annotation en
    speaker_diarization.
    """
    return getattr(diarization_output, "speaker_diarization", diarization_output)


class SpeakerDiarizer:
    """
    Encapsula la diarización de hablantes del PASO 2 (§5.2, Anexo C).

    Usa Pyannote 3.1 con clustering aglomerativo sobre x-vectores (ECAPA-TDNN).
    El rango de hablantes se restringe a [2, 4] para evitar fragmentaciones
    espurias en llamadas de banca privada.
    """

    def __init__(
        self,
        cfg: DiarizationConfig | None = None,
        hf_token: str | None = None,
    ) -> None:
        self.cfg = cfg or DiarizationConfig.from_yaml()
        self.hf_token = hf_token

    def run(
        self,
        call_id: str,
        audio_path: str | Path,
        output_dir: str | Path,
    ) -> dict[str, Any]:
        """
        Ejecuta la diarización de una llamada ya preprocesada (16 kHz mono).

        Devuelve un dict con la ruta del RTTM y la lista de segmentos por hablante.
        Escribe el RTTM y un sidecar JSON en output_dir.
        """
        import torch
        from pyannote.audio import Pipeline

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        pipeline = Pipeline.from_pretrained(self.cfg.model, token=self.hf_token)
        if torch.cuda.is_available():
            pipeline.to(torch.device("cuda"))

        audio_file = _load_audio_for_pyannote(audio_path, call_id)

        # Restricción del número de hablantes al intervalo [2, 4] (Anexo C)
        diarization_output = pipeline(
            audio_file,
            min_speakers=self.cfg.min_speakers,
            max_speakers=self.cfg.max_speakers,
        )
        diarization = _speaker_diarization_annotation(diarization_output)

        rttm_path = output_dir / f"{call_id}.hyp.rttm"
        with open(rttm_path, "w", encoding="utf-8") as f:
            diarization.write_rttm(f)

        segments: list[dict[str, Any]] = []
        for turn, _track, speaker in diarization.itertracks(yield_label=True):
            segments.append({
                "t_start": round(turn.start, 3),
                "t_end": round(turn.end, 3),
                "speaker": speaker,
            })
        segments.sort(key=lambda s: s["t_start"])

        result = {
            "call_id": call_id,
            "audio_path": str(audio_path),
            "diarization_model": self.cfg.model,
            "vad_model": self.cfg.vad_model,
            "min_speakers": self.cfg.min_speakers,
            "max_speakers": self.cfg.max_speakers,
            "n_speakers_detected": len({s["speaker"] for s in segments}),
            "rttm_path": str(rttm_path),
            "segments": segments,
        }

        with open(output_dir / f"{call_id}.diarization.json", "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        return result

