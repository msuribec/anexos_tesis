"""
PREPROCESAMIENTO DE AUDIO.

Corresponde a §5.2 y al Anexo C de la tesis. Se ejecuta en una instancia de
CPU (no requiere GPU). Para cada grabación WAV:

  1. Remuestreo a 16 kHz mono mediante ffmpeg.
  2. Normalización de sonoridad bajo el estándar EBU R128 (ffmpeg-normalize).
  3. Pase preliminar de VAD para estimar la relación señal-ruido (SNR).
     Si SNR < 15 dB se aplica reducción de ruido.

Hiperparámetros (Anexo C — Tabla A2):
  - Frecuencia de muestreo objetivo : 16 kHz
  - Norma de volumen                : EBU R128
  - Resolución temporal del VAD      : 10 ms
  - Umbral SNR para reducir ruido    : 15 dB
  - Canales                          : 1 (mono)

Dependencias:
  - ffmpeg >= 6.0, ffmpeg-normalize >= 1.27  (binarios en PATH)
  - pyannote.audio >= 3.1.0  (VAD para estimar SNR)
  - numpy, soundfile

Salida: WAV preprocesado + un sidecar JSON con metadatos de preprocesamiento.

"""

from __future__ import annotations

import json
import subprocess
import warnings
import numpy as np
import soundfile as sf
from pathlib import Path
from src.logging_utils import get_logger
from dataclasses import asdict, dataclass
from src.config import PreprocessingConfig

logger = get_logger(__name__)


@dataclass
class PreprocessResult:
    call_id: str
    input_path: str
    output_path: str
    sample_rate_hz: int
    channels: int
    loudness_standard: str
    estimated_snr_db: float
    noise_reduction_applied: bool


class AudioPreprocessor:
    """
    Encapsula el preprocesamiento de audio del PASO 1 (§5.2, Anexo C).

    Orden de pasos: remuestreo 16 kHz mono -> normalización EBU R128 ->
    estimación SNR -> (reducción de ruido si SNR < umbral).
    """

    def __init__(
        self,
        cfg: PreprocessingConfig | None = None,
        hf_token: str | None = None,
    ) -> None:
        self.cfg = cfg or PreprocessingConfig.from_yaml()
        self.hf_token = hf_token

        Model, VoiceActivityDetection = self._import_pyannote_vad()
        self.vad_model = Model.from_pretrained(
            "pyannote/segmentation-3.0",
            token=self.hf_token,
        )

        self.vad = VoiceActivityDetection(segmentation=self.vad_model)
        
        self.vad.instantiate({
            "min_duration_on": 0.0,
            "min_duration_off": 0.0,
        })

    @staticmethod
    def _import_pyannote_vad():
        """
        Import Pyannote VAD classes without printing TorchCodec's decoder warning.

        This preprocessor passes audio to Pyannote as an in-memory waveform, so it
        does not rely on Pyannote/TorchCodec file decoding.
        """
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"\s*torchcodec is not installed correctly.*",
                category=UserWarning,
            )
            from pyannote.audio import Model
            from pyannote.audio.pipelines import VoiceActivityDetection

        return Model, VoiceActivityDetection

    @staticmethod
    def _load_audio_for_pyannote(audio_path: str | Path) -> tuple[np.ndarray, int, dict]:
        """Load audio once for SNR math and Pyannote's in-memory audio API."""
        import torch

        signal, sr = sf.read(str(audio_path), always_2d=True)
        mono_signal = signal.mean(axis=1)
        waveform = torch.from_numpy(signal.T.astype(np.float32))
        pyannote_audio = {"waveform": waveform, "sample_rate": sr}
        return mono_signal, sr, pyannote_audio
    # ===========================================================================
    # 1. Remuestreo a 16 kHz mono con ffmpeg
    # ===========================================================================

    def _resample_to_16k_mono(
        self,
        input_path: str | Path,
        output_path: str | Path,
    ) -> None:
        """Remuestrea a 16 kHz y mezcla a mono usando ffmpeg (sin pérdida, PCM)."""
        cmd = [
            "ffmpeg", "-y", "-i", str(input_path),
            "-ar", str(self.cfg.target_sample_rate_hz),
            "-ac", str(self.cfg.channels),
            "-c:a", "pcm_s16le",
            str(output_path),
        ]
        subprocess.run(cmd, check=True, capture_output=True)

    # ===========================================================================
    # 2. Normalización de sonoridad EBU R128
    # ===========================================================================

    def _normalize_ebu_r128(
        self,
        input_path: str | Path,
        output_path: str | Path,
    ) -> None:
        """
        Normaliza la sonoridad bajo el estándar EBU R128 mediante ffmpeg-normalize.

        EBU R128 corrige desequilibrios de volumen entre llamadas (loudness
        integrado objetivo estándar de -23 LUFS).
        """
        cmd = [
            "ffmpeg-normalize", str(input_path),
            "-o", str(output_path),
            "-nt", "ebu",
            "-ar", str(self.cfg.target_sample_rate_hz),
            "-f",
        ]
        subprocess.run(cmd, check=True, capture_output=True)

    # ===========================================================================
    # 3. Estimación de SNR mediante VAD y reducción de ruido
    # ===========================================================================

    def _estimate_snr_db(self, audio_path: str | Path) -> float:
        """
        Estima la SNR (dB) usando un pase preliminar de VAD para separar tramos de
        habla y de silencio:

            SNR_dB = 10 · log10( P_habla / P_ruido )

        El VAD opera a 10 ms de resolución (Anexo C).
        """

        signal, sr, pyannote_audio = self._load_audio_for_pyannote(audio_path)

        speech = self.vad(pyannote_audio)

        speech_mask = np.zeros(len(signal), dtype=bool)
        for segment in speech.get_timeline().support():
            s = int(segment.start * sr)
            e = min(int(segment.end * sr), len(signal))
            speech_mask[s:e] = True

        speech_power = float(np.mean(signal[speech_mask] ** 2)) if speech_mask.any() else 0.0
        noise_power = float(np.mean(signal[~speech_mask] ** 2)) if (~speech_mask).any() else 1e-12
        noise_power = max(noise_power, 1e-12)

        if speech_power <= 0:
            return 0.0
        return 10.0 * np.log10(speech_power / noise_power)

    def _reduce_noise(
        self,
        input_path: str | Path,
        output_path: str | Path,
    ) -> None:
        """
        Reducción de ruido con el filtro afftdn de ffmpeg (denoiser en el dominio
        de la frecuencia). Se aplica solo cuando SNR < 15 dB (Anexo C).
        """
        cmd = [
            "ffmpeg", "-y", "-i", str(input_path),
            "-af", "afftdn=nf=-25",
            "-ar", "16000", "-ac", "1",
            "-c:a", "pcm_s16le",
            str(output_path),
        ]
        subprocess.run(cmd, check=True, capture_output=True)

    # ===========================================================================
    # PIPELINE DE PREPROCESAMIENTO COMPLETO POR LLAMADA
    # ===========================================================================

    def run(
        self,
        call_id: str,
        input_path: str | Path,
        output_dir: str | Path,
    ) -> PreprocessResult:
        """
        Ejecuta el preprocesamiento completo de una llamada y devuelve metadatos.
        Escribe el WAV final y un sidecar JSON en output_dir.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        tmp_16k = output_dir / f"{call_id}.16k.wav"
        norm_path = output_dir / f"{call_id}.norm.wav"
        final_path = output_dir / f"{call_id}.wav"

        self._resample_to_16k_mono(input_path, tmp_16k)
        self._normalize_ebu_r128(tmp_16k, norm_path)

        snr_db = self._estimate_snr_db(norm_path)
        noise_reduced = False
        if snr_db < self.cfg.snr_threshold_db:
            self._reduce_noise(norm_path, final_path)
            noise_reduced = True
        else:
            norm_path.replace(final_path)

        tmp_16k.unlink(missing_ok=True)

        result = PreprocessResult(
            call_id=call_id,
            input_path=str(input_path),
            output_path=str(final_path),
            sample_rate_hz=self.cfg.target_sample_rate_hz,
            channels=self.cfg.channels,
            loudness_standard=self.cfg.loudness_standard,
            estimated_snr_db=round(snr_db, 2),
            noise_reduction_applied=noise_reduced,
        )

        with open(output_dir / f"{call_id}.preprocess.json", "w", encoding="utf-8") as f:
            json.dump(asdict(result), f, ensure_ascii=False, indent=2)

        return result
