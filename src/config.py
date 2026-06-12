
"""
Carga centralizada de hiperparámetros, versiones de librerías y semillas
aleatorias del pipeline ASR + Diarización + RAG para monitoreo de
cumplimiento normativo en banca privada colombiana.

Este módulo lee los artefactos de reproducibilidad publicados:

  - pipeline_hyperparameters.yaml   (Anexos B, C, D, E)
  - library_versions.yaml           (versiones de modelos y librerías)
  - random_seeds.yaml               (semillas aleatorias)

"""
from __future__ import annotations

import os
import yaml
import torch
import random
import numpy as np
from typing import Any
from pathlib import Path
from functools import lru_cache

from dataclasses import dataclass, field
from src.logging_utils import configure_logging, get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Rutas a los artefactos de reproducibilidad
# ---------------------------------------------------------------------------
# Por defecto se asume que los YAML viven en configs/ en el directorio raíz del
# repositorio. Puede sobre-escribirse con la variable de entorno
# CODETHESIS_ARTIFACTS_DIR.
ARTIFACTS_DIR = Path(
    os.environ.get(
        "CODETHESIS_ARTIFACTS_DIR",
        Path(__file__).resolve().parents[1] / "configs",
    )
)

PIPELINE_HP_PATH = ARTIFACTS_DIR / "pipeline_hyperparameters.yaml"
LIBRARY_VERSIONS_PATH = ARTIFACTS_DIR / "library_versions.yaml"
RANDOM_SEEDS_PATH = ARTIFACTS_DIR / "random_seeds.yaml"

# Semilla global por defecto. La tesis no reporta explícitamente las semillas
# (ver random_seeds.yaml); 42 es el valor convencional de la plantilla de
# fijación de semillas. Sustituir por la semilla real de la autora si se
# dispone del código fuente original.
GLOBAL_SEED = int(os.environ.get("CODETHESIS_SEED", 42))


# ===========================================================================
# Carga de YAML
# ===========================================================================

def _load_yaml(path: Path) -> dict[str, Any]:
    """Carga un archivo YAML y devuelve un diccionario. Falla con mensaje claro."""
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró el artefacto de reproducibilidad: {path}\n"
            f"Define CODETHESIS_ARTIFACTS_DIR apuntando a la carpeta que contiene "
            f"pipeline_hyperparameters.yaml, library_versions.yaml y random_seeds.yaml."
        )
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=1)
def load_hyperparameters() -> dict[str, Any]:
    """Hiperparámetros del pipeline (Anexos B, C, D, E)."""
    return _load_yaml(PIPELINE_HP_PATH)


@lru_cache(maxsize=1)
def load_library_versions() -> dict[str, Any]:
    """Versiones de modelos, infraestructura y librerías Python."""
    return _load_yaml(LIBRARY_VERSIONS_PATH)


@lru_cache(maxsize=1)
def load_random_seeds() -> dict[str, Any]:
    """Semillas aleatorias documentadas (o convencionales)."""
    return _load_yaml(RANDOM_SEEDS_PATH)


# ===========================================================================
# Vistas tipadas de los hiperparámetros más usados
# ===========================================================================
# Estas dataclasses NO redefinen valores: leen el YAML para que la fuente de
# verdad permanezca en pipeline_hyperparameters.yaml. Los valores por defecto
# que aparecen aquí coinciden exactamente con los Anexos de la tesis y sirven
# como respaldo si una clave estuviera ausente.


@dataclass(frozen=True)
class PreprocessingConfig:
    target_sample_rate_hz: int = 16000      # Anexo C
    loudness_standard: str = "EBU R128"     # Anexo C
    vad_temporal_resolution_ms: int = 10    # Anexo C
    snr_threshold_db: float = 15.0          # Anexo C
    channels: int = 1                       # Mono

    @staticmethod
    def from_yaml() -> "PreprocessingConfig":
        p = load_hyperparameters().get("preprocessing", {})
        return PreprocessingConfig(
            target_sample_rate_hz=p.get("target_sample_rate_hz", 16000),
            loudness_standard=p.get("loudness_standard", "EBU R128"),
            vad_temporal_resolution_ms=p.get("vad_temporal_resolution_ms", 10),
            snr_threshold_db=float(p.get("snr_threshold_db", 15)),
            channels=p.get("channels", 1),
        )


@dataclass(frozen=True)
class DiarizationConfig:
    model: str = "pyannote/speaker-diarization-3.1"   # Anexo C
    vad_model: str = "pyannote/segmentation-3.0"
    min_speakers: int = 2                              # [2, 4]
    max_speakers: int = 4

    @staticmethod
    def from_yaml() -> "DiarizationConfig":
        d = load_hyperparameters().get("diarization", {})
        return DiarizationConfig(
            model=d.get("model", "pyannote/speaker-diarization-3.1"),
            vad_model=d.get("vad_model", "pyannote/segmentation-3.0"),
            min_speakers=d.get("min_speakers", 2),
            max_speakers=d.get("max_speakers", 4),
        )


@dataclass(frozen=True)
class LoRAConfig:
    rank: int = 16                                     # Anexo B (r)
    # Capas objetivo: Q y V de autoatención y atención cruzada del decodificador
    target_modules: tuple[str, ...] = (
        "decoder_self_attention_q",
        "decoder_self_attention_v",
        "decoder_cross_attention_q",
        "decoder_cross_attention_v",
    )
    trainable_parameters_approx: int = 5_240_000       # ≈ 5,24 M

    @staticmethod
    def from_yaml() -> "LoRAConfig":
        lora = load_hyperparameters().get("asr", {}).get("lora", {})
        return LoRAConfig(
            rank=lora.get("rank", 16),
            target_modules=tuple(lora.get("target_modules", LoRAConfig.target_modules)),
            trainable_parameters_approx=lora.get("trainable_parameters_approx", 5_240_000),
        )


@dataclass(frozen=True)
class ASRTrainingConfig:
    base_model: str = "openai/whisper-large-v3"        # Anexo B
    optimizer: str = "AdamW"
    learning_rate_initial: float = 5.0e-5              # η₀
    warmup_strategy: str = "linear"
    warmup_steps: int = 250
    lr_decay_strategy: str = "cosine"
    batch_size: int = 8
    evaluation_frequency_steps: int = 50
    early_stopping_patience: int = 5                   # 5 eval. sin mejora en WER
    loss_function: str = "cross_entropy_per_token"
    checkpoint_criterion: str = "min_WER_validation"

    @staticmethod
    def from_yaml() -> "ASRTrainingConfig":
        asr = load_hyperparameters().get("asr", {})
        t = asr.get("training", {})
        return ASRTrainingConfig(
            base_model=asr.get("base_model", "openai/whisper-large-v3"),
            optimizer=t.get("optimizer", "AdamW"),
            learning_rate_initial=float(t.get("learning_rate_initial", 5.0e-5)),
            warmup_strategy=t.get("warmup_strategy", "linear"),
            warmup_steps=t.get("warmup_steps", 250),
            lr_decay_strategy=t.get("lr_decay_strategy", "cosine"),
            batch_size=t.get("batch_size", 8),
            evaluation_frequency_steps=t.get("evaluation_frequency_steps", 50),
            early_stopping_patience=t.get("early_stopping_patience", 5),
            loss_function=t.get("loss_function", "cross_entropy_per_token"),
            checkpoint_criterion=t.get("checkpoint_criterion", "min_WER_validation"),
        )


@dataclass(frozen=True)
class ChunkingConfig:
    max_chunk_words: int = 220                         # Anexo D
    min_chunk_words_for_fusion: int = 15
    silence_threshold_for_new_chunk_s: float = 30.0
    respect_speaker_boundaries: bool = True
    summary_max_sentences: int = 3
    summary_model: str = "amazon.nova-pro-v1:0"

    @staticmethod
    def from_yaml() -> "ChunkingConfig":
        c = load_hyperparameters().get("chunking", {})
        return ChunkingConfig(
            max_chunk_words=c.get("max_chunk_words", 220),
            min_chunk_words_for_fusion=c.get("min_chunk_words_for_fusion", 15),
            silence_threshold_for_new_chunk_s=float(
                c.get("silence_threshold_for_new_chunk_s", 30)
            ),
            respect_speaker_boundaries=c.get("respect_speaker_boundaries", True),
            summary_max_sentences=c.get("summary_max_sentences", 3),
            summary_model=c.get("summary_model", "amazon.nova-pro-v1:0"),
        )


@dataclass(frozen=True)
class IndexingConfig:
    embedding_model: str = "cohere.embed-multilingual-v3"   # Anexo D
    embedding_dimension: int = 1024
    vector_engine: str = "Lucene HNSW"
    hnsw_m: int = 16
    hnsw_ef_construction: int = 128
    text_analyzer: str = "spanish"

    @staticmethod
    def from_yaml() -> "IndexingConfig":
        i = load_hyperparameters().get("indexing", {})
        return IndexingConfig(
            embedding_model=i.get("embedding_model", "cohere.embed-multilingual-v3"),
            embedding_dimension=i.get("embedding_dimension", 1024),
            vector_engine=i.get("vector_engine", "Lucene HNSW"),
            hnsw_m=i.get("hnsw_m", 16),
            hnsw_ef_construction=i.get("hnsw_ef_construction", 128),
            text_analyzer=i.get("text_analyzer", "spanish"),
        )


@dataclass(frozen=True)
class RetrievalConfig:
    hybrid_alpha: float = 0.54                         # Anexo E (α)
    candidates_per_method: int = 20                    # k'
    normalization: str = "min-max"
    final_candidates_k: int = 5                        # k (tras reranking)

    @staticmethod
    def from_yaml() -> "RetrievalConfig":
        r = load_hyperparameters().get("retrieval", {})
        rr = load_hyperparameters().get("reranking", {})
        return RetrievalConfig(
            hybrid_alpha=float(r.get("hybrid_alpha", 0.54)),
            candidates_per_method=r.get("candidates_per_method", 20),
            normalization=r.get("normalization", "min-max"),
            final_candidates_k=rr.get("final_candidates_k", 5),
        )


@dataclass(frozen=True)
class AdjudicationConfig:
    model: str = "claude-sonnet-4-6"   # Anexo E
    temperature: float = 0.0
    max_schema_retries: int = 2
    parallel_rules: bool = True

    @staticmethod
    def from_yaml() -> "AdjudicationConfig":
        a = load_hyperparameters().get("adjudication", {})
        return AdjudicationConfig(
            model=a.get("model", "claude-sonnet-4-6"),
            temperature=float(a.get("temperature", 0)),
            max_schema_retries=a.get("max_schema_retries", 2),
            parallel_rules=a.get("parallel_rules", True),
        )


@dataclass(frozen=True)
class EvaluationConfig:
    severity_model: str = "meta.llama3-1-70b-instruct-v1:0"   # Anexo E
    severity_scale_max: int = 5                        # S_max
    severity_tokens: tuple[int, ...] = (1, 2, 3, 4, 5)
    rrf_k_smoothing: int = 60                          # k_RRF
    review_thresholds_pct: tuple[int, ...] = (10, 20)

    @staticmethod
    def from_yaml() -> "EvaluationConfig":
        e = load_hyperparameters().get("evaluation", {})
        rrf = e.get("rrf", {})
        return EvaluationConfig(
            severity_model=e.get("severity_model", "meta.llama3-1-70b-instruct-v1:0"),
            severity_scale_max=e.get("severity_scale_max", 5),
            severity_tokens=tuple(e.get("severity_tokens", [1, 2, 3, 4, 5])),
            rrf_k_smoothing=rrf.get("k_smoothing", 60),
            review_thresholds_pct=tuple(rrf.get("review_thresholds_pct", [10, 20])),
        )


@dataclass(frozen=True)
class PipelineConfig:
    """Vista consolidada de toda la configuración del pipeline."""
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig.from_yaml)
    diarization: DiarizationConfig = field(default_factory=DiarizationConfig.from_yaml)
    lora: LoRAConfig = field(default_factory=LoRAConfig.from_yaml)
    asr_training: ASRTrainingConfig = field(default_factory=ASRTrainingConfig.from_yaml)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig.from_yaml)
    indexing: IndexingConfig = field(default_factory=IndexingConfig.from_yaml)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig.from_yaml)
    adjudication: AdjudicationConfig = field(default_factory=AdjudicationConfig.from_yaml)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig.from_yaml)


@lru_cache(maxsize=1)
def get_config() -> PipelineConfig:
    """Devuelve la configuración consolidada (memorizada)."""
    return PipelineConfig()


# ===========================================================================
# Fijación de semillas para reproducibilidad
# ===========================================================================

def set_global_seeds(seed: int | None = None, deterministic: bool = True) -> int:
    """
    Fija las semillas de random, numpy y torch para reproducibilidad.

    Corresponde a la plantilla `seed_fixture_template` de random_seeds.yaml.

    Parámetros
    ----------
    seed          : semilla a usar. Si es None, usa GLOBAL_SEED.
    deterministic : si True, fuerza modo determinista en cuDNN.

    Retorna
    -------
    La semilla efectivamente aplicada.
    """
    seed = GLOBAL_SEED if seed is None else seed

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        
        np.random.seed(seed)
    except ImportError:
        pass

    try:
        
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            if deterministic:
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
    except ImportError:
        pass

    return seed


# ===========================================================================
# Lexicón financiero (compartido con metrics_asr.py para FTWER)
# ===========================================================================

def lexicon_financiero() -> set[str]:
    """
    Lexicón de términos financieros y regulatorios relevantes para la banca
    privada colombiana, usado como:
      (i)  contexto de prompt (keywords) durante la transcripción ASR, y
      (ii) referencia para el cálculo de FTWER (ver metrics_asr.py).

    En producción se construye a partir de la documentación interna del área
    de cumplimiento y del conocimiento experto acumulado (§4.3 de la tesis).
    Presentamos un lexicón de ejemplo con términos genéricos que podrían ser 
    relevantes debido a la confidencialidad de los datos reales.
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
        "financiación", "terrorismo", "sipla",
        # Suitability y asesoría
        "adecuación", "asesor", "asesoría", "recomendación", "objetivo",
        "horizonte", "plazo", "tolerancia", "inversionista",
        # Costos y comisiones
        "comisión", "spread", "tasa", "costo", "cargo", "administración",
        "gestión", "mantenimiento", "retiro", "penalidad",
    }


# ===========================================================================
# EJECUCIÓN DE EJEMPLO
# ===========================================================================

if __name__ == "__main__":
    configure_logging()
    cfg = get_config()
    seed = set_global_seeds()

    logger.info("Semilla global fijada: %s", seed)
    logger.info("=== Hiperparámetros cargados (resumen) ===")
    logger.info(
        "  Preprocesamiento : %s Hz, %s, SNR<%s dB",
        cfg.preprocessing.target_sample_rate_hz,
        cfg.preprocessing.loudness_standard,
        cfg.preprocessing.snr_threshold_db,
    )
    logger.info(
        "  Diarización      : %s, hablantes [%s,%s]",
        cfg.diarization.model,
        cfg.diarization.min_speakers,
        cfg.diarization.max_speakers,
    )
    logger.info(
        "  LoRA             : r=%s, ~%.2fM params",
        cfg.lora.rank,
        cfg.lora.trainable_parameters_approx / 1e6,
    )
    logger.info(
        "  Entrenamiento ASR: lr=%s, warmup=%s, batch=%s",
        cfg.asr_training.learning_rate_initial,
        cfg.asr_training.warmup_steps,
        cfg.asr_training.batch_size,
    )
    logger.info("  Fragmentación    : max %s palabras", cfg.chunking.max_chunk_words)
    logger.info(
        "  Indexación       : %s (dim %s), HNSW m=%s",
        cfg.indexing.embedding_model,
        cfg.indexing.embedding_dimension,
        cfg.indexing.hnsw_m,
    )
    logger.info(
        "  Recuperación     : α=%s, k'=%s, k=%s",
        cfg.retrieval.hybrid_alpha,
        cfg.retrieval.candidates_per_method,
        cfg.retrieval.final_candidates_k,
    )
    logger.info(
        "  Adjudicación     : %s, T=%s",
        cfg.adjudication.model,
        cfg.adjudication.temperature,
    )
    logger.info(
        "  Evaluación       : severidad %s, RRF k=%s",
        cfg.evaluation.severity_model,
        cfg.evaluation.rrf_k_smoothing,
    )
