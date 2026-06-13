"""
Procedimiento de fine-tuning de Whisper large-v3 al dominio
financiero de la banca privada colombiana mediante adaptadores LoRA.

Este script reproduce el procedimiento descrito en §5.3 y el Anexo B de la
tesis. El modelo base permanece congelado y solo se entrenan matrices de bajo
rango (LoRA) insertadas en las proyecciones de consulta (Q) y valor (V) de la
autoatención y la atención cruzada del DECODIFICADOR de Whisper large-v3.

Hiperparámetros (Anexo B — Tabla A1):
  - Rango LoRA r                 = 16
  - Capas LoRA                   = autoatención decoder (Q,V) + atención cruzada (Q,V)
  - Parámetros entrenables       ≈ 5,24 M (de 1.550 M del modelo completo)
  - Optimizador                  = AdamW
  - Tasa de aprendizaje inicial  = 5 x 10^-5
  - Calentamiento (warmup)       = 250 iteraciones, lineal
  - Decaimiento del LR           = coseno
  - Tamaño de lote (batch)       = 8
  - Frecuencia de evaluación     = cada 50 pasos
  - Parada temprana              = 5 evaluaciones sin mejora en WER
  - Función de pérdida           = entropía cruzada por token
  - Criterio de checkpoint       = menor WER en validación

Datos (§5.1.2):
  - D_ft     (200 llamadas con transcripción verificada)  -> entrenamiento
  - D_val_ASR (200 llamadas, disjunto de D_ft)             -> validación

Por privacidad, el audio real no se publica. Este script consume MANIFIESTOS
JSONL con la ruta del audio (ya preprocesado a 16 kHz mono, ver
asr_p1_preprocess.py) y su transcripción de referencia verificada:

  {"call_id": "CALL-000001", "audio_path": "/data/ft/CALL-000001.wav",
   "text": "buenos días le habla su asesor financiero ..."}

Verificación del conteo de parámetros (coincide con la tesis):
  Whisper large-v3: decoder con L=32 capas, dimensión d=1280.
  Cada matriz LoRA de rango r sobre una proyección d×d añade  2·r·d  params.
  Matrices adaptadas por capa = 4 (self Q, self V, cross Q, cross V).
  Total = L · 4 · (2·r·d) = 32 · 4 · (2·16·1280) = 5.242.880 ≈ 5,24 M.

Dependencias:
  pip install torch>=2.2.0 transformers>=4.40.0 peft>=0.11.0 \
              accelerate>=0.30.0 datasets>=2.18.0 jiwer>=3.0.0 \
              torchaudio>=2.2.0 soundfile>=0.12.1

Uso:
  python -m anexos_tesis.asr.finetune_whisper_lora \
      --train-manifest data/d_ft.jsonl \
      --val-manifest   data/d_val_asr.jsonl \
      --output-dir     checkpoints/whisper_largev3_lora_fin
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torchaudio
# Configuración y semillas (única fuente de verdad de hiperparámetros)
from src.config import (
    ASRTrainingConfig,
    LoRAConfig,
    set_global_seeds,
    lexicon_financiero,
)
from datasets import Dataset
from src.logging_utils import configure_logging, get_logger
from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    EarlyStoppingCallback,
)
logger = get_logger(__name__)

# Whisper large-v3 tiene un decodificador de 32 capas y dimensión 1280.
WHISPER_LARGE_V3_DECODER_LAYERS = 32
WHISPER_LARGE_V3_D_MODEL = 1280

# Idioma y tarea de Whisper para banca privada colombiana
WHISPER_LANGUAGE = "es"
WHISPER_TASK = "transcribe"


# ===========================================================================
# 1. DATASET — manifiestos D_ft y D_val_ASR
# ===========================================================================

def load_manifest(path: str | Path) -> list[dict[str, Any]]:
    """
    Carga un manifiesto JSONL con campos: call_id, audio_path, text.

    El audio debe estar previamente preprocesado a 16 kHz mono
    (ver asr_p1_preprocess.py). La transcripción `text` es la referencia
    verificada por el equipo de cumplimiento.
    """
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            assert "audio_path" in row and "text" in row, (
                f"Cada línea del manifiesto requiere 'audio_path' y 'text': {row}"
            )
            rows.append(row)
    return rows


def load_audio_array(
    audio_path: str | Path,
    target_sample_rate: int = 16000,
) -> dict[str, Any]:
    """
    Carga audio en memoria sin `datasets.Audio` para evitar depender de
    TorchCodec/FFmpeg en el paso de fine-tuning.
    """
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"No se encontro el audio del manifiesto: {path}")

    samples, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    if samples.size == 0:
        raise ValueError(f"Audio vacio en el manifiesto: {path}")

    mono = samples.mean(axis=1)
    if int(sample_rate) != int(target_sample_rate):
        waveform = torch.from_numpy(mono.copy()).unsqueeze(0)
        mono = torchaudio.functional.resample(
            waveform,
            orig_freq=int(sample_rate),
            new_freq=int(target_sample_rate),
        ).squeeze(0).numpy()
        sample_rate = target_sample_rate

    return {
        "array": mono.astype(np.float32, copy=False),
        "sampling_rate": int(sample_rate),
    }


def build_hf_dataset(
    manifest_rows: list[dict[str, Any]],
    processor,
    target_sample_rate: int = 16000,
):
    """
    Construye un `datasets.Dataset` listo para el Seq2SeqTrainer de Whisper.

    Cada ejemplo se convierte en:
      - input_features : log-mel spectrogram (codificador de Whisper)
      - labels         : ids de los tokens de la transcripción de referencia
    """


    ds = Dataset.from_list(manifest_rows)

    feature_extractor = processor.feature_extractor
    tokenizer = processor.tokenizer

    def _prepare(example: dict[str, Any]) -> dict[str, Any]:
        audio = load_audio_array(
            example["audio_path"],
            target_sample_rate=target_sample_rate,
        )
        # Espectrograma log-mel (entrada del codificador)
        example["input_features"] = feature_extractor(
            audio["array"], sampling_rate=audio["sampling_rate"]
        ).input_features[0]
        # Tokenización de la transcripción de referencia (entropía cruzada por token)
        example["labels"] = tokenizer(example["text"]).input_ids
        return example

    ds = ds.map(_prepare, remove_columns=ds.column_names)
    return ds


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """
    Collator estándar para fine-tuning de Whisper: aplica padding a las
    features de audio y a las etiquetas por separado, y reemplaza el padding
    de las etiquetas por -100 para que se ignore en la entropía cruzada.
    """
    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        # 1) Features de audio -> tensor con padding
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(
            input_features, return_tensors="pt"
        )

        # 2) Etiquetas -> tensor con padding
        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(
            label_features, return_tensors="pt"
        )

        # Padding -> -100 para ignorarlo en la pérdida (cross-entropy por token)
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        # Si el bos del decodificador ya fue añadido por el tokenizer, lo quitamos
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


# ===========================================================================
# 2. LoRA — inserción de adaptadores en Q,V del decodificador
# ===========================================================================

def resolve_lora_target_modules(model) -> list[str]:
    """
    Devuelve los NOMBRES EXACTOS de los módulos a adaptar con LoRA, restringidos
    a las proyecciones Q y V de:
        - la autoatención del decodificador      (self_attn.q_proj / v_proj)
        - la atención cruzada del decodificador   (encoder_attn.q_proj / v_proj)

    En la implementación de Whisper de Hugging Face:
        model.model.decoder.layers.{i}.self_attn.q_proj
        model.model.decoder.layers.{i}.self_attn.v_proj
        model.model.decoder.layers.{i}.encoder_attn.q_proj   (atención cruzada)
        model.model.decoder.layers.{i}.encoder_attn.v_proj

    NO se adaptan ni el codificador ni las proyecciones K/Out, en línea con el
    Anexo B (solo Q,V de autoatención y atención cruzada del decodificador).
    """
    targets: list[str] = []
    for name, _module in model.named_modules():
        if "decoder" not in name:
            continue
        is_self_qv = name.endswith("self_attn.q_proj") or name.endswith("self_attn.v_proj")
        is_cross_qv = name.endswith("encoder_attn.q_proj") or name.endswith("encoder_attn.v_proj")
        if is_self_qv or is_cross_qv:
            targets.append(name)
    return targets


def attach_lora_adapters(model, lora_cfg: LoRAConfig):
    """
    Inserta adaptadores LoRA (rango r) y congela el resto del modelo.

    Ecuación 2 de la tesis:  h = W0·x + (B·A)·x , con A∈R^{r×d}, B∈R^{d×r},
    W0 congelado.
    """
    from peft import LoraConfig, get_peft_model

    target_modules = resolve_lora_target_modules(model)

    peft_config = LoraConfig(
        r=lora_cfg.rank,                 # r = 16
        lora_alpha=lora_cfg.rank,        # alpha = r (escala unitaria, convención habitual)
        target_modules=target_modules,   # solo Q,V del decodificador (self + cross)
        lora_dropout=0.0,                # sin dropout adicional (dataset pequeño, control por early stopping)
        bias="none",
        # Whisper es seq2seq de habla -> texto; PEFT lo trata como feature extraction
        task_type=None,
    )

    model = get_peft_model(model, peft_config)
    return model, target_modules


def count_trainable_parameters(model) -> tuple[int, int]:
    """Devuelve (entrenables, totales)."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def prepare_for_lora_gradient_checkpointing(model) -> None:
    """
    Evita que gradient checkpointing corte el grafo cuando el modelo base esta
    congelado y solo los adaptadores LoRA tienen gradiente.
    """
    model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()



# ===========================================================================
# 3. MÉTRICA — WER de validación (criterio de checkpoint y parada temprana)
# ===========================================================================

def build_compute_metrics(processor):
    """
    Construye la función compute_metrics que calcula el WER de validación.

    El mejor checkpoint y la parada temprana se rigen por este WER
    (Anexo B: criterio de checkpoint = menor WER en validación).
    """
    import jiwer

    tokenizer = processor.tokenizer
    normalize = jiwer.Compose([
        jiwer.ToLowerCase(),
        jiwer.RemovePunctuation(),
        jiwer.RemoveMultipleSpaces(),
        jiwer.Strip(),
    ])

    def compute_metrics(pred) -> dict[str, float]:
        import numpy as np

        pred_ids = pred.predictions
        label_ids = pred.label_ids

        # -100 -> pad token para poder decodificar las etiquetas
        label_ids = np.where(label_ids != -100, label_ids, tokenizer.pad_token_id)

        pred_str = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        wer = jiwer.wer(
            label_str, pred_str,
            truth_transform=normalize, hypothesis_transform=normalize,
        )
        return {"wer": wer}

    return compute_metrics


# ===========================================================================
# 4. PROCEDIMIENTO PRINCIPAL DE AJUSTE FINO
# ===========================================================================

def finetune(
    train_manifest: str | Path,
    val_manifest: str | Path,
    output_dir: str | Path,
    max_steps: int = 2000,
    seed: int | None = None,
) -> dict[str, Any]:
    """
    Ejecuta el ajuste fino completo de Whisper large-v3 con LoRA.

    Devuelve un resumen con la ruta del mejor checkpoint y el WER alcanzado.
    """


    # ---- Hiperparámetros (Anexo B) ----
    train_cfg = ASRTrainingConfig.from_yaml()
    lora_cfg = LoRAConfig.from_yaml()
    seed = set_global_seeds(seed)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("[1/6] Cargando modelo base: %s", train_cfg.base_model)
    processor = WhisperProcessor.from_pretrained(
        train_cfg.base_model, language=WHISPER_LANGUAGE, task=WHISPER_TASK
    )
    model = WhisperForConditionalGeneration.from_pretrained(train_cfg.base_model)

    # Configuración de generación para español + supresión de tokens forzados
    model.generation_config.language = WHISPER_LANGUAGE
    model.generation_config.task = WHISPER_TASK
    model.generation_config.forced_decoder_ids = None
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []

    logger.info(
        "[2/6] Insertando adaptadores LoRA (r=%s) en Q,V del decodificador",
        lora_cfg.rank,
    )
    model, target_modules = attach_lora_adapters(model, lora_cfg)
    prepare_for_lora_gradient_checkpointing(model)

    trainable, total = count_trainable_parameters(model)
    logger.info(
        "      Módulos adaptados : %s (%s capas × 4 matrices Q,V self+cross)",
        len(target_modules),
        WHISPER_LARGE_V3_DECODER_LAYERS,
    )
    logger.info(
        "      Parámetros entrenables : %s (~%.2f M)",
        f"{trainable:,}",
        trainable / 1e6,
    )
    logger.info(
        "      Parámetros totales     : %s (~%.3f B)  | %%entrenable: %.3f%%",
        f"{total:,}",
        total / 1e9,
        100 * trainable / total,
    )

    logger.info("[3/6] Construyendo datasets D_ft y D_val_ASR")
    train_rows = load_manifest(train_manifest)
    val_rows = load_manifest(val_manifest)
    logger.info(
        "      D_ft = %s llamadas | D_val_ASR = %s llamadas",
        len(train_rows),
        len(val_rows),
    )

    train_ds = build_hf_dataset(train_rows, processor, target_sample_rate=16000)
    val_ds = build_hf_dataset(val_rows, processor, target_sample_rate=16000)

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )
    compute_metrics = build_compute_metrics(processor)
    run_final_eval = max_steps >= train_cfg.evaluation_frequency_steps

    logger.info("[4/6] Configurando Seq2SeqTrainer (Anexo B)")
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=train_cfg.batch_size,          # 8
        per_device_eval_batch_size=train_cfg.batch_size,
        gradient_accumulation_steps=1,
        learning_rate=train_cfg.learning_rate_initial,             # 5e-5
        warmup_steps=train_cfg.warmup_steps,                       # 250 (lineal)
        lr_scheduler_type=train_cfg.lr_decay_strategy,             # "cosine"
        max_steps=max_steps,
        # --- Evaluación cada 50 pasos + checkpoint por menor WER ---
        eval_strategy="steps",
        eval_steps=train_cfg.evaluation_frequency_steps,          # 50
        save_strategy="steps",
        save_steps=train_cfg.evaluation_frequency_steps,          # 50
        logging_steps=10,
        predict_with_generate=True,                               # genera texto para WER
        generation_max_length=225,
        load_best_model_at_end=True,
        metric_for_best_model="wer",                              # criterio de checkpoint
        greater_is_better=False,                                  # menor WER es mejor
        # --- Optimizador AdamW (defecto de HF) + precisión ---
        optim="adamw_torch",
        fp16=torch.cuda.is_available(),
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to=[],
        seed=seed,
        data_seed=seed,
        remove_unused_columns=False,                              # requerido por PEFT
        label_names=["labels"],
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        processing_class=processor.feature_extractor,
        callbacks=[
            # Parada temprana: 5 evaluaciones consecutivas sin mejora en WER
            EarlyStoppingCallback(
                early_stopping_patience=train_cfg.early_stopping_patience  # 5
            )
        ],
    )

    logger.info(
        "[5/6] Entrenando (parada temprana = %s eval. sin mejora en WER)",
        train_cfg.early_stopping_patience,
    )
    train_result = trainer.train()

    logger.info("[6/6] Guardando mejor checkpoint (menor WER en validación)")
    best_dir = output_dir / "best_lora_adapter"
    # Solo se guardan los pesos LoRA + el processor (no los 1.550 M congelados)
    trainer.model.save_pretrained(best_dir)
    processor.save_pretrained(best_dir)

    if run_final_eval:
        eval_metrics = trainer.evaluate()
        best_wer = eval_metrics.get("eval_wer", float("nan"))
    else:
        logger.info(
            "Saltando evaluación final generativa: max_steps=%s < eval_steps=%s",
            max_steps,
            train_cfg.evaluation_frequency_steps,
        )
        best_wer = None

    summary = {
        "base_model": train_cfg.base_model,
        "lora_rank": lora_cfg.rank,
        "trainable_params": trainable,
        "trainable_params_million": round(trainable / 1e6, 2),
        "best_lora_adapter_dir": str(best_dir),
        "best_eval_wer": best_wer,
        "train_runtime_s": train_result.metrics.get("train_runtime"),
        "seed": seed,
        "hyperparameters": {
            "optimizer": train_cfg.optimizer,
            "learning_rate_initial": train_cfg.learning_rate_initial,
            "warmup_steps": train_cfg.warmup_steps,
            "lr_decay_strategy": train_cfg.lr_decay_strategy,
            "batch_size": train_cfg.batch_size,
            "evaluation_frequency_steps": train_cfg.evaluation_frequency_steps,
            "early_stopping_patience": train_cfg.early_stopping_patience,
        },
    }

    with open(output_dir / "finetune_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    if best_wer is None:
        logger.info("Ajuste fino completado sin WER final (corrida de humo).")
    else:
        logger.info("Ajuste fino completado. Mejor WER validación = %.4f", best_wer)
    logger.info("Adaptador LoRA guardado en: %s", best_dir)
    return summary


# ===========================================================================
# CLI
# ===========================================================================

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Ajuste fino de Whisper large-v3 con LoRA (banca privada CO)."
    )
    p.add_argument("--train-manifest", required=True,
                   help="JSONL de D_ft (200 llamadas con transcripción verificada).")
    p.add_argument("--val-manifest", required=True,
                   help="JSONL de D_val_ASR (200 llamadas, disjunto de D_ft).")
    p.add_argument("--output-dir", default="checkpoints/whisper_largev3_lora_fin",
                   help="Directorio de salida para checkpoints y adaptador.")
    p.add_argument("--max-steps", type=int, default=2000,
                   help="Tope de pasos (la parada temprana suele activarse antes; "
                        "la tesis observa el mejor WER ~1650 iteraciones).")
    p.add_argument("--seed", type=int, default=None,
                   help="Semilla global (por defecto config.GLOBAL_SEED).")
    return p


if __name__ == "__main__":
    configure_logging()
    args = _build_arg_parser().parse_args()
    finetune(
        train_manifest=args.train_manifest,
        val_manifest=args.val_manifest,
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        seed=args.seed,
    )
