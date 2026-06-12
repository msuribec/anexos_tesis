# Código del pipeline — ASR + Diarización + RAG para cumplimiento normativo

Código de reproducibilidad del sistema descrito en:

> Uribe Cano, M.S. (2026). *Integración de Reconocimiento Automático del Habla y
> Generación Aumentada por Recuperación para el Monitoreo del Cumplimiento
> Normativo en Llamadas de Asesoría Financiera en Banca Privada Colombiana.*
> Universidad EAFIT.

El paquete `anexos_tesis` contiene el **procedimiento de ajuste fino** del
modelo ASR y el **pipeline completo** dividido en un módulo por paso. Los
hiperparámetros se leen desde `configs/` y se documentan inline con referencia
al Anexo correspondiente.

> El audio real y el texto literal de las 10 reglas no se publican por privacidad
> (Ley 1581 de 2012, §5.1.1 de la tesis). El código consume manifiestos y
> ejemplos sintéticos; los puntos de integración con servicios cloud (Amazon
> Bedrock, OpenSearch, SageMaker) quedan explícitos.

## Mapa de archivos → arquitectura de la tesis (Fig. de §5)

| Módulo | Paso | Componente en la tesis |
|---|---|---|
| `anexos_tesis.config` | — | Carga de hiperparámetros (Anexos B–E) + fijación de semillas |
| `anexos_tesis.asr.finetune_whisper_lora` | **Ajuste fino** | Whisper large-v3 + LoRA (Anexo B) |
| `anexos_tesis.asr.preprocess` | ASR-1 | Preprocesamiento: VAD · EBU R128 · 16 kHz (Anexo C) |
| `anexos_tesis.asr.diarize` | ASR-2 | Diarización Pyannote 3.1 (Anexo C) |
| `anexos_tesis.asr.transcribe` | ASR-3 | ASR Whisper large-v3 + LoRA (WhisperX) |
| `anexos_tesis.asr.align` | ASR-4 | Alineación forzada wav2vec2 + confianza por palabra |
| `anexos_tesis.asr.assign_roles` | ASR-5 | Asignación de roles (Nova Pro) → **Gold JSON** |
| `anexos_tesis.rag.chunk` | RAG-1 | Fragmentación + cabeceras contextuales (Anexo D) |
| `anexos_tesis.rag.embed_index` | RAG-2 | Embedding Cohere v3 + índice HNSW OpenSearch (Anexo D) |
| `anexos_tesis.rag.hybrid_search` | RAG-3 | Búsqueda híbrida BM25 + densa (Anexo E) |
| `anexos_tesis.rag.rerank` | RAG-4 | Reranking cross-encoder (Anexo E) |
| `anexos_tesis.rag.adjudicate` | RAG-5 | Adjudicación Claude Sonnet 4.6 (Anexo E) |
| `anexos_tesis.eval.severity_geval` | Eval | Severidad G-Eval, Llama 3.1 70B (Ecuación 16) |
| `anexos_tesis.pipeline.run_pipeline` | — | Orquestador de extremo a extremo |

Las métricas viven en `anexos_tesis.eval.metrics_*` y se invocan desde
`anexos_tesis.pipeline.run_pipeline`.

## Procedimiento de ajuste fino (lo esencial)

`anexos_tesis.asr.finetune_whisper_lora` congela los 1.550 M parámetros de
Whisper large-v3 y entrena solo adaptadores LoRA (≈ 5,24 M, **0,34 %**) en las
proyecciones Q y V de la autoatención y la atención cruzada del
**decodificador**.

Verificación del conteo de parámetros (coincide con la tesis):

```
L · 4 · (2·r·d) = 32 · 4 · (2·16·1280) = 5.242.880 ≈ 5,24 M
  L = 32 capas del decodificador      d = 1280 (dimensión)
  4 = {self_attn.q, self_attn.v, encoder_attn.q, encoder_attn.v}
  r = 16 (rango LoRA)
```

```bash
python -m anexos_tesis.asr.finetune_whisper_lora \
    --train-manifest data/d_ft.jsonl \
    --val-manifest   data/d_val_asr.jsonl \
    --output-dir     checkpoints/whisper_largev3_lora_fin
```

Formato de cada línea de los manifiestos (D_ft = 200 llamadas, D_val_ASR = 200):

```json
{"call_id": "CALL-000001", "audio_path": "/data/ft/CALL-000001.wav", "text": "transcripción verificada ..."}
```

## Hiperparámetros (Anexos B, C, D, E)

### Ajuste fino ASR — LoRA (Anexo B / Tabla A1)

| Hiperparámetro | Valor |
|---|---|
| Rango LoRA `r` | 16 |
| Capas LoRA | Decoder: autoatención (Q,V) + atención cruzada (Q,V) |
| Parámetros entrenables | ≈ 5,24 M |
| Optimizador | AdamW |
| Tasa de aprendizaje inicial `η₀` | 5 × 10⁻⁵ |
| Calentamiento (warmup) | 250 iteraciones, lineal |
| Decaimiento del LR | Coseno |
| Tamaño de lote | 8 |
| Frecuencia de evaluación | Cada 50 pasos |
| Parada temprana | 5 evaluaciones sin mejora en WER |
| Función de pérdida | Entropía cruzada por token |
| Criterio de checkpoint | Menor WER en validación |

### Preprocesamiento y diarización (Anexo C / Tabla A2)

| Hiperparámetro | Valor |
|---|---|
| Frecuencia de muestreo objetivo | 16 kHz (mono) |
| Norma de volumen | EBU R128 |
| Resolución temporal del VAD | 10 ms |
| Umbral SNR para reducción de ruido | 15 dB |
| Rango de número de hablantes | [2, 4] |

### Fragmentación e indexación (Anexo D / Tabla A3)

| Hiperparámetro | Valor |
|---|---|
| Tamaño máximo de fragmento | 220 palabras |
| Silencio mínimo para nuevo fragmento | 30 s |
| Tamaño mínimo de fragmento (fusión) | 15 palabras |
| Dimensión embedding (Cohere v3) | 1.024 |
| HNSW `m` | 16 |
| HNSW `ef_construction` | 128 |

### Pipeline RAG y evaluación (Anexo E / Tabla A4)

| Hiperparámetro | Valor |
|---|---|
| Peso BM25 en búsqueda híbrida `α` | 0,54 |
| Candidatos recuperados por método `k'` | 20 |
| Candidatos finales tras reranking `k` | 5 |
| Constante de suavizado RRF `k_RRF` | 60 |
| Temperatura LLM adjudicación | 0 |
| Reintentos por error de esquema | 2 |
| Escala de severidad G-Eval `S_max` | 5 |

## Modelos y servicios

| Función | Modelo |
|---|---|
| ASR | `openai/whisper-large-v3` + LoRA (WhisperX) |
| Alineación forzada | wav2vec2 |
| Diarización / VAD | `pyannote/speaker-diarization-3.1` / `pyannote/segmentation-3.0` |
| Embedding | `cohere.embed-multilingual-v3` (Bedrock) |
| Roles + resumen | `amazon.nova-pro-v1:0` (Bedrock, T=0) |
| Adjudicación | `claude-sonnet-4-6` (T=0) |
| Severidad (G-Eval) | `meta.llama3-1-70b-instruct-v1:0` (Bedrock) |

## Orden de ejecución de extremo a extremo

```bash
# 1) (una vez) Ajuste fino del ASR
python -m anexos_tesis.asr.finetune_whisper_lora --train-manifest data/d_ft.jsonl \
    --val-manifest data/d_val_asr.jsonl --output-dir checkpoints/whisper_largev3_lora_fin

# 2) Inferencia + RAG + evaluación sobre el conjunto de prueba
python -m anexos_tesis.pipeline.run_pipeline \
    --calls-manifest data/test_calls.jsonl \
    --rules-json data/rules.json \
    --lora-adapter checkpoints/whisper_largev3_lora_fin/best_lora_adapter \
    --opensearch-host my-domain.us-east-1.es.amazonaws.com \
    --ground-truth-json data/test_labels.json \
    --output-dir runs/test
```

Cada paso también puede ejecutarse de forma aislada (todos exponen una CLI con
`python -m <modulo> --help`).

## Dependencias

Versiones mínimas en `configs/library_versions.yaml`. Núcleo:

```bash
pip install torch>=2.2.0 transformers>=4.40.0 peft>=0.11.0 accelerate>=0.30.0 \
            whisperx>=3.1.1 pyannote.audio>=3.1.0 torchaudio>=2.2.0 \
            opensearch-py>=2.5.0 boto3>=1.34.0 cohere>=5.3.0 anthropic>=0.25.0 \
            jiwer>=3.0.0 scikit-learn>=1.4.0 ragas>=0.1.9 scipy>=1.12.0 \
            numpy>=1.26.0 pandas>=2.2.0 pyyaml>=6.0.1 jsonschema>=4.21.0 \
            sentence-transformers>=2.7.0
# Binarios: ffmpeg>=6.0, ffmpeg-normalize>=1.27
```

## Reproducibilidad

- Semillas: `anexos_tesis.config.set_global_seeds()` (plantilla de
  `configs/random_seeds.yaml`). La
  tesis no reporta las semillas exactas; el valor por defecto es 42 y puede
  fijarse con `CODETHESIS_SEED` o `--seed`.
- Modelos propietarios (Claude, Nova Pro, Llama) se invocan con **temperatura 0**
  y versión fijada para determinismo.
- El adaptador LoRA del mejor checkpoint (menor WER) se guarda junto con su
  configuración para reproducir la inferencia.
