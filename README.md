# Repositorio de anexos de reproducibilidad trabajo de grado

> Uribe Cano, M. S. (2026). *Integración de Reconocimiento Automático del Habla
> y Generación Aumentada por Recuperación para el Monitoreo del Cumplimiento
> Normativo en Llamadas de Asesoría Financiera en Banca Privada Colombiana*.
> Universidad EAFIT.

El proyecto reúne código, configuraciones y artefactos sintéticos para reproducir
la arquitectura ASR + diarización + RAG descrita en la tesis. Por privacidad, no
se versionan audios reales, checkpoints entrenados ni el texto literal de las
reglas corporativas de cumplimiento.

## Qué contiene

- **ASR y diarización**: preprocesamiento de audio, diarización con Pyannote,
  transcripción con WhisperX/Whisper large-v3, alineación forzada y asignación de
  roles asesor/cliente.
- **Ajuste fino ASR**: entrenamiento de Whisper large-v3 con adaptadores LoRA
  sobre manifiestos JSONL.
- **RAG de cumplimiento**: fragmentación de transcripciones, embeddings Cohere,
  indexación OpenSearch, búsqueda híbrida BM25+densa, reranking y adjudicación
  con LLM.
- **Evaluación**: WER, FTWER, DER, métricas de clasificación, RAGAS, severidad
  G-Eval y priorización por RRF.
- **Anexos reproducibles**: hiperparámetros, versiones, semillas, plantilla de
  adjudicación, esquema JSON de salida, codebook y tablas derivadas.

## Estructura

```text
configs/                    Hiperparámetros, versiones, semillas, prompt y esquema JSON
data/                       Artefactos JSON de ejemplo/proceso local; audios no versionados
demos/                      Wrappers y demos por componente
docs/                       Documentación larga, codebook LaTeX y tablas
examples/                   Manifiestos sintéticos y generador de WAV para la demo ASR
src/asr/                    Preprocesamiento, diarización, transcripción, alineación y LoRA
src/rag/                    Chunking, embeddings, búsqueda híbrida, reranking y adjudicación
src/eval/                   Métricas ASR, clasificación, RAGAS, severidad y RRF
src/config.py               Carga centralizada de configs y semillas
```

## Requisitos

- Python 3.10 o superior.
- `ffmpeg` y `ffmpeg-normalize` para el preprocesamiento de audio.
- Token de Hugging Face para modelos Pyannote cuando se ejecuta diarización o
  VAD real.
- Credenciales de AWS/Bedrock/OpenSearch para embeddings, Nova Pro, Llama y
  OpenSearch.
- Credenciales de Anthropic si se usa la ruta directa de Claude en
  `src/rag/adjudicate.py`.

El primer uso de ASR puede descargar modelos pesados como
`openai/whisper-large-v3`, WhisperX/faster-whisper y modelos de alineación.

## Instalación

Si no existe un entorno local:

Instalación con el archivo fijado del entorno actual:

```bash
pip install -r requirements.txt
```

Instalación editable mínima por extras del proyecto:

```bash
pip install -e '.[asr,rag]'
```

Verificación rápida de configuración:

```bash
.venv/bin/python -m src.config
```

## Cómo correr la demo

### Demo ASR LoRA con datos sintéticos

Esta demo valida que se pueda ejecutar el ajuste fino: genera audios WAV sintéticos de 2
segundos y usa manifiestos JSONL pequeños. Los audios son tonos artificiales;
sirven para probar rutas, decodificación y entrenamiento de humo, no para
entrenar un modelo útil.

1. Genera los WAV referenciados por los manifiestos:

```bash
python examples/generate_asr_demo_audio.py
```

Salida esperada:

```text
Generated 8 WAV files at data/asr_demo/audio/
Format: 16000 Hz, mono, PCM 16-bit, 2.0 s
```

2. Ejecuta una corrida mínima de fine-tuning:

```bash
python -m src.asr.finetune_whisper_lora \
    --train-manifest examples/asr_train_manifest_demo.jsonl \
    --val-manifest examples/asr_val_manifest_demo.jsonl \
    --output-dir runs/asr_demo/whisper_largev3_lora \
    --max-steps 1 \
    --seed 42
```

Notas:

- `--max-steps 1` es solo una prueba de cableado. El procedimiento real usa más
  pasos y parada temprana por WER.
- La salida se escribe en `runs/asr_demo/whisper_largev3_lora/`.
- `runs/`, `checkpoints/`, `*.wav` y `*.rttm` están ignorados por Git.
- El cargador de fine-tuning usa `soundfile` para decodificar audio y
  `torchaudio` solo para remuestrear cuando haga falta; no depende de
  `datasets.Audio` ni de TorchCodec.

### Demo RAG sin servicios externos

Esta demo no llama a OpenSearch ni a Bedrock. Solo muestra cómo se normalizan y
combinan puntuaciones BM25 y densas usando el `alpha` configurado en
`configs/pipeline_hyperparameters.yaml`.

```bash
python -m demos.demos_rag --demo hybrid_search
```

Salida esperada, abreviada:

```text
α (peso BM25) = 0.54 | k' = 20
c1: bm25_n=1.00 dense_n=0.73 -> s_hybrid=0.8762
```

### Demos por componente

Para consultar los argumentos de cada wrapper:

```bash
python -m demos.demos_asr --demo preprocess --help
python -m demos.demos_asr --demo diarize --help
python -m demos.demos_asr --demo transcribe --help
python -m demos.demos_asr --demo align --help
python -m demos.demos_asr --demo assign_roles --help
python -m demos.demos_rag --demo chunk  --help
```

Los pasos de preprocesamiento, diarización, transcripción, roles y RAG completo
requieren audio real o artefactos previos, además de las credenciales/modelos
indicados arriba.

## Formatos principales

Manifiesto ASR para fine-tuning:

```json
{"call_id": "ASR-DEMO-TR-001", "audio_path": "data/asr_demo/audio/ASR-DEMO-TR-001.wav", "text": "transcripción verificada ..."}
```

Manifiesto de llamadas para el pipeline completo:

```json
{"call_id": "call_001", "audio_path": "data/audio/call_001.wav", "direction": "Outbound", "caller_id": "advisor_001", "callee_id": "client_001"}
```

Reglas de cumplimiento:

```json
[
  {
    "rule_id": "R7",
    "title": "Título operativo de la regla",
    "internal_description": "Paráfrasis funcional",
    "full_text": "Texto completo inyectado en ejecución"
  }
]
```

## Flujo completo

El orquestador de integración está en `demos/run_pipeline.py` y encadena:

1. `src.asr.preprocess.AudioPreprocessor`
2. `src.asr.diarize.SpeakerDiarizer`
3. `src.asr.transcribe.WhisperTranscriber`
4. `src.asr.align.ForcedAligner`
5. `src.asr.assign_roles.RoleAssigner`
6. `src.rag.chunk.TranscriptChunker`
7. `src.rag.embed_index.EmbedIndexer`
8. `src.rag.hybrid_search.HybridSearcher`
9. `src.rag.rerank.Reranker`
10. `src.rag.adjudicate.CallAdjudicator`
11. `src.eval.severity_geval.SeverityEvaluator`
12. Métricas de clasificación y priorización RRF en `src/eval/`

La ejecución completa requiere manifiesto de llamadas, reglas, audio real,
credenciales cloud, modelos descargables y, opcionalmente, un adaptador LoRA:

```bash
.venv/bin/python -c "from demos.run_pipeline import main; main()" \
    --calls-manifest data/test_calls.jsonl \
    --rules-json data/rules.json \
    --lora-adapter checkpoints/whisper_largev3_lora_fin/best_lora_adapter \
    --opensearch-host my-domain.us-east-1.es.amazonaws.com \
    --ground-truth-json data/test_labels.json \
    --output-dir runs/test
```

Si se omite `--opensearch-host`, el orquestador solo ejecuta la etapa ASR y no
corre RAG/evaluación.

## Configuración

La fuente de verdad de parámetros está en `configs/`:

- `pipeline_hyperparameters.yaml`: hiperparámetros ASR, diarización, RAG y
  evaluación.
- `library_versions.yaml`: modelos, proveedores, infraestructura y versiones
  mínimas de librerías.
- `random_seeds.yaml`: semillas reportadas/no reportadas y plantilla de
  reproducibilidad.
- `evaluation_template.txt`: prompt de adjudicación por par llamada-regla.
- `adjudicator_output_schema.json`: esquema JSON validado para la salida del
  adjudicador.

Variables útiles:

```bash
export CODETHESIS_ARTIFACTS_DIR=configs
export CODETHESIS_SEED=42
```

## Artefactos de salida

Una corrida por llamada produce:

- `data/preprocessed/*.preprocess.json` y WAV preprocesado.
- `data/diarization/*.diarization.json` y RTTM.
- `data/transcripts/*.transcript.json`.
- `data/aligned/*.aligned.json`.
- `data/gold/*.gold.json`.
- `data/chunks/*.chunks.json`.
- `runs/*/adjudication/*.adjudication.json`.
- `runs/*/ranking_rrf.csv`, `classification_by_rule.csv`,
  `prioritization_by_rule.csv` y `evaluation_summary.json`.

## Privacidad y versionamiento

Este repositorio está preparado para publicar código y anexos sin revelar datos
sensibles. Los audios reales, transcripciones literales de clientes, reglas
corporativas completas, checkpoints y salidas pesadas deben mantenerse fuera de
Git. Los ejemplos versionados son sintéticos o derivados para reproducibilidad
metodológica.




Para más detalle del ajuste fino ASR, consulta
[`docs/asr_finetune_demo.md`](docs/asr_finetune_demo.md). Para una descripción
larga de la arquitectura, consulta [`docs/pipeline.md`](docs/pipeline.md).

## Ejecución de `demos/demos_asr.py`

Ejecuta estos comandos desde la raíz del repositorio, con el entorno virtual
activo o usando explícitamente `.venv/bin/python`. El wrapper recibe el nombre
del componente en `--demo`.

Preprocesamiento:

```bash
.venv/bin/python demos/demos_asr.py --demo preprocess \
    --call-id call_001 \
    --input data/asr_demo/audio/call_001.wav \
    --output-dir data/preprocessed \
    --hf-token "$HF_TOKEN"
```

Diarización:

```bash
.venv/bin/python demos/demos_asr.py --demo diarize \
    --call-id call_001 \
    --audio data/preprocessed/call_001.wav \
    --output-dir data/diarization \
    --hf-token "$HF_TOKEN"
```

Transcripción:

```bash
.venv/bin/python demos/demos_asr.py --demo transcribe \
    --call-id call_001 \
    --audio data/preprocessed/call_001.wav \
    --output-dir data/transcripts
```

Alineación:

```bash
.venv/bin/python demos/demos_asr.py --demo align \
    --call-id call_001 \
    --audio data/preprocessed/call_001.wav \
    --transcript-json data/transcripts/call_001.transcript.json \
    --diarization-json data/diarization/call_001.diarization.json \
    --output-dir data/aligned
```

Asignación de roles:

```bash
.venv/bin/python demos/demos_asr.py --demo assign_roles \
    --call-id call_001 \
    --aligned-json data/aligned/call_001.aligned.json \
    --metadata-json data/metadata/call_001.metadata.json \
    --output-dir data/gold
```

La asignación de roles usa Amazon Bedrock/Nova Pro, por lo que requiere
credenciales AWS válidas y acceso al modelo configurado.

Este proceso ya se corrió para el ejemplo local
`data/asr_demo/audio/call_001.wav`. Los artefactos disponibles de esa ejecución
quedaron en `data/preprocessed/call_001.wav`,
`data/preprocessed/call_001.preprocess.json`,
`data/diarization/call_001.diarization.json`,
`data/diarization/call_001.hyp.rttm`,
`data/transcripts/call_001.transcript.json`,
`data/aligned/call_001.aligned.json` y `data/chunks/call_001.chunks.json`.
