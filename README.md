# anexos_tesis

Repositorio de anexos de reproducibilidad para la tesis sobre ASR, diarizacion y
RAG aplicado al monitoreo de cumplimiento normativo en llamadas de asesoria
financiera.

## Estructura

```text
configs/              Hiperparametros, versiones, semillas, esquema JSON y plantilla de evaluacion
docs/                 Documentacion de anexos y tablas derivadas
examples/             Ejemplos sinteticos publicables
src/anexos_tesis/     Codigo Python empaquetado por dominio
tests/                Pruebas automatizadas
```

El detalle del pipeline esta en [docs/pipeline.md](docs/pipeline.md).

Demo de ajuste fino ASR con manifiestos sinteticos:
[docs/asr_finetune_demo.md](docs/asr_finetune_demo.md).

## Ejecucion

Instalacion editable para desarrollo:

```bash
pip install -e .
```

Ejecucion del pipeline completo:

```bash
python -m anexos_tesis.pipeline.run_pipeline \
    --calls-manifest data/test_calls.jsonl \
    --rules-json data/rules.json \
    --lora-adapter checkpoints/whisper_largev3_lora_fin/best_lora_adapter \
    --opensearch-host my-domain.us-east-1.es.amazonaws.com \
    --ground-truth-json data/test_labels.json \
    --output-dir runs/test
```

Los datos reales, audio, checkpoints y salidas de ejecucion no se versionan.
