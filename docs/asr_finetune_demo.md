# Demo de ajuste fino ASR con Whisper LoRA

Este demo muestra el formato de los manifiestos que consume
`src/asr/finetune_whisper_lora.py` y genera WAV sintéticos mínimos para que las
rutas de audio sean decodificables. Los audios son tonos artificiales: sirven
para probar el cableado del demo, no para entrenar un modelo útil.

## Archivos incluidos

- `examples/asr_train_manifest_demo.jsonl`: seis ejemplos de entrenamiento.
- `examples/asr_val_manifest_demo.jsonl`: dos ejemplos de validación.
- `examples/generate_asr_demo_audio.py`: genera los WAV referenciados por ambos
  manifiestos en `data/asr_demo/audio/`.

Cada línea del manifiesto es un objeto JSON con:

```json
{"call_id": "ASR-DEMO-TR-001", "audio_path": "data/asr_demo/audio/ASR-DEMO-TR-001.wav", "text": "transcripción verificada ..."}
```

## Preparación

Instala el proyecto con las dependencias de ASR:

```bash
uv pip install -e '.[asr]' datasets evaluate
```

En algunos entornos recientes, `datasets.Audio` y `torchaudio` requieren
`torchcodec` para decodificar audio. Instala una versión compatible con tu
versión de `torch`; la tabla oficial está en
https://pypi.org/project/torchcodec/.

## Ejecución del demo

Genera primero los WAV sintéticos:

```bash
.venv/bin/python examples/generate_asr_demo_audio.py
```

Ejecuta el entrypoint verificado del checkout actual:

```bash
.venv/bin/python -m src.asr.finetune_whisper_lora \
    --train-manifest examples/asr_train_manifest_demo.jsonl \
    --val-manifest examples/asr_val_manifest_demo.jsonl \
    --output-dir runs/asr_demo/whisper_largev3_lora \
    --max-steps 1 \
    --seed 42
```

Notas:

- `--max-steps 1` limita la corrida a una prueba de cableado. El procedimiento
  real de la tesis usa hasta 2000 pasos con parada temprana por WER.
- El primer arranque puede descargar `openai/whisper-large-v3`, que es pesado.
- Los directorios `data/`, `checkpoints/` y `runs/` no se versionan.
