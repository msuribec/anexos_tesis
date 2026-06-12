# from src.asr.finetune_whisper_lora import _build_arg_parser, finetune, configure_logging

# if __name__ == "__main__":
#     configure_logging()
#     args = _build_arg_parser().parse_args()
#     finetune(
#         train_manifest=args.train_manifest,
#         val_manifest=args.val_manifest,
#         output_dir=args.output_dir,
#         max_steps=args.max_steps,
#         seed=args.seed,
#     )


import argparse
from src.logging_utils import configure_logging,get_logger
from src.asr.device import DEFAULT_DEVICE

configure_logging()
logger = get_logger(__name__)


def demo_preprocess():

    import json
    
    from dataclasses import asdict
    from src.asr.preprocess import AudioPreprocessor
    
    parser = argparse.ArgumentParser(description="Preprocesamiento de audio (Anexo C).")
    parser.add_argument("--call-id", required=True)
    parser.add_argument("--input", required=True, help="Ruta al WAV original.")
    parser.add_argument("--output-dir", default="data/preprocessed")
    parser.add_argument("--hf-token", default=None, help="Token de Hugging Face para Pyannote.")
    args = parser.parse_args()
    
    preprocessor = AudioPreprocessor(hf_token=args.hf_token)
    res = preprocessor.run(args.call_id, args.input, args.output_dir)
    logger.info("%s", json.dumps(asdict(res), ensure_ascii=False, indent=2))

def demo_transcribe():

    from src.asr.transcribe import WhisperTranscriber

    parser = argparse.ArgumentParser(
        description="ASR Whisper large-v3 + LoRA vía WhisperX (Anexo B)."
    )
    parser.add_argument("--call-id", required=True)
    parser.add_argument("--audio", required=True, help="WAV preprocesado (16 kHz mono).")
    parser.add_argument("--lora-adapter", default=None,
                        help="Directorio best_lora_adapter de finetune_whisper_lora.py.")
    parser.add_argument("--output-dir", default="data/transcripts")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()


    args = argparse.Namespace(
        call_id="call_001",
        audio="data/preprocessed/call_001.wav",
        lora_adapter=None,
        output_dir="data/transcripts",
        device="auto",
    )

    transcriber = WhisperTranscriber(device=args.device)
    res = transcriber.run( 
        args.call_id, args.audio, args.output_dir,
        lora_adapter_dir=args.lora_adapter,
    )
    logger.info("Segmentos transcritos: %s", len(res["segments"]))
    logger.info("Prompt financiero: %s términos", res["initial_prompt_terms"])


def demo_diarize():

    from src.asr.diarize import SpeakerDiarizer

    parser = argparse.ArgumentParser(description="Diarización con Pyannote 3.1 (Anexo C).")
    parser.add_argument("--call-id", required=True)
    parser.add_argument("--audio", required=True, help="WAV preprocesado (16 kHz mono).")
    parser.add_argument("--output-dir", default="data/diarization")
    parser.add_argument("--hf-token", default=None, help="Token Hugging Face (Pyannote).")
    args = parser.parse_args()

    args = argparse.Namespace(
        call_id="call_001",
        audio="data/preprocessed/call_001.wav",
        output_dir="data/diarization",
        hf_token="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",
    )

    diarizer = SpeakerDiarizer(hf_token=args.hf_token)
    res = diarizer.run(args.call_id, args.audio, args.output_dir)
    logger.info(
        "Hablantes detectados: %s | segmentos: %s",
        res["n_speakers_detected"],
        len(res["segments"]),
    )
    logger.info("RTTM: %s", res["rttm_path"])

def demo_align():
    import json
    from src.asr.align import ForcedAligner
    
    parser = argparse.ArgumentParser(
        description="Alineación forzada wav2vec2 + asignación de hablante (§5.2)."
    )
    parser.add_argument("--call-id", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--transcript-json", required=True,
                        help="Salida de asr_p3_transcribe.py (.transcript.json).")
    parser.add_argument("--diarization-json", required=True,
                        help="Salida de asr_p2_diarize.py (.diarization.json).")
    parser.add_argument("--output-dir", default="data/aligned")
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    args = parser.parse_args()



    with open(args.transcript_json, encoding="utf-8") as f:
        tj = json.load(f)
    with open(args.diarization_json, encoding="utf-8") as f:
        dj = json.load(f)

    whisperx_result = {"segments": tj["whisperx_segments"], "language": tj.get("language", "es")}
    aligner = ForcedAligner(device=args.device)
    res = aligner.run(
        args.call_id, args.audio, whisperx_result, dj["segments"], args.output_dir
    )
    logger.info(
        "Segmentos alineados: %s (%s de baja confianza)",
        res["n_segments"],
        res["n_low_confidence_segments"],
    )


if __name__ == "__main__":
    # demo_preprocess()
    # demo_transcribe()
    # demo_diarize()
    # demo_align()
    