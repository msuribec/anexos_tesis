import argparse
import sys
from src.logging_utils import configure_logging,get_logger
from src.asr.device import DEFAULT_DEVICE

configure_logging()
logger = get_logger(__name__)


def demo_preprocess(parser: argparse.ArgumentParser, remaining_args: list[str]):

    import json
    
    from dataclasses import asdict
    from src.asr.preprocess import AudioPreprocessor
    
    parser.add_argument("--call-id", required=True)
    parser.add_argument("--input", required=True, help="Ruta al WAV original.")
    parser.add_argument("--output-dir", default="data/preprocessed")
    parser.add_argument("--hf-token", default=None, help="Token de Hugging Face para Pyannote.")
    args = parser.parse_args(remaining_args)
    
    preprocessor = AudioPreprocessor(hf_token=args.hf_token)
    res = preprocessor.run(args.call_id, args.input, args.output_dir)
    logger.info("%s", json.dumps(asdict(res), ensure_ascii=False, indent=2))

def demo_transcribe(parser: argparse.ArgumentParser, remaining_args: list[str]):

    from src.asr.transcribe import WhisperTranscriber


    parser.add_argument("--call-id", required=True)
    parser.add_argument("--audio", required=True, help="WAV preprocesado (16 kHz mono).")
    parser.add_argument("--lora-adapter", default=None,
                        help="Directorio best_lora_adapter de finetune_whisper_lora.py.")
    parser.add_argument("--output-dir", default="data/transcripts")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(remaining_args)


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


def demo_diarize(parser: argparse.ArgumentParser, remaining_args: list[str]):

    from src.asr.diarize import SpeakerDiarizer

    parser.add_argument("--call-id", required=True)
    parser.add_argument("--audio", required=True, help="WAV preprocesado (16 kHz mono).")
    parser.add_argument("--output-dir", default="data/diarization")
    parser.add_argument("--hf-token", default=None, help="Token Hugging Face (Pyannote).")
    args = parser.parse_args(remaining_args)

    diarizer = SpeakerDiarizer(hf_token=args.hf_token)
    res = diarizer.run(args.call_id, args.audio, args.output_dir)
    logger.info(
        "Hablantes detectados: %s | segmentos: %s",
        res["n_speakers_detected"],
        len(res["segments"]),
    )
    logger.info("RTTM: %s", res["rttm_path"])

def demo_align(parser: argparse.ArgumentParser,remaining_args: list[str]):
    import json
    from src.asr.align import ForcedAligner
    
    
    parser.add_argument("--call-id", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--transcript-json", required=True,
                        help="Salida de asr_p3_transcribe.py (.transcript.json).")
    parser.add_argument("--diarization-json", required=True,
                        help="Salida de asr_p2_diarize.py (.diarization.json).")
    parser.add_argument("--output-dir", default="data/aligned")
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    args = parser.parse_args(remaining_args)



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

def demo_assign_roles(parser: argparse.ArgumentParser, remaining_args: list[str]):

    import json 
    from src.asr.assign_roles import RoleAssigner

    parser.add_argument("--call-id", required=True)
    parser.add_argument("--aligned-json", required=True,
                        help="Salida de asr_p4_align.py (.aligned.json).")
    parser.add_argument("--metadata-json", required=True,
                        help="JSON con metadatos: direction, caller_id, callee_id.")
    parser.add_argument("--output-dir", default="data/gold")
    parser.add_argument("--region", default="us-east-1")
    args = parser.parse_args(remaining_args)

    with open(args.aligned_json, encoding="utf-8") as f:
        aligned = json.load(f)
    with open(args.metadata_json, encoding="utf-8") as f:
        metadata = json.load(f)

    assigner = RoleAssigner(region_name=args.region)
    gold = assigner.run(args.call_id, aligned["segments"], metadata, args.output_dir)
    logger.info("Gold JSON construido: %s segmentos", len(gold["segments"]))
    logger.info("Mapa de roles: %s", gold["role_map"])


if __name__ == "__main__":
    first_parser = argparse.ArgumentParser(add_help=False)
    first_parser.add_argument("--demo", choices=["preprocess", "transcribe", "diarize", "align", "assign_roles"])
    first_args, remaining_args = first_parser.parse_known_args()

    second_parser = argparse.ArgumentParser(
        prog=f"{sys.argv[0]} {first_args.demo}"
    )


    match first_args.demo:
        case "preprocess":
            demo_preprocess(second_parser,remaining_args)
        case "transcribe":
            demo_transcribe(second_parser,remaining_args)
        case "diarize":
            demo_diarize(second_parser,remaining_args)
        case "align":
            demo_align(second_parser,remaining_args)
        case "assign_roles":
            demo_assign_roles(second_parser,remaining_args)