"""
Runtime device helpers for WhisperX/CTranslate2 ASR steps.

WhisperX transcription uses faster-whisper, which is backed by CTranslate2.
On macOS, the installed CTranslate2 wheel is commonly CPU-only; requesting
CUDA in that environment raises before transcription starts.
"""

from __future__ import annotations

import logging

DEFAULT_DEVICE = "auto"
DEFAULT_COMPUTE_TYPE = "auto"
CUDA_COMPUTE_TYPE = "float16"
CPU_COMPUTE_TYPE = "int8"

_LOG = logging.getLogger(__name__)


def cuda_is_available() -> bool:
    """Return whether PyTorch can see a CUDA device."""
    try:
        import torch
    except Exception as exc:  # pragma: no cover - depends on optional ASR deps
        _LOG.debug("Could not inspect CUDA availability: %s", exc)
        return False
    return bool(torch.cuda.is_available())


def resolve_whisperx_device(
    requested_device: str | None,
    logger: logging.Logger | None = None,
) -> str:
    """
    Resolve a user-facing WhisperX device value to one supported in this project.

    CTranslate2 does not use Apple MPS for faster-whisper inference, so the
    portable fallback for non-CUDA machines is CPU.
    """
    log = logger or _LOG
    requested = (requested_device or DEFAULT_DEVICE).strip().lower()

    if requested == DEFAULT_DEVICE:
        return "cuda" if cuda_is_available() else "cpu"

    if requested == "cuda":
        if cuda_is_available():
            return "cuda"
        log.warning(
            "CUDA was requested for WhisperX, but torch.cuda.is_available() is false; "
            "using CPU instead."
        )
        return "cpu"

    if requested == "cpu":
        return "cpu"

    if requested in {"mps", "metal"}:
        log.warning(
            "WhisperX transcription uses CTranslate2, which does not run on Apple %s "
            "in this setup; using CPU instead.",
            requested.upper(),
        )
        return "cpu"

    log.warning("Unsupported WhisperX device %r; using CPU instead.", requested_device)
    return "cpu"


def resolve_asr_runtime(
    requested_device: str | None,
    requested_compute_type: str | None,
    logger: logging.Logger | None = None,
) -> tuple[str, str]:
    """Resolve compatible WhisperX device and compute_type values."""
    log = logger or _LOG
    device = resolve_whisperx_device(requested_device, log)
    compute_type = (requested_compute_type or DEFAULT_COMPUTE_TYPE).strip().lower()

    if compute_type in {DEFAULT_COMPUTE_TYPE, "default"}:
        return device, CUDA_COMPUTE_TYPE if device == "cuda" else CPU_COMPUTE_TYPE

    if device == "cpu" and compute_type in {"float16", "int8_float16"}:
        log.warning(
            "compute_type=%s is not compatible with CPU WhisperX inference here; "
            "using %s instead.",
            compute_type,
            CPU_COMPUTE_TYPE,
        )
        return device, CPU_COMPUTE_TYPE

    return device, compute_type
