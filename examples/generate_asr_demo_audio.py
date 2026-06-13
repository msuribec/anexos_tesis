"""Generate tiny deterministic WAV fixtures for ASR fine-tuning manifests.

The generated audio is only meant to make the demo manifests decodable by the
fine-tuning loader. It is synthetic tone audio and is not valid training data.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import wave
from pathlib import Path
from typing import Iterable


REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = (
    REPO_ROOT / "examples" / "asr_train_manifest_demo.jsonl",
    REPO_ROOT / "examples" / "asr_val_manifest_demo.jsonl",
)
REQUIRED_KEYS = {"call_id", "audio_path", "text"}
SAMPLE_RATE_HZ = 16_000
DURATION_S = 2.0
AMPLITUDE = 0.18


def load_manifest(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            missing = REQUIRED_KEYS - set(row)
            if missing:
                missing_keys = ", ".join(sorted(missing))
                raise ValueError(f"{path}:{line_no} missing keys: {missing_keys}")
            rows.append(row)
    if not rows:
        raise ValueError(f"{path} has no manifest rows")
    return rows


def resolve_audio_path(audio_path: str) -> Path:
    path = Path(audio_path)
    return path if path.is_absolute() else REPO_ROOT / path


def _frequency_for_call(call_id: str) -> float:
    digest = hashlib.sha256(call_id.encode("utf-8")).digest()
    return 220.0 + digest[0] % 440


def write_demo_wav(path: Path, call_id: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_samples = int(SAMPLE_RATE_HZ * DURATION_S)
    frequency = _frequency_for_call(call_id)

    frames = bytearray()
    for i in range(n_samples):
        t = i / SAMPLE_RATE_HZ
        fade = min(1.0, i / 800, (n_samples - i) / 800)
        sample = AMPLITUDE * fade * math.sin(2.0 * math.pi * frequency * t)
        frames.extend(struct.pack("<h", int(sample * 32767)))

    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE_HZ)
        wav.writeframes(frames)


def validate_disjoint_call_ids(train_rows: Iterable[dict[str, str]], val_rows: Iterable[dict[str, str]]) -> None:
    train_ids = {row["call_id"] for row in train_rows}
    val_ids = {row["call_id"] for row in val_rows}
    overlap = train_ids & val_ids
    if overlap:
        raise ValueError(f"Train/validation manifests share call_id values: {sorted(overlap)}")


def main() -> None:
    train_rows = load_manifest(MANIFESTS[0])
    val_rows = load_manifest(MANIFESTS[1])
    validate_disjoint_call_ids(train_rows, val_rows)

    rows = train_rows + val_rows
    for row in rows:
        write_demo_wav(resolve_audio_path(row["audio_path"]), row["call_id"])

    print(f"Generated {len(rows)} WAV files at data/asr_demo/audio/")
    print(f"Format: {SAMPLE_RATE_HZ} Hz, mono, PCM 16-bit, {DURATION_S:.1f} s")


if __name__ == "__main__":
    main()
