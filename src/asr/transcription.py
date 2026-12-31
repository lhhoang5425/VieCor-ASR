"""Local Vietnamese speech recognition for VisionMate."""

from functools import lru_cache
from threading import Lock
from typing import BinaryIO

_load_lock = Lock()


@lru_cache(maxsize=1)
def _load_whisper():
    from faster_whisper import WhisperModel

    return WhisperModel("small", device="cpu", compute_type="int8")


def transcribe_vietnamese(audio: BinaryIO) -> str:
    with _load_lock:
        model = _load_whisper()
    segments, _ = model.transcribe(audio, language="vi", vad_filter=True)
    return " ".join(text for segment in segments if (text := segment.text.strip()))
