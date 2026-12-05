"""Local speech to text with faster-whisper (MIT, github.com/SYSTRAN/faster-whisper): no network, no
rate limits. small.en for final transcripts (~0.9 s on a laptop CPU), base.en for live captions (~0.4 s)."""

from __future__ import annotations

import logging
import os
import re
import threading

import numpy as np

log = logging.getLogger("kit")

FINAL_MODEL = os.environ.get("WHISPER_MODEL", "small.en")
PARTIAL_MODEL = os.environ.get("WHISPER_PARTIAL_MODEL", "base.en")
# What Whisper "hears" in near-silence (it was trained on subtitles)
HALLUCINATIONS = re.compile(r"^(?:thank you\.?|thanks for watching\.?|you\.?|bye\.?|\.+|\[.*\]|\(.*\))$", re.IGNORECASE)

_models: dict[str, object] = {}
_lock = threading.Lock()


def _model(name: str):
    with _lock:
        if name not in _models:
            from faster_whisper import WhisperModel
            _models[name] = WhisperModel(name, device="cpu", compute_type="int8", cpu_threads=4)
            log.info(f"Whisper {name} loaded")
        return _models[name]


def warm_up() -> None:
    """Load both models (downloads them the first time) so the first turn isn't slow."""
    for name in (FINAL_MODEL, PARTIAL_MODEL):
        _model(name)


def transcribe(pcm16: bytes, final: bool, context: str = "") -> str:
    audio = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
    segments, _ = _model(FINAL_MODEL if final else PARTIAL_MODEL).transcribe(
        audio, language="en", beam_size=5 if final else 1, vad_filter=False, without_timestamps=True,
        condition_on_previous_text=False, initial_prompt=context[-200:] or None)
    text = " ".join(s.text.strip() for s in segments if s.no_speech_prob < 0.6).strip()
    return "" if HALLUCINATIONS.match(text) else text
