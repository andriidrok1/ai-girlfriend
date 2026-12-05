"""Backup speech to text, used only when Deepgram Flux can't be reached (bad key, outage).

Same interface as `Ears` in stt.py. A tiny energy-based voice detector finds where you start and
stop talking; each finished utterance goes to the LLM provider (Gemini or OpenAI, via the
OpenAI-compatible API) as a WAV clip and comes back as text.

    ("start", "")   you started talking
    ("end", text)   you stopped for SILENCE_S: the transcript
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import wave
from collections.abc import Callable

from . import llm

log = logging.getLogger("kit")

RATE = 16000
FRAME = 1024  # 512 samples = 32 ms of PCM16, the window Silero VAD takes at 16 kHz
STEP = 0.032
SPEECH_P = 0.5  # Silero says "speech" above this...
QUIET_P = 0.35  # ...and "not speech" below this (the gap avoids flicker)
SILENCE_S = 1.0  # this much non-speech ends your turn
MIN_SPEECH_S = 0.35  # shorter blips (a cough, a click) are ignored
MAX_S = 15.0
PARTIAL_EVERY_S = 0.6  # while you talk, re-transcribe what you've said so far this often (live captions)


def stt_model(final: bool) -> str:
    """Final transcripts use the stronger model; live captions the fast one. STT_MODEL in .env overrides."""
    import os
    if os.environ.get("STT_MODEL"):
        return os.environ["STT_MODEL"]
    if llm.provider()[0] == "GEMINI_API_KEY":
        return "gemini-3.5-flash" if final else "gemini-3.5-flash-lite"
    return llm.model()


class SileroVad:
    """Silero VAD v5 (MIT, github.com/snakers4/silero-vad): speech probability for each 32 ms window."""

    def __init__(self):
        import numpy as np
        import onnxruntime as ort
        from pathlib import Path

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = opts.intra_op_num_threads = 1
        self._np = np
        self._session = ort.InferenceSession(str(Path(__file__).parent / "models" / "silero_vad.onnx"), opts,
                                             providers=["CPUExecutionProvider"])
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, 64), dtype=np.float32)
        self._sr = np.array(RATE, dtype=np.int64)

    def __call__(self, frame: bytes) -> float:
        np = self._np
        x = np.frombuffer(frame, dtype=np.int16).astype(np.float32)[None, :] / 32768.0
        x = np.concatenate([self._context, x], axis=1)
        out, self._state = self._session.run(None, {"input": x, "state": self._state, "sr": self._sr})
        self._context = x[:, -64:]
        return float(out[0][0])


class BackupEars:
    def __init__(self, on_event: Callable[[str, str], None], context: Callable[[], str] | None = None):
        self._on_event = on_event
        self._context = context or (lambda: "")
        self._client = llm.client()
        self._buf = bytearray()
        self._pending = bytearray()
        self._talking = False
        self._loud = 0.0
        self._quiet = 0.0
        self._noise = 300.0  # running estimate of the room's background level
        self._tasks: set[asyncio.Task] = set()
        self._frames, self._peak = 0, 0.0
        self._vad = SileroVad()
        self._utterance = 0  # bumps every time you start talking; stale partials are dropped
        self._in_flight = 0  # partial transcriptions running right now (at most 3)
        self._seq = 0  # each partial gets a number; only a newer one may replace the caption
        self._shown = 0
        self._since_partial = 0.0

    def start(self) -> None:
        log.info("Backup STT on (LLM transcription)")

    def feed(self, pcm: bytes) -> None:
        self._pending.extend(pcm)
        while len(self._pending) >= FRAME:
            frame, self._pending = bytes(self._pending[:FRAME]), self._pending[FRAME:]
            self._frame(frame)

    def _frame(self, frame: bytes) -> None:
        p = self._vad(frame)
        self._frames += 1
        self._peak = max(self._peak, p)
        if self._frames % 60 == 0:  # every ~2 s: what the VAD thinks, for debugging
            log.info(f"vad: max speech prob {self._peak:.2f}, talking={self._talking}")
            self._peak = 0.0
        if not self._talking:
            self._buf.extend(frame)
            del self._buf[: max(0, len(self._buf) - FRAME * 16)]  # keep ~500 ms before you start
            self._loud = self._loud + STEP if p > SPEECH_P else 0.0
            if self._loud >= 2 * STEP:  # two speech windows in a row
                self._talking, self._quiet, self._since_partial = True, 0.0, 0.0
                self._utterance += 1
                self._on_event("start", "")
            return
        self._buf.extend(frame)
        self._quiet = 0.0 if p > QUIET_P else self._quiet + STEP
        self._since_partial += STEP
        if self._since_partial >= PARTIAL_EVERY_S and self._in_flight < 3:
            self._since_partial = 0.0
            self._in_flight += 1
            self._seq += 1
            self._spawn(self._transcribe(bytes(self._buf), partial=(self._utterance, self._seq)))
        seconds = len(self._buf) / (RATE * 2)
        if self._quiet >= SILENCE_S or seconds >= MAX_S:
            clip, self._buf = bytes(self._buf), bytearray()
            self._talking, self._loud = False, 0.0
            self._utterance += 1  # any partial still in flight is now stale
            if seconds - self._quiet >= MIN_SPEECH_S:
                self._spawn(self._transcribe(clip[: len(clip) - int(self._quiet * 0.7 * RATE) * 2]))

    def _spawn(self, coro) -> None:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _transcribe(self, pcm: bytes, partial: tuple[int, int] | None = None) -> None:
        out = io.BytesIO()
        with wave.open(out, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes(pcm)
        try:
            r = await self._client.chat.completions.create(model=stt_model(final=partial is None), temperature=0, messages=[{
                "role": "user", "content": [
                    {"type": "text", "text": "A guy is on a phone call with his girlfriend. She just said: "
                                             f"{llm.TAG.sub('', self._context())[:300]!r}. Transcribe HIS English speech "
                                             "in this clip exactly (names too). Reply with only the words spoken, no "
                                             "fillers like 'uh'. If there is no clear speech, reply with nothing."},
                    {"type": "input_audio", "input_audio": {"data": base64.b64encode(out.getvalue()).decode(),
                                                            "format": "wav"}},
                ]}])
            text = (r.choices[0].message.content or "").strip().strip('"')
        except Exception as e:
            if partial is None:
                self._on_event("error", f"Backup speech recognition failed: {e}")
            return
        finally:
            if partial is not None:
                self._in_flight -= 1
        if partial is not None:  # live caption: same utterance, still talking, and newer than what's shown
            utterance, seq = partial
            if text and utterance == self._utterance and self._talking and seq > self._shown:
                self._shown = seq
                self._on_event("partial", text)
            return
        log.info(f"backup STT heard: {text!r}")
        if text and any(ch.isalnum() for ch in text):
            self._on_event("end", text)

    async def close(self) -> None:
        for task in self._tasks:
            task.cancel()
