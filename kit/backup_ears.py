"""Backup speech to text, used only when Deepgram Flux can't be reached (bad key, outage).

Same interface as `Ears` in stt.py. A tiny energy-based voice detector finds where you start and
stop talking; each finished utterance goes to the LLM provider (Gemini or OpenAI, via the
OpenAI-compatible API) as a WAV clip and comes back as text.

    ("start", "")   you started talking
    ("end", text)   you stopped for SILENCE_S: the transcript
"""

from __future__ import annotations

import array
import asyncio
import base64
import io
import logging
import math
import wave
from collections.abc import Callable

from . import llm

log = logging.getLogger("kit")

RATE = 16000
FRAME = 640  # 20 ms of PCM16
START_RMS = 220  # louder than this (and 3x the room noise) is speech
SILENCE_S = 0.8  # this much quiet ends your turn
MIN_SPEECH_S = 0.35  # shorter blips (a cough, a click) are ignored
MAX_S = 15.0
PARTIAL_EVERY_S = 0.6  # while you talk, re-transcribe what you've said so far this often (live captions)


class BackupEars:
    def __init__(self, on_event: Callable[[str, str], None]):
        self._on_event = on_event
        self._client = llm.client()
        self._buf = bytearray()
        self._pending = bytearray()
        self._talking = False
        self._loud = 0.0
        self._quiet = 0.0
        self._noise = 300.0  # running estimate of the room's background level
        self._tasks: set[asyncio.Task] = set()
        self._frames, self._peak = 0, 0.0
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
        samples = array.array("h", frame)
        rms = math.sqrt(sum(s * s for s in samples) / len(samples)) if samples else 0.0
        self._frames += 1
        self._peak = max(self._peak, rms)
        if self._frames % 100 == 0:  # every 2 s: how loud the mic is, for debugging
            log.info(f"mic level: peak {self._peak:.0f}, noise {self._noise:.0f}, talking={self._talking}")
            self._peak = 0.0
        threshold = max(START_RMS, self._noise * 3)
        loud = rms > threshold
        if not self._talking:
            self._noise = 0.98 * self._noise + 0.02 * rms if not loud else self._noise
            self._buf.extend(frame)
            del self._buf[: max(0, len(self._buf) - FRAME * 15)]  # keep 300 ms before you start
            self._loud = self._loud + 0.02 if loud else 0.0
            if self._loud >= 0.1:
                self._talking, self._quiet, self._since_partial = True, 0.0, 0.0
                self._utterance += 1
                self._on_event("start", "")
            return
        self._buf.extend(frame)
        self._quiet = 0.0 if loud else self._quiet + 0.02
        self._since_partial += 0.02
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
                self._spawn(self._transcribe(clip))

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
            r = await self._client.chat.completions.create(model=llm.model(), temperature=0, messages=[{
                "role": "user", "content": [
                    {"type": "text", "text": "Transcribe this English speech exactly. Reply with only the words "
                                             "spoken. If there is no clear speech, reply with nothing."},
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
