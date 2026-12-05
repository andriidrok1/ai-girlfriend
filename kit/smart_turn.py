"""End-of-turn detection from the sound of your voice: Pipecat Smart Turn v3.2 (BSD-2,
huggingface.co/pipecat-ai/smart-turn-v3). It hears whether you sound finished or just paused
mid-thought, so a long sentence with pauses isn't cut in two."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort

RATE = 16000
WINDOW = 8 * RATE  # the model looks at the last 8 s


class SmartTurn:
    def __init__(self):
        from transformers import WhisperFeatureExtractor

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 2
        self._session = ort.InferenceSession(str(Path(__file__).parent / "models" / "smart-turn-v3.2-cpu.onnx"),
                                             opts, providers=["CPUExecutionProvider"])
        self._features = WhisperFeatureExtractor(chunk_length=8)

    def done(self, pcm16: bytes) -> float:
        """Probability that the speaker has finished their turn."""
        audio = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
        audio = audio[-WINDOW:]
        audio = np.pad(audio, (WINDOW - len(audio), 0))
        x = self._features(audio, sampling_rate=RATE, return_tensors="np", padding="max_length",
                           max_length=WINDOW, truncation=True, do_normalize=True).input_features.astype(np.float32)
        logit = self._session.run(None, {"input_features": x})[0][0].item()
        return logit if 0.0 <= logit <= 1.0 else float(1 / (1 + np.exp(-logit)))
