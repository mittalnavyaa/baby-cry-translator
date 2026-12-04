"""Turn an uploaded recording into a fingerprint and probabilities.

The raw audio only ever exists in memory here; nothing in this module writes it
to disk.
"""
import io
import os
from pathlib import Path

import numpy as np

from src.features import SR, prepare, signal_to_mels
from src.models import CLASSES, Embedder
from src.retrain import DEFAULT_REGISTRY, head_probs, load_current_head

EMBEDDER_CKPT = Path(os.environ.get("CRY_EMBEDDER_CKPT", "models/cnn.pt"))
REGISTRY = Path(os.environ.get("CRY_REGISTRY", DEFAULT_REGISTRY))
MIN_SECONDS = 1.0


class AudioError(ValueError):
    """The upload couldn't be decoded or holds too little sound."""


def decode_upload(data: bytes) -> np.ndarray:
    """Any format ffmpeg reads (webm/opus from browsers, m4a, wav...) -> mono float at SR."""
    from pydub import AudioSegment  # needs ffmpeg on PATH

    try:
        seg = AudioSegment.from_file(io.BytesIO(data))
    except Exception as exc:  # pydub raises several types for bad input
        raise AudioError("Could not read the recording.") from exc
    seg = seg.set_channels(1).set_frame_rate(SR)
    y = np.array(seg.get_array_of_samples(), dtype=np.float32)
    y /= float(1 << (8 * seg.sample_width - 1))
    y = prepare(y)
    if len(y) < MIN_SECONDS * SR:
        raise AudioError("Recording too short or too quiet. Try 5-10 seconds close to the baby.")
    return y


class Predictor:
    """Frozen embedder + the currently published head (hot-reloaded on publish)."""

    def __init__(self, checkpoint=EMBEDDER_CKPT, registry=REGISTRY):
        self.embedder = Embedder(checkpoint)
        self.registry = Path(registry)
        self._registry_mtime = None
        self.head, self.entry = None, None
        self._maybe_reload()

    @property
    def embedder_version(self):
        return self.embedder.version

    @property
    def model_version(self):
        return self.entry["model_version"] if self.entry else "none"

    def _maybe_reload(self):
        mtime = self.registry.stat().st_mtime if self.registry.exists() else None
        if mtime != self._registry_mtime:
            self.head, self.entry = load_current_head(self.registry)
            self._registry_mtime = mtime
        if self.head is None:
            raise RuntimeError("No published model yet. Run `python -m src.retrain run` first.")
        if self.entry["embedder_version"] != self.embedder_version:
            raise RuntimeError("Published head was trained for a different embedder version.")

    def predict(self, y: np.ndarray):
        """Prepared signal -> (fingerprint, {class: probability})."""
        self._maybe_reload()
        embedding = self.embedder.embed_windows(signal_to_mels(y))
        probs = head_probs(self.head, embedding[None, :])[0]
        return embedding, {c: round(float(p), 4) for c, p in zip(CLASSES, probs)}
