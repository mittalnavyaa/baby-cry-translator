import numpy as np
import pytest

pytest.importorskip("librosa")

from src.features import SR, N_MELS, segment, log_mel


def test_segment_pads_short_clip():
    y = np.zeros(SR)  # 1 s
    segs = segment(y)
    assert len(segs) == 1
    assert len(segs[0]) == int(SR * 3.0)


def test_log_mel_shape():
    seg = np.random.randn(int(SR * 3.0)).astype(np.float32)
    m = log_mel(seg)
    assert m.shape[0] == N_MELS
