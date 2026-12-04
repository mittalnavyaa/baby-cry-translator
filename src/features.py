"""Audio -> log-mel spectrogram windows."""
import librosa
import numpy as np

# Donate-a-Cry clips are 8 kHz mono. All audio (training and live phone
# recordings) is resampled to 8 kHz so the model always sees the same band.
SR = 8000
WIN_S = 3.0
N_FFT = 512        # 64 ms window at 8 kHz
HOP_LENGTH = 128   # 16 ms hop -> ~188 frames per 3 s window
N_MELS = 64        # 128 bands over a 4 kHz range leaves empty filters


def prepare(y):
    """Trim leading/trailing silence and peak-normalize a mono signal at SR."""
    y, _ = librosa.effects.trim(np.asarray(y, dtype=np.float32), top_db=30)
    peak = np.max(np.abs(y)) if len(y) else 0.0
    return y / peak if peak > 0 else y


def load_audio(path, sr=SR):
    """Load mono audio, resample, trim silence, peak-normalize."""
    y, _ = librosa.load(path, sr=sr, mono=True)
    return prepare(y)


def segment(y, sr=SR, win_s=WIN_S, overlap=0.5):
    """Split audio into fixed-length windows (zero-pads short clips)."""
    win = int(sr * win_s)
    hop = max(1, int(win * (1 - overlap)))
    if len(y) < win:
        y = np.pad(y, (0, win - len(y)))
    return [y[s:s + win] for s in range(0, len(y) - win + 1, hop)]


def log_mel(seg, sr=SR):
    m = librosa.feature.melspectrogram(
        y=seg, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    )
    return librosa.power_to_db(m, ref=np.max).astype(np.float32)


def signal_to_mels(y):
    """Prepared signal at SR -> array of shape (n_windows, N_MELS, frames)."""
    return np.stack([log_mel(s) for s in segment(y)])


def audio_to_mels(path):
    """Audio file -> array of shape (n_windows, N_MELS, frames)."""
    return signal_to_mels(load_audio(path))
