"""Audio -> log-mel spectrogram windows."""
import librosa
import numpy as np

SR = 16000
WIN_S = 3.0
N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 128


def load_audio(path, sr=SR):
    """Load mono audio, resample, trim silence, peak-normalize."""
    y, _ = librosa.load(path, sr=sr, mono=True)
    y, _ = librosa.effects.trim(y, top_db=30)
    peak = np.max(np.abs(y)) if len(y) else 0.0
    return y / peak if peak > 0 else y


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


def audio_to_mels(path):
    """Return array of shape (n_windows, N_MELS, frames)."""
    y = load_audio(path)
    return np.stack([log_mel(s) for s in segment(y)])
