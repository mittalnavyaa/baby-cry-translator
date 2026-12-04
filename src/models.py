"""Models: a frozen audio *embedder* plus a small, quickly retrained *head*.

    cry audio -> log-mel windows -> embedder (frozen CNN) -> 256-d fingerprint
                                                          -> head -> probabilities

Why the split:
  * Feedback is stored as fingerprints (embeddings), never as audio.
  * Fingerprints only make sense for the embedder that produced them, so the
    embedder is versioned (EMBEDDER_VERSION) and stays frozen. Retraining only
    touches the head, which takes seconds on a CPU.
  * Every CNN training run produces a new embedder version (stored in the
    checkpoint). Feedback from another version is ignored by retraining (see
    src/retrain.py) instead of silently breaking it, so train the CNN once
    before launch and afterwards only retrain the head.
"""
import torch
import torch.nn as nn

CLASSES = ["hungry", "tired", "pain", "burp"]
EMBED_DIM = 256
EMBEDDER_VERSION = "baseline-cnn-untrained"  # real versions come from checkpoints
N_MELS = 64  # must match src.features.N_MELS


def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class BaselineCNN(nn.Module):
    """Small CNN on (1, n_mels, frames) log-mel inputs.

    Train it end to end once (src/train.py). After that its trunk is frozen and
    used as the embedder; `embed()` returns the 256-d fingerprint.
    """

    def __init__(self, n_classes=len(CLASSES), n_mels=N_MELS, dropout=0.3):
        super().__init__()
        # Per-mel-band normalisation stats from the training set. Kept inside the
        # model so the API, the embedder and ONNX export all apply them identically.
        self.register_buffer("norm_mean", torch.zeros(1, 1, n_mels, 1))
        self.register_buffer("norm_std", torch.ones(1, 1, n_mels, 1))
        self.features = nn.Sequential(
            conv_block(1, 32), conv_block(32, 64),
            conv_block(64, 128), conv_block(128, EMBED_DIM),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(EMBED_DIM, n_classes))

    def set_normalization(self, mean, std):
        """mean, std: per-mel-band arrays of length n_mels."""
        self.norm_mean.copy_(torch.as_tensor(mean, dtype=torch.float32).view_as(self.norm_mean))
        self.norm_std.copy_(torch.as_tensor(std, dtype=torch.float32).clamp_min(1e-3).view_as(self.norm_std))

    def embed(self, x):
        """(batch, 1, n_mels, frames) raw log-mel -> (batch, EMBED_DIM)."""
        x = (x - self.norm_mean) / self.norm_std
        return self.pool(self.features(x)).flatten(1)

    def forward(self, x):
        return self.head(self.embed(x))


class Embedder:
    """Frozen trunk used at inference and for building training fingerprints."""

    def __init__(self, checkpoint_path, device="cpu"):
        self.device = device
        self.model = BaselineCNN()
        ckpt = torch.load(checkpoint_path, map_location=device)
        self.model.load_state_dict(ckpt["model"])
        self.version = ckpt["embedder_version"]
        self.model.eval().to(device)
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def embed_windows(self, mels):
        """mels: numpy array (n_windows, n_mels, frames) -> one clip fingerprint (EMBED_DIM,).

        Window fingerprints are averaged, so a clip of any length gives one vector.
        """
        x = torch.from_numpy(mels).float().unsqueeze(1).to(self.device)
        return self.model.embed(x).mean(0).cpu().numpy()
