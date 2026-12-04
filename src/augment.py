"""Training-time augmentation on log-mel windows (torch tensors, shape (1, n_mels, frames)).

With only 8 burp and 16 pain clips, the rare classes are seen many times per
epoch; random changes stop the CNN from memorising those exact clips.
"""
import torch


class SpecAugment:
    """Random time shift, frequency/time masking and light noise."""

    def __init__(self, freq_masks=2, max_freq=8, time_masks=2, max_time=20,
                 max_shift=30, noise_db=1.0, p=0.8):
        self.freq_masks, self.max_freq = freq_masks, max_freq
        self.time_masks, self.max_time = time_masks, max_time
        self.max_shift, self.noise_db, self.p = max_shift, noise_db, p

    def __call__(self, x):
        if torch.rand(1).item() > self.p:
            return x
        x = x.clone()
        _, n_mels, frames = x.shape
        fill = x.mean()

        shift = int(torch.randint(-self.max_shift, self.max_shift + 1, (1,)))
        x = torch.roll(x, shifts=shift, dims=2)

        for _ in range(self.freq_masks):
            w = int(torch.randint(0, self.max_freq + 1, (1,)))
            f0 = int(torch.randint(0, max(1, n_mels - w), (1,)))
            x[:, f0:f0 + w, :] = fill
        for _ in range(self.time_masks):
            w = int(torch.randint(0, self.max_time + 1, (1,)))
            t0 = int(torch.randint(0, max(1, frames - w), (1,)))
            x[:, :, t0:t0 + w] = fill

        if self.noise_db > 0:
            x = x + torch.randn_like(x) * self.noise_db
        return x
