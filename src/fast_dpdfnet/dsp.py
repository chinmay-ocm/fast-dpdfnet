"""Zero-SciPy streaming 8kHz<->16kHz half-band FIR resampler and Vorbis STFT utilities."""

from __future__ import annotations

import numpy as np


def make_vorbis_window(n_fft: int = 320) -> np.ndarray:
    """Construct the exact Vorbis analysis/synthesis window used by DPDFNet."""
    idx = np.arange(n_fft, dtype=np.float32)
    return np.sin(0.5 * np.pi * (np.sin(np.pi * (idx + 0.5) / float(n_fft)) ** 2)).astype(np.float32)


def _design_halfband_taps(num_Side_lobes: int = 8) -> np.ndarray:
    """
    31-tap Kaiser-windowed symmetric half-band lowpass filter (cutoff = 0.5 Nyquist).
    Every even non-center tap is identically zero, making 2x upsampling/downsampling
    ultra-fast in pure NumPy without requiring SciPy at runtime.
    """
    # Odd taps n = -15..+15
    n = np.arange(-2 * num_Side_lobes + 1, 2 * num_Side_lobes, dtype=np.float64)
    sinc = np.sinc(0.5 * n) * 0.5
    win = np.kaiser(len(n), beta=7.85)
    h = (sinc * win).astype(np.float32)
    h /= np.sum(h)
    return h


HALFBAND_31 = _design_halfband_taps(8)
# Odd-branch polyphase weights for 2x interpolation (16 taps, multiplied by 2 for unity gain)
UPSAMPLE_ODD_TAPS = (HALFBAND_31[0::2] * 2.0).astype(np.float32)  # length 16, symmetric


class HalfBand2xResampler:
    """Stateful streaming 8 kHz -> 16 kHz (and 16 kHz -> 8 kHz) half-band FIR resampler."""

    def __init__(self, batch_size: int = 1):
        self.batch_size = batch_size
        self.up_hist = np.zeros((batch_size, 15), dtype=np.float32)
        self.dn_hist = np.zeros((batch_size, 30), dtype=np.float32)

    def reset(self) -> None:
        self.up_hist.fill(0.0)
        self.dn_hist.fill(0.0)

    def upsample_8k_to_16k(self, x8k: np.ndarray) -> np.ndarray:
        """
        Upsample [B, N] 8 kHz float32 PCM -> [B, 2*N] 16 kHz float32 PCM.
        Uses exact polyphase decomposition:
          - Even output samples are delayed input samples (center tap = 1.0)
          - Odd output samples are 16-tap FIR across neighboring samples
        """
        B, N = x8k.shape
        padded = np.concatenate([self.up_hist, x8k], axis=1)  # [B, N + 15]
        self.up_hist = padded[:, -15:].copy()

        # Center tap is at index 15 of HALFBAND_31 -> corresponds to padded[:, 7 : 7 + N]
        even = padded[:, 7 : 7 + N]
        # Strided 16-tap window for odd midpoints
        strides = (padded.strides[0], padded.strides[1], padded.strides[1])
        windows = np.lib.stride_tricks.as_strided(padded, shape=(B, N, 16), strides=strides)
        odd = windows @ UPSAMPLE_ODD_TAPS

        out = np.empty((B, 2 * N), dtype=np.float32)
        out[:, 0::2] = even
        out[:, 1::2] = odd
        return out

    def downsample_16k_to_8k(self, x16k: np.ndarray) -> np.ndarray:
        """Antialiased 2x decimation [B, 2*N] 16 kHz -> [B, N] 8 kHz."""
        B, M = x16k.shape
        N = M // 2
        padded = np.concatenate([self.dn_hist, x16k], axis=1)  # [B, 2*N + 30]
        self.dn_hist = padded[:, -30:].copy()
        strides = (padded.strides[0], 2 * padded.strides[1], padded.strides[1])
        windows = np.lib.stride_tricks.as_strided(padded, shape=(B, N, 31), strides=strides)
        return (windows @ HALFBAND_31).astype(np.float32)
