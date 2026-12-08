"""Unit tests for the pure-NumPy DSP helpers in fast_dpdfnet.dsp."""

import numpy as np
import pytest

from fast_dpdfnet.dsp import HALFBAND_31, UPSAMPLE_ODD_TAPS, HalfBand2xResampler, make_vorbis_window


def test_vorbis_window_is_symmetric_and_bounded():
    window = make_vorbis_window()
    assert window.dtype == np.float32
    assert len(window) == 320
    assert np.allclose(window, window[::-1], atol=1e-6)
    assert window.min() > 0.0
    assert window.max() == pytest.approx(1.0, abs=1e-5)


def test_halfband_taps_sum_to_one_and_vanish_on_even_offsets():
    assert len(HALFBAND_31) == 31
    assert HALFBAND_31.sum() == pytest.approx(1.0, abs=1e-6)
    assert HALFBAND_31[15] == pytest.approx(0.5, abs=1e-3)
    assert np.allclose(HALFBAND_31, HALFBAND_31[::-1], atol=1e-7)
    # Even offsets from the center are the zeros that make the polyphase split fast.
    assert np.allclose(HALFBAND_31[1:15:2], 0.0, atol=1e-6)
    assert np.allclose(HALFBAND_31[17::2], 0.0, atol=1e-6)
    assert len(UPSAMPLE_ODD_TAPS) == 16
    assert UPSAMPLE_ODD_TAPS.sum() == pytest.approx(1.0, abs=1e-3)


def test_upsample_is_chunk_invariant_and_preserves_dc():
    signal = np.random.default_rng(0).normal(size=(2, 100)).astype(np.float32)
    whole = HalfBand2xResampler(batch_size=2).upsample_8k_to_16k(signal)

    streamed = HalfBand2xResampler(batch_size=2)
    parts = np.concatenate(
        [streamed.upsample_8k_to_16k(signal[:, :37]), streamed.upsample_8k_to_16k(signal[:, 37:])],
        axis=1,
    )
    assert whole.shape == (2, 200)
    assert np.allclose(parts, whole, atol=1e-6)

    constant = np.full((1, 64), 0.5, dtype=np.float32)
    upsampled = HalfBand2xResampler().upsample_8k_to_16k(constant)
    assert upsampled[0, 20:44].mean() == pytest.approx(0.5, abs=0.01)


def test_downsample_halves_and_preserves_dc():
    constant = np.full((1, 128), 0.5, dtype=np.float32)
    downsampled = HalfBand2xResampler().downsample_16k_to_8k(constant)
    assert downsampled.shape == (1, 64)
    assert downsampled[0, 10:54].mean() == pytest.approx(0.5, abs=0.01)


def test_reset_restores_fresh_state():
    signal = np.random.default_rng(1).normal(size=(1, 80)).astype(np.float32)
    resampler = HalfBand2xResampler()
    first = resampler.upsample_8k_to_16k(signal)
    resampler.reset()
    assert np.allclose(resampler.upsample_8k_to_16k(signal), first)
