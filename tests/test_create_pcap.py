"""Unit tests for synthetic LAMBDA PCAP generation in tests/tools/create_pcap.py."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "tools"))
import create_pcap  # noqa: E402


def test_filterbank_data_preserves_unit_amplitude_for_nonzero_tone_phase():
    n_channels = 1
    n_receivers = 2
    n_samples = 64
    sampling_rate_hz = 1e6
    tone_freq = [125e3]
    tone_phase = 1.5

    data = create_pcap.filterbank_data(
        n_channels=n_channels,
        n_receivers=n_receivers,
        n_samples=n_samples,
        sampling_rate_hz=sampling_rate_hz,
        noise_sigma=0.0,
        tone_freq=tone_freq,
        tone_amp=[1.0],
        tone_phase=tone_phase,
    )

    assert data.shape == (n_channels, n_receivers, n_samples)
    np.testing.assert_allclose(np.abs(data), 1.0, atol=1e-6)
    expected = np.exp(
        2j * np.pi * tone_freq[0] * (np.arange(n_samples) / sampling_rate_hz)
        + 1j * tone_phase
    )
    np.testing.assert_allclose(data[0, 0], expected, atol=1e-6)
