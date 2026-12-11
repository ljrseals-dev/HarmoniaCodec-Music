"""Opt-in complex-STFT reference path for Phase Coherence 2.1.

This is an analysis/reference representation, not a compressed bitstream:
complex coefficients are retained as complex64 values. The existing RVQ path
is deliberately untouched and remains the default codec path.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.signal import istft, stft


@dataclass(frozen=True)
class ComplexSpectrumConfig:
    sample_rate: int = 24000
    n_fft: int = 1024
    hop_length: int = 256

    def validate(self) -> None:
        if self.sample_rate <= 0 or self.n_fft < 8:
            raise ValueError("sample_rate must be positive and n_fft >= 8")
        if self.hop_length <= 0 or self.hop_length > self.n_fft:
            raise ValueError("hop_length must be in [1, n_fft]")


class ComplexSpectrumCodec:
    """Preserve real and imaginary STFT components through an opt-in path."""

    SCHEMA = "harmonia-complex-spectrum-v1"

    def __init__(self, config: ComplexSpectrumConfig | None = None):
        self.config = config or ComplexSpectrumConfig()
        self.config.validate()

    def encode(self, audio: np.ndarray) -> dict[str, Any]:
        x = np.asarray(audio, dtype=np.float32)
        if x.ndim != 1:
            raise ValueError("complex-spectrum reference path accepts mono 1-D audio")
        if x.size == 0 or not np.isfinite(x).all():
            raise ValueError("audio must be non-empty and finite")
        c = self.config
        _, _, spectrum = stft(
            x, fs=c.sample_rate, window="hann", nperseg=c.n_fft,
            noverlap=c.n_fft - c.hop_length, nfft=c.n_fft,
            boundary="zeros", padded=True, return_onesided=True,
        )
        # Store explicit float32 real/imaginary planes. This makes phase
        # preservation inspectable and avoids silently converting to magnitude.
        values = np.stack((spectrum.real, spectrum.imag), axis=-1).astype(np.float32)
        return {
            "schema": self.SCHEMA,
            "sample_rate": c.sample_rate,
            "n_fft": c.n_fft,
            "hop_length": c.hop_length,
            "original_samples": int(x.size),
            "spectrum_ri": values,
        }

    def decode(self, encoded: dict[str, Any]) -> np.ndarray:
        if encoded.get("schema") != self.SCHEMA:
            raise ValueError("unsupported complex-spectrum schema")
        c = ComplexSpectrumConfig(
            sample_rate=int(encoded["sample_rate"]),
            n_fft=int(encoded["n_fft"]),
            hop_length=int(encoded["hop_length"]),
        )
        c.validate()
        if c != self.config:
            raise ValueError("encoded spectrum configuration does not match decoder")
        values = np.asarray(encoded["spectrum_ri"], dtype=np.float32)
        if values.ndim != 3 or values.shape[-1] != 2 or not np.isfinite(values).all():
            raise ValueError("spectrum_ri must be finite [frequency, frames, 2]")
        spectrum = values[..., 0] + 1j * values[..., 1]
        _, audio = istft(
            spectrum, fs=c.sample_rate, window="hann", nperseg=c.n_fft,
            noverlap=c.n_fft - c.hop_length, nfft=c.n_fft,
            input_onesided=True, boundary=True,
        )
        n = int(encoded["original_samples"])
        if n <= 0:
            raise ValueError("original_samples must be positive")
        if audio.size < n:
            audio = np.pad(audio, (0, n - audio.size))
        return np.asarray(audio[:n], dtype=np.float32)


def complex_spectral_metrics(reference: np.ndarray, reconstruction: np.ndarray,
                             config: ComplexSpectrumConfig | None = None) -> dict[str, float]:
    """Return reproducible complex-domain metrics for equal-length mono signals."""
    c = config or ComplexSpectrumConfig()
    c.validate()
    x = np.asarray(reference, dtype=np.float32)
    y = np.asarray(reconstruction, dtype=np.float32)
    if x.ndim != 1 or y.ndim != 1 or x.size == 0 or x.shape != y.shape:
        raise ValueError("reference and reconstruction must be equal-length mono arrays")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("signals must be finite")

    def spec(z):
        _, _, s = stft(z, fs=c.sample_rate, window="hann", nperseg=c.n_fft,
                       noverlap=c.n_fft-c.hop_length, nfft=c.n_fft,
                       boundary="zeros", padded=True)
        return s

    sx, sy = spec(x), spec(y)
    diff = sx - sy
    denom = np.linalg.norm(sx) + 1e-12
    weights = np.abs(sx)
    phase_cos = np.real(sx * np.conj(sy)) / (np.abs(sx) * np.abs(sy) + 1e-12)
    phase_coherence = float((phase_cos * weights).sum() / (weights.sum() + 1e-12))
    return {
        "waveform_mse": float(np.mean((x-y)**2)),
        "spectral_convergence": float(np.linalg.norm(diff) / denom),
        "complex_l1": float(np.mean(np.abs(diff))),
        "phase_coherence": phase_coherence,
    }
