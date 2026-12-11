"""Learned complex-STFT residual vector quantizer (research path).

This module is intentionally separate from the NumPy k-means reference codec.
It is differentiable, uses explicit real/imaginary spectral coordinates, and
does not alter Harmonia's default RVQ path.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ComplexSTFTRVQNN(nn.Module):
    """Gradient-trained residual VQ over complex STFT frames.

    Input/output audio shape is (batch, samples). Codebooks are learned with
    codebook + commitment losses; straight-through estimates carry gradients
    to the analysis signal. Packets/entropy coding are deliberately out of
    scope for this training milestone.
    """

    FORMAT_VERSION = 1

    def __init__(self, sample_rate=24000, n_fft=512, hop_length=128,
                 codebook_size=256, stages=4, beta=0.25):
        super().__init__()
        if sample_rate <= 0 or n_fft < 8 or not 0 < hop_length <= n_fft:
            raise ValueError("invalid sample rate or STFT dimensions")
        if codebook_size < 2 or stages < 1 or beta < 0:
            raise ValueError("invalid quantizer configuration")
        self.sample_rate = int(sample_rate)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.codebook_size = int(codebook_size)
        self.stages = int(stages)
        self.beta = float(beta)
        dim = 2 * (self.n_fft // 2 + 1)
        self.codebooks = nn.ModuleList([
            nn.Embedding(self.codebook_size, dim) for _ in range(self.stages)
        ])
        for book in self.codebooks:
            nn.init.uniform_(book.weight, -0.02, 0.02)
        self.register_buffer("window", torch.hann_window(self.n_fft), persistent=True)

    def config_dict(self):
        return {
            "sample_rate": self.sample_rate, "n_fft": self.n_fft,
            "hop_length": self.hop_length, "codebook_size": self.codebook_size,
            "stages": self.stages, "beta": self.beta,
        }

    def _analysis(self, audio):
        if audio.ndim != 2:
            raise ValueError("audio must have shape (batch, samples)")
        if audio.shape[-1] < self.n_fft:
            raise ValueError("audio must contain at least n_fft samples")
        spec = torch.stft(
            audio, n_fft=self.n_fft, hop_length=self.hop_length,
            win_length=self.n_fft, window=self.window.to(audio.device),
            center=True, return_complex=True,
        )
        frames = torch.cat((spec.real.transpose(1, 2),
                            spec.imag.transpose(1, 2)), dim=-1)
        return spec, frames

    def forward(self, audio):
        spec, frames = self._analysis(audio)
        residual = frames
        quantized = torch.zeros_like(frames)
        codebook_loss = audio.new_zeros(())
        commitment_loss = audio.new_zeros(())
        all_indices = []
        for book in self.codebooks:
            flat = residual.reshape(-1, residual.shape[-1])
            weight = book.weight
            distances = (flat.square().sum(1, keepdim=True)
                         + weight.square().sum(1).unsqueeze(0)
                         - 2.0 * flat @ weight.t())
            indices = distances.argmin(dim=1).view(residual.shape[:-1])
            q = book(indices)
            codebook_loss = codebook_loss + F.mse_loss(q, residual.detach())
            commitment_loss = commitment_loss + F.mse_loss(q.detach(), residual)
            q_st = residual + (q - residual).detach()
            quantized = quantized + q_st
            residual = residual - q.detach()
            all_indices.append(indices)
        codebook_loss = codebook_loss / self.stages
        commitment_loss = commitment_loss / self.stages

        bins = self.n_fft // 2 + 1
        real = quantized[..., :bins].transpose(1, 2)
        imag = quantized[..., bins:].transpose(1, 2)
        quantized_spec = torch.complex(real, imag)
        recon = torch.istft(
            quantized_spec, n_fft=self.n_fft, hop_length=self.hop_length,
            win_length=self.n_fft, window=self.window.to(audio.device),
            center=True, length=audio.shape[-1],
        )
        target_mag = spec.abs()
        recon_spec, _ = self._analysis(recon)
        recon_mag = recon_spec.abs()
        complex_l1 = (spec - quantized_spec).abs().mean()
        magnitude_l1 = F.l1_loss(recon_mag, target_mag)
        waveform_l1 = F.l1_loss(recon, audio)
        total = (waveform_l1 + 0.5 * complex_l1 + 0.25 * magnitude_l1
                 + codebook_loss + self.beta * commitment_loss)
        return {
            "audio": recon,
            "indices": all_indices,
            "loss": total,
            "waveform_l1": waveform_l1,
            "complex_l1": complex_l1,
            "magnitude_l1": magnitude_l1,
            "codebook_loss": codebook_loss,
            "commitment_loss": commitment_loss,
        }

    @torch.no_grad()
    def encode_indices(self, audio):
        was_training = self.training
        self.eval()
        try:
            return self.forward(audio)["indices"]
        finally:
            self.train(was_training)

    @torch.no_grad()
    def decode_indices(self, indices, length):
        if len(indices) != self.stages:
            raise ValueError("index stage count mismatch")
        if not indices or indices[0].ndim != 2:
            raise ValueError("indices must be a non-empty list of (batch, frames)")
        vectors = None
        for book, idx in zip(self.codebooks, indices):
            if idx.ndim != 2 or torch.any(idx < 0) or torch.any(idx >= self.codebook_size):
                raise ValueError("invalid codebook indices")
            q = book(idx.long())
            vectors = q if vectors is None else vectors + q
        bins = self.n_fft // 2 + 1
        spectrum = torch.complex(
            vectors[..., :bins].transpose(1, 2),
            vectors[..., bins:].transpose(1, 2),
        )
        return torch.istft(
            spectrum, n_fft=self.n_fft, hop_length=self.hop_length,
            win_length=self.n_fft, window=self.window.to(vectors.device),
            center=True, length=int(length),
        )
