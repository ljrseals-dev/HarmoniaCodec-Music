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

    def codebook_fingerprint(self):
        """Stable SHA-256 over configuration and learned codebook/window tensors."""
        import hashlib
        digest = hashlib.sha256()
        digest.update(json.dumps(self.config_dict(), sort_keys=True,
                                 separators=(",", ":")).encode("utf-8"))
        for name, tensor in sorted(self.state_dict().items()):
            digest.update(name.encode("utf-8"))
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()

    @torch.no_grad()
    def encode_packet(self, audio):
        """Encode audio to a checksummed fixed-width-index packet."""
        import hashlib
        import json
        import struct
        import numpy as np

        indices = self.encode_indices(audio)
        batch, frames = indices[0].shape
        width = max(1, (self.codebook_size - 1).bit_length())
        values = torch.stack(indices, dim=-1).detach().cpu().numpy().astype(np.uint32)
        flat = values.reshape(-1)
        bits = np.unpackbits(np.zeros(0, dtype=np.uint8))  # typed empty array
        packed_bits = np.zeros(flat.size * width, dtype=np.uint8)
        for bit in range(width):
            packed_bits[bit::width] = (flat >> (width - 1 - bit)) & 1
        payload = np.packbits(packed_bits, bitorder="big").tobytes()
        header = {
            "schema": "harmonia-complex-rvq-packet-v1",
            "config": self.config_dict(),
            "batch": int(batch),
            "frames": int(frames),
            "samples": int(audio.shape[-1]),
            "index_width": int(width),
            "codebook_fingerprint": self.codebook_fingerprint(),
            "payload_sha256": hashlib.sha256(payload).hexdigest(),
        }
        encoded_header = json.dumps(header, sort_keys=True,
                                    separators=(",", ":")).encode("utf-8")
        return b"HCRVQ1\\x00" + struct.pack(">I", len(encoded_header)) + encoded_header + payload

    @torch.no_grad()
    def decode_packet(self, packet, device=None):
        """Validate and decode a packet produced by this exact codebook."""
        import hashlib
        import json
        import struct
        import numpy as np

        if not isinstance(packet, (bytes, bytearray)) or len(packet) < 11:
            raise ValueError("packet is truncated or not bytes")
        if packet[:7] != b"HCRVQ1\\x00":
            raise ValueError("invalid packet magic")
        header_len = struct.unpack(">I", packet[7:11])[0]
        if header_len < 2 or 11 + header_len > len(packet):
            raise ValueError("invalid packet header length")
        try:
            header = json.loads(packet[11:11 + header_len].decode("utf-8"))
        except Exception as exc:
            raise ValueError("invalid packet header") from exc
        payload = bytes(packet[11 + header_len:])
        if header.get("schema") != "harmonia-complex-rvq-packet-v1":
            raise ValueError("unsupported packet schema")
        if header.get("config") != self.config_dict():
            raise ValueError("packet configuration mismatch")
        if header.get("codebook_fingerprint") != self.codebook_fingerprint():
            raise ValueError("packet codebook fingerprint mismatch")
        if header.get("payload_sha256") != hashlib.sha256(payload).hexdigest():
            raise ValueError("packet payload checksum mismatch")
        batch, frames = header.get("batch"), header.get("frames")
        samples, width = header.get("samples"), header.get("index_width")
        expected_width = max(1, (self.codebook_size - 1).bit_length())
        if (not all(isinstance(v, int) and v > 0 for v in
                    (batch, frames, samples, width)) or width != expected_width):
            raise ValueError("invalid packet dimensions")
        count = batch * frames * self.stages
        bit_count = count * width
        expected_bytes = (bit_count + 7) // 8
        if len(payload) != expected_bytes:
            raise ValueError("packet payload length mismatch")
        raw = np.unpackbits(np.frombuffer(payload, dtype=np.uint8), bitorder="big")
        raw = raw[:bit_count].reshape(count, width)
        powers = (1 << np.arange(width - 1, -1, -1, dtype=np.uint32))
        values = (raw * powers).sum(axis=1).astype(np.int64)
        if np.any(values >= self.codebook_size):
            raise ValueError("packet contains out-of-range codebook index")
        values = values.reshape(batch, frames, self.stages)
        target = device or self.codebooks[0].weight.device
        indices = [torch.as_tensor(values[:, :, stage], device=target,
                                   dtype=torch.long)
                   for stage in range(self.stages)]
        return self.decode_indices(indices, samples)


def save_complex_rvq_checkpoint(model, path):
    """Save a versioned state-dict checkpoint; never serialize a model object."""
    import torch
    checkpoint = {
        "format_version": ComplexSTFTRVQNN.FORMAT_VERSION,
        "config": model.config_dict(),
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "codebook_fingerprint": model.codebook_fingerprint(),
    }
    torch.save(checkpoint, path)
    return checkpoint


def load_complex_rvq_checkpoint(path, map_location="cpu"):
    """Load only tensor/primitive checkpoint data; no unsafe pickle fallback."""
    import torch
    try:
        checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    except TypeError as exc:
        raise RuntimeError("this PyTorch version lacks safe weights_only loading") from exc
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint root must be a mapping")
    if checkpoint.get("format_version") != ComplexSTFTRVQNN.FORMAT_VERSION:
        raise ValueError("unsupported checkpoint format")
    config = checkpoint.get("config")
    state = checkpoint.get("model_state")
    if not isinstance(config, dict) or not isinstance(state, dict):
        raise ValueError("checkpoint missing config or model_state")
    model = ComplexSTFTRVQNN(**config).to(map_location)
    model.load_state_dict(state, strict=True)
    expected = checkpoint.get("codebook_fingerprint")
    if not isinstance(expected, str) or model.codebook_fingerprint() != expected:
        raise ValueError("checkpoint codebook fingerprint mismatch")
    return model
