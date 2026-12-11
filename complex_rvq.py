"""Trainable residual vector quantization for complex STFT frames.

This module is a research codec path: codebooks are trained from authorized
audio, both real and imaginary STFT planes are quantized jointly, and packets
carry token indices rather than uncompressed coefficients.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import struct
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.signal import istft

from complex_spectrum import ComplexSpectrumCodec, ComplexSpectrumConfig, complex_spectral_metrics


@dataclass(frozen=True)
class ComplexRVQConfig:
    sample_rate: int = 24000
    n_fft: int = 512
    hop_length: int = 128
    codebook_size: int = 256
    stages: int = 4
    iterations: int = 30
    seed: int = 0

    def validate(self) -> None:
        if self.sample_rate <= 0 or self.n_fft < 8:
            raise ValueError("invalid sample rate or FFT size")
        if not 0 < self.hop_length <= self.n_fft:
            raise ValueError("hop_length must be in [1, n_fft]")
        if not 2 <= self.codebook_size <= 65536:
            raise ValueError("codebook_size must be in [2, 65536]")
        if self.stages < 1 or self.iterations < 1:
            raise ValueError("stages and iterations must be positive")


def _kmeans(data: np.ndarray, k: int, iterations: int, seed: int) -> np.ndarray:
    """Deterministic Lloyd k-means with farthest-point empty-cluster repair."""
    x = np.asarray(data, dtype=np.float32)
    if x.ndim != 2 or len(x) < k:
        raise ValueError(f"training needs at least {k} frames; got {len(x)}")
    rng = np.random.default_rng(seed)
    centers = x[rng.choice(len(x), size=k, replace=False)].copy()
    for _ in range(iterations):
        # Squared Euclidean distance, computed without a 3-D broadcast.
        d = (x*x).sum(1, keepdims=True) + (centers*centers).sum(1)[None, :] - 2*x@centers.T
        labels = np.argmin(d, axis=1)
        new = np.empty_like(centers)
        nearest = d[np.arange(len(x)), labels]
        for j in range(k):
            members = x[labels == j]
            if len(members):
                new[j] = members.mean(0)
            else:
                new[j] = x[int(np.argmax(nearest))]
        if np.allclose(new, centers, rtol=1e-5, atol=1e-6):
            centers = new
            break
        centers = new
    return centers.astype(np.float32)


class ComplexRVQCodec:
    """Multi-stage residual VQ over joint (real, imaginary) STFT frame vectors."""

    SCHEMA = "harmonia-complex-rvq-v1"

    def __init__(self, config: ComplexRVQConfig | None = None):
        self.config = config or ComplexRVQConfig()
        self.config.validate()
        self.codebooks: list[np.ndarray] = []

    @property
    def trained(self) -> bool:
        return len(self.codebooks) == self.config.stages

    def _transform(self) -> ComplexSpectrumCodec:
        return ComplexSpectrumCodec(ComplexSpectrumConfig(
            self.config.sample_rate, self.config.n_fft, self.config.hop_length))

    def _frames(self, audio: np.ndarray) -> tuple[np.ndarray, int]:
        packet = self._transform().encode(audio)
        ri = packet["spectrum_ri"]
        # One vector per time frame, with real and imaginary bins interleaved.
        vectors = ri.transpose(1, 0, 2).reshape(ri.shape[1], -1)
        return vectors.astype(np.float32), int(packet["original_samples"])

    def fit(self, recordings: Iterable[np.ndarray]) -> dict[str, float]:
        vectors = []
        for audio in recordings:
            frame_vectors, _ = self._frames(np.asarray(audio, dtype=np.float32))
            vectors.append(frame_vectors)
        if not vectors:
            raise ValueError("at least one authorized training recording is required")
        residual = np.concatenate(vectors, axis=0)
        if len(residual) < self.config.codebook_size:
            raise ValueError("not enough STFT frames to initialize codebook")
        self.codebooks = []
        for stage in range(self.config.stages):
            cb = _kmeans(residual, self.config.codebook_size,
                         self.config.iterations, self.config.seed + stage)
            d = (residual*residual).sum(1, keepdims=True) + (cb*cb).sum(1)[None, :] - 2*residual@cb.T
            indices = np.argmin(d, axis=1)
            quantized = cb[indices]
            self.codebooks.append(cb)
            residual = residual - quantized
        return {
            "training_frames": float(sum(len(v) for v in vectors)),
            "stages": float(self.config.stages),
            "codebook_size": float(self.config.codebook_size),
            "final_residual_rms": float(np.sqrt(np.mean(residual**2))),
        }

    def _fingerprint(self) -> str:
        if not self.trained:
            raise RuntimeError("complex RVQ codebooks are not trained or loaded")
        h = hashlib.sha256()
        h.update(json.dumps(self.config.__dict__, sort_keys=True).encode())
        for cb in self.codebooks:
            h.update(np.ascontiguousarray(cb, dtype="<f4").tobytes())
        return h.hexdigest()

    def encode(self, audio: np.ndarray) -> dict:
        if not self.trained:
            raise RuntimeError("train or load complex RVQ codebooks before encoding")
        frames, n_samples = self._frames(np.asarray(audio, dtype=np.float32))
        residual = frames.copy()
        tokens = []
        for cb in self.codebooks:
            d = (residual*residual).sum(1, keepdims=True) + (cb*cb).sum(1)[None, :] - 2*residual@cb.T
            idx = np.argmin(d, axis=1)
            tokens.append(idx.astype(np.uint8 if len(cb) <= 256 else np.uint16))
            residual -= cb[idx]
        return {
            "schema": self.SCHEMA,
            "fingerprint": self._fingerprint(),
            "sample_rate": self.config.sample_rate,
            "n_fft": self.config.n_fft,
            "hop_length": self.config.hop_length,
            "original_samples": n_samples,
            "tokens": tokens,
            "frames": int(frames.shape[0]),
        }

    def decode(self, packet: dict) -> np.ndarray:
        if packet.get("schema") != self.SCHEMA:
            raise ValueError("unsupported complex RVQ packet schema")
        if not self.trained or packet.get("fingerprint") != self._fingerprint():
            raise ValueError("packet codebook fingerprint does not match loaded model")
        if (packet.get("sample_rate"), packet.get("n_fft"), packet.get("hop_length")) != (
            self.config.sample_rate, self.config.n_fft, self.config.hop_length
        ):
            raise ValueError("packet STFT configuration mismatch")
        tokens = packet.get("tokens")
        if not isinstance(tokens, list) or len(tokens) != self.config.stages:
            raise ValueError("packet stage count mismatch")
        frames = int(packet.get("frames", 0))
        if frames <= 0 or any(np.asarray(t).shape != (frames,) for t in tokens):
            raise ValueError("invalid token frame dimensions")
        dim = (self.config.n_fft // 2 + 1) * 2
        vectors = np.zeros((frames, dim), dtype=np.float32)
        for token, cb in zip(tokens, self.codebooks):
            idx = np.asarray(token, dtype=np.int64)
            if np.any(idx < 0) or np.any(idx >= len(cb)):
                raise ValueError("token index outside codebook")
            vectors += cb[idx]
        ri = vectors.reshape(frames, self.config.n_fft // 2 + 1, 2).transpose(1, 0, 2)
        spectrum = ri[..., 0] + 1j * ri[..., 1]
        _, audio = istft(
            spectrum, fs=self.config.sample_rate, window="hann",
            nperseg=self.config.n_fft, noverlap=self.config.n_fft-self.config.hop_length,
            nfft=self.config.n_fft, input_onesided=True, boundary=True,
        )
        n = int(packet.get("original_samples", 0))
        if n <= 0:
            raise ValueError("invalid original sample count")
        if len(audio) < n:
            audio = np.pad(audio, (0, n-len(audio)))
        return np.asarray(audio[:n], dtype=np.float32)

    def serialize(self, packet: dict) -> bytes:
        """Serialize a packet with fixed-width packed token indices and integrity hash."""
        if packet.get("schema") != self.SCHEMA or packet.get("fingerprint") != self._fingerprint():
            raise ValueError("packet does not belong to this trained codebook")
        frames = int(packet["frames"])
        bits = int(np.ceil(np.log2(self.config.codebook_size)))
        token_matrix = np.stack([np.asarray(t, dtype=np.uint32)
                                 for t in packet["tokens"]], axis=0)
        if token_matrix.shape != (self.config.stages, frames):
            raise ValueError("invalid token matrix shape")
        if np.any(token_matrix >= self.config.codebook_size):
            raise ValueError("token index outside codebook")
        shifts = np.arange(bits - 1, -1, -1, dtype=np.uint32)
        bit_matrix = ((token_matrix[..., None] >> shifts) & 1).astype(np.uint8)
        payload = np.packbits(bit_matrix.reshape(-1), bitorder="big").tobytes()
        header = {
            "schema": self.SCHEMA,
            "fingerprint": packet["fingerprint"],
            "sample_rate": self.config.sample_rate,
            "n_fft": self.config.n_fft,
            "hop_length": self.config.hop_length,
            "original_samples": int(packet["original_samples"]),
            "frames": frames,
            "stages": self.config.stages,
            "codebook_size": self.config.codebook_size,
            "index_bits": bits,
            "payload_sha256": hashlib.sha256(payload).hexdigest(),
        }
        encoded_header = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
        return struct.pack("<4sI", b"HCRV", len(encoded_header)) + encoded_header + payload

    def deserialize(self, blob: bytes) -> dict:
        if len(blob) < 8:
            raise ValueError("truncated complex RVQ packet")
        magic, header_len = struct.unpack("<4sI", blob[:8])
        if magic != b"HCRV" or header_len <= 0 or 8 + header_len > len(blob):
            raise ValueError("invalid complex RVQ packet header")
        try:
            header = json.loads(blob[8:8 + header_len].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("invalid complex RVQ packet metadata") from exc
        payload = blob[8 + header_len:]
        if hashlib.sha256(payload).hexdigest() != header.get("payload_sha256"):
            raise ValueError("complex RVQ payload checksum mismatch")
        if header.get("schema") != self.SCHEMA:
            raise ValueError("unsupported complex RVQ packet schema")
        if header.get("fingerprint") != self._fingerprint():
            raise ValueError("packet codebook fingerprint does not match loaded model")
        if (header.get("sample_rate"), header.get("n_fft"), header.get("hop_length"),
            header.get("stages"), header.get("codebook_size")) != (
            self.config.sample_rate, self.config.n_fft, self.config.hop_length,
            self.config.stages, self.config.codebook_size
        ):
            raise ValueError("packet configuration mismatch")
        frames = int(header["frames"])
        bits = int(header["index_bits"])
        expected_bits = frames * self.config.stages * int(np.ceil(np.log2(self.config.codebook_size)))
        if frames <= 0 or bits != int(np.ceil(np.log2(self.config.codebook_size))):
            raise ValueError("invalid token bit dimensions")
        if len(payload) != (expected_bits + 7) // 8:
            raise ValueError("invalid complex RVQ payload length")
        unpacked = np.unpackbits(np.frombuffer(payload, dtype=np.uint8), bitorder="big")[:expected_bits]
        bit_groups = unpacked.reshape(self.config.stages, frames, bits).astype(np.uint32)
        shifts = np.arange(bits - 1, -1, -1, dtype=np.uint32)
        tokens = (bit_groups << shifts).sum(axis=-1)
        if np.any(tokens >= self.config.codebook_size):
            raise ValueError("decoded token index outside codebook")
        dtype = np.uint8 if self.config.codebook_size <= 256 else np.uint16
        return {
            "schema": self.SCHEMA,
            "fingerprint": header["fingerprint"],
            "sample_rate": header["sample_rate"],
            "n_fft": header["n_fft"],
            "hop_length": header["hop_length"],
            "original_samples": header["original_samples"],
            "frames": frames,
            "tokens": [row.astype(dtype) for row in tokens],
        }

    def bitrate(self, packet: dict) -> dict[str, float]:
        """Report token payload rate and an explicit uncompressed header estimate."""
        frames = int(packet["frames"])
        duration = int(packet["original_samples"]) / self.config.sample_rate
        bits_per_index = int(np.ceil(np.log2(self.config.codebook_size)))
        payload_bits = frames * self.config.stages * bits_per_index
        # Schema/config/fingerprint/sample-count metadata estimate; excludes
        # container overhead and any entropy coding.
        header_bits = (32 + 32 + 32 + 64 + 256)
        serialized_bytes = len(self.serialize(packet))
        return {
            "duration_seconds": duration,
            "serialized_bytes": float(serialized_bytes),
            "serialized_bps": float(serialized_bytes * 8 / max(duration, 1e-12)),
            "payload_bits": float(payload_bits),
            "header_bits_estimate": float(header_bits),
            "payload_bps": float(payload_bits / max(duration, 1e-12)),
            "estimated_total_bps": float((payload_bits + header_bits) / max(duration, 1e-12)),
            "bits_per_frame": float(self.config.stages * bits_per_index),
        }

    def save(self, path: str | Path) -> None:
        if not self.trained:
            raise RuntimeError("cannot save untrained complex RVQ")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        arrays = {f"codebook_{i}": cb for i, cb in enumerate(self.codebooks)}
        arrays["config_json"] = np.asarray(json.dumps(self.config.__dict__, sort_keys=True))
        np.savez_compressed(target, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "ComplexRVQCodec":
        with np.load(path, allow_pickle=False) as data:
            raw = json.loads(str(data["config_json"].item()))
            codec = cls(ComplexRVQConfig(**raw))
            codec.codebooks = [np.asarray(data[f"codebook_{i}"], dtype=np.float32)
                               for i in range(codec.config.stages)]
        if not codec.trained:
            raise ValueError("checkpoint does not contain all codebooks")
        expected = (codec.config.n_fft // 2 + 1) * 2
        if any(cb.shape != (codec.config.codebook_size, expected) for cb in codec.codebooks):
            raise ValueError("checkpoint codebook dimensions are invalid")
        return codec


def evaluate_complex_rvq(codec: ComplexRVQCodec, recordings: Iterable[np.ndarray]) -> dict:
    """Aggregate reconstruction and bitrate metrics; no perceptual claims."""
    rows = []
    for audio in recordings:
        packet = codec.encode(audio)
        recon = codec.decode(packet)
        metrics = complex_spectral_metrics(
            np.asarray(audio, dtype=np.float32), recon,
            ComplexSpectrumConfig(codec.config.sample_rate, codec.config.n_fft,
                                  codec.config.hop_length))
        metrics.update(codec.bitrate(packet))
        rows.append(metrics)
    if not rows:
        raise ValueError("evaluation recordings are required")
    keys = rows[0].keys()
    return {key: float(np.mean([row[key] for row in rows])) for key in keys}
