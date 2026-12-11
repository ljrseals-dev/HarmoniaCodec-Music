#!/usr/bin/env python3
"""Train/evaluate complex RVQ on explicitly supplied, disjoint WAV splits."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from complex_rvq import ComplexRVQCodec, ComplexRVQConfig, evaluate_complex_rvq


def load_audio(path: Path, sample_rate: int) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr != sample_rate:
        raise ValueError(f"{path}: expected {sample_rate} Hz, found {sr}; resample explicitly")
    mono = audio.mean(axis=1)
    if mono.size == 0 or not np.isfinite(mono).all():
        raise ValueError(f"{path}: empty or non-finite audio")
    return mono


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train", action="append", required=True, help="training WAV; repeat")
    p.add_argument("--eval", action="append", required=True, help="held-out WAV; repeat")
    p.add_argument("--out", required=True, help="output .npz codebook checkpoint")
    p.add_argument("--report", default="phase_coherence_eval.json")
    p.add_argument("--sample-rate", type=int, default=24000)
    p.add_argument("--n-fft", type=int, default=512)
    p.add_argument("--hop-length", type=int, default=128)
    p.add_argument("--codebook-size", type=int, default=256)
    p.add_argument("--stages", type=int, default=4)
    p.add_argument("--iterations", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    train_paths = [Path(x).resolve() for x in args.train]
    eval_paths = [Path(x).resolve() for x in args.eval]
    if set(train_paths) & set(eval_paths):
        raise SystemExit("training and held-out evaluation files must be disjoint")
    for path in train_paths + eval_paths:
        if not path.is_file():
            raise SystemExit(f"missing WAV: {path}")

    cfg = ComplexRVQConfig(
        sample_rate=args.sample_rate, n_fft=args.n_fft,
        hop_length=args.hop_length, codebook_size=args.codebook_size,
        stages=args.stages, iterations=args.iterations, seed=args.seed,
    )
    cfg.validate()
    train_audio = [load_audio(path, cfg.sample_rate) for path in train_paths]
    eval_audio = [load_audio(path, cfg.sample_rate) for path in eval_paths]

    codec = ComplexRVQCodec(cfg)
    training = codec.fit(train_audio)
    codec.save(args.out)
    metrics = evaluate_complex_rvq(codec, eval_audio)
    frames_per_second = cfg.sample_rate / cfg.hop_length
    raw_complex_float32_bps = (
        (cfg.n_fft // 2 + 1) * 2 * 32 * frames_per_second
    )
    report = {
        "schema": "harmonia-phase-coherence-evaluation-v1",
        "config": cfg.__dict__,
        "training": training,
        "held_out_metrics": metrics,
        "reference_rates": {
            "complex_rvq_estimated_total_bps": metrics["estimated_total_bps"],
            "unquantized_complex_float32_bps": raw_complex_float32_bps,
            "rvq_baseline": "NOT RUN: no trained RVQ checkpoint/benchmark adapter supplied",
        },
        "splits": {
            "train": [{"sha256": sha256(path)} for path in train_paths],
            "held_out": [{"sha256": sha256(path)} for path in eval_paths],
        },
        "checkpoint": str(Path(args.out)),
        "claims": {
            "held_out_evaluation": True,
            "perceptual_listening_test": False,
            "rvq_comparison": False,
            "compression_superiority_established": False,
        },
    }
    Path(args.report).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
