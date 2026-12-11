#!/usr/bin/env python3
"""Train/evaluate complex RVQ across a rate-distortion sweep on WAV splits."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import soundfile as sf

from complex_rvq import ComplexRVQCodec, ComplexRVQConfig, evaluate_complex_rvq


def load_audio(path: Path, sample_rate: int):
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr != sample_rate:
        raise ValueError(f"{path}: expected {sample_rate} Hz, found {sr}; resample explicitly")
    mono = audio.mean(axis=1)
    if mono.size == 0:
        raise ValueError(f"{path}: empty audio")
    import numpy as np
    if not np.isfinite(mono).all():
        raise ValueError(f"{path}: non-finite audio")
    return mono


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def checkpoint_path(base: Path, stages: int, size: int, sweep: bool) -> Path:
    if not sweep:
        return base
    suffix = base.suffix or ".npz"
    return base.with_name(f"{base.stem}.s{stages}.k{size}{suffix}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train", action="append", required=True, help="training WAV; repeat")
    p.add_argument("--eval", action="append", required=True, help="held-out WAV; repeat")
    p.add_argument("--out", required=True, help="output checkpoint path (sweep adds config suffix)")
    p.add_argument("--report", default="phase_coherence_eval.json")
    p.add_argument("--sample-rate", type=int, default=24000)
    p.add_argument("--n-fft", type=int, default=512)
    p.add_argument("--hop-length", type=int, default=128)
    p.add_argument("--codebook-size", type=int, default=256)
    p.add_argument("--stages", type=int, default=4)
    p.add_argument("--sweep-codebook-sizes", nargs="+", type=int)
    p.add_argument("--sweep-stages", nargs="+", type=int)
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

    train_audio = None
    eval_audio = None
    stage_values = args.sweep_stages or [args.stages]
    size_values = args.sweep_codebook_sizes or [args.codebook_size]
    configurations = list(itertools.product(stage_values, size_values))
    if not configurations or any(s < 1 for s, _ in configurations):
        raise SystemExit("sweep stages must be positive")
    if any(k < 2 or k > 65536 for _, k in configurations):
        raise SystemExit("sweep codebook sizes must be in [2, 65536]")

    curve = []
    base_path = Path(args.out)
    for stages, codebook_size in configurations:
        cfg = ComplexRVQConfig(
            sample_rate=args.sample_rate, n_fft=args.n_fft,
            hop_length=args.hop_length, codebook_size=codebook_size,
            stages=stages, iterations=args.iterations, seed=args.seed,
        )
        cfg.validate()
        if train_audio is None:
            train_audio = [load_audio(path, cfg.sample_rate) for path in train_paths]
            eval_audio = [load_audio(path, cfg.sample_rate) for path in eval_paths]
        codec = ComplexRVQCodec(cfg)
        training = codec.fit(train_audio)
        checkpoint = checkpoint_path(base_path, stages, codebook_size, len(configurations) > 1)
        codec.save(checkpoint)
        metrics = evaluate_complex_rvq(codec, eval_audio)
        curve.append({
            "config": cfg.__dict__,
            "training": training,
            "held_out_metrics": metrics,
            "checkpoint": str(checkpoint),
        })

    curve.sort(key=lambda row: row["held_out_metrics"]["serialized_bps"])
    raw_complex_float32_bps = (
        (args.n_fft // 2 + 1) * 2 * 32 * args.sample_rate / args.hop_length
    )
    report = {
        "schema": "harmonia-phase-coherence-evaluation-v1",
        "rate_distortion_curve": curve,
        "reference_rates": {
            "unquantized_complex_float32_bps": raw_complex_float32_bps,
            "rvq_baseline": "NOT RUN: no trained RVQ checkpoint/benchmark adapter supplied",
        },
        "splits": {
            "train": [{"sha256": sha256(path)} for path in train_paths],
            "held_out": [{"sha256": sha256(path)} for path in eval_paths],
        },
        "claims": {
            "held_out_evaluation": True,
            "rate_distortion_sweep": len(curve) > 1,
            "perceptual_listening_test": False,
            "rvq_comparison": False,
            "compression_superiority_established": False,
        },
    }
    Path(args.report).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
