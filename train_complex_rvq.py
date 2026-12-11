#!/usr/bin/env python3
"""Train the learned complex-STFT RVQ on rights-cleared Harmonia WAV manifests."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import wave
from pathlib import Path

import numpy as np
import torch

from complex_rvq_nn import ComplexSTFTRVQNN
from harmonia_gate import check_manifest_rights


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_wav(path, sample_rate):
    with wave.open(str(path), "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (sample_rate, 1, 2):
            raise ValueError(f"{path}: expected {sample_rate} Hz mono 16-bit PCM WAV")
        audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    if audio.size == 0:
        raise ValueError(f"{path}: empty WAV")
    return audio.astype(np.float32) / 32768.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--crop-samples", type=int, default=96000)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--sample-rate", type=int, default=24000)
    p.add_argument("--n-fft", type=int, default=512)
    p.add_argument("--hop-length", type=int, default=128)
    p.add_argument("--codebook-size", type=int, default=256)
    p.add_argument("--stages", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    if a.steps < 1 or a.batch < 1 or a.crop_samples < a.n_fft:
        p.error("steps/batch must be positive and crop-samples >= n-fft")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    rng = random.Random(a.seed)

    manifest_path = Path(a.manifest).resolve()
    manifest = check_manifest_rights(manifest_path)
    records = manifest["recordings"]
    if len(records) < 2:
        raise SystemExit("need >=2 rights-cleared recordings; last entry is held out")
    paths = [Path(row["path"]).resolve() for row in records]
    held_path, train_paths = paths[-1], paths[:-1]
    if held_path in train_paths:
        raise SystemExit("held-out recording overlaps training set")
    train = [load_wav(path, a.sample_rate) for path in train_paths]
    held = load_wav(held_path, a.sample_rate)
    if len(held) < a.n_fft:
        raise SystemExit("held-out recording is shorter than n_fft")
    model = ComplexSTFTRVQNN(
        a.sample_rate, a.n_fft, a.hop_length, a.codebook_size, a.stages
    ).to(a.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr)
    crop = max(a.n_fft, (a.crop_samples // a.hop_length) * a.hop_length)
    for step in range(1, a.steps + 1):
        batch = []
        for _ in range(a.batch):
            audio = rng.choice(train)
            if len(audio) < crop:
                audio = np.pad(audio, (0, crop - len(audio)))
            start = rng.randrange(0, len(audio) - crop + 1)
            batch.append(audio[start:start + crop])
        x = torch.from_numpy(np.stack(batch)).to(a.device)
        result = model(x)
        optimizer.zero_grad(set_to_none=True)
        result["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if step % 100 == 0 or step == 1:
            print(f"step={step} loss={result['loss'].item():.6f} "
                  f"complex_l1={result['complex_l1'].item():.6f}", flush=True)

    model.eval()
    held_len = min(len(held), max(a.n_fft, (len(held) // a.hop_length) * a.hop_length))
    with torch.no_grad():
        x = torch.from_numpy(held[:held_len][None, :]).to(a.device)
        ev = model(x)
        eval_metrics = {
            "heldout_waveform_l1": float(ev["waveform_l1"]),
            "heldout_complex_l1": float(ev["complex_l1"]),
            "heldout_magnitude_l1": float(ev["magnitude_l1"]),
        }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "format_version": ComplexSTFTRVQNN.FORMAT_VERSION,
        "config": model.config_dict(),
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "codebook_fingerprint": model.codebook_fingerprint(),
        "manifest_sha256": sha256(manifest_path),
        "training_recording_sha256": [sha256(path) for path in train_paths],
        "heldout_recording_sha256": sha256(held_path),
        "seed": a.seed,
        "steps": a.steps,
    }
    torch.save(checkpoint, out)
    report = {
        "schema": "harmonia-learned-complex-rvq-eval-v1",
        "checkpoint_sha256": sha256(out),
        "manifest_sha256": checkpoint["manifest_sha256"],
        "training_recording_sha256": checkpoint["training_recording_sha256"],
        "heldout_recording_sha256": checkpoint["heldout_recording_sha256"],
        "config": model.config_dict(),
        "steps": a.steps,
        "metrics": eval_metrics,
        "claims": {
            "trained_on_rights_checked_data": True,
            "heldout_file_separate": True,
            "matched_bitrate_rvq_comparison": False,
            "perceptual_listening_test": False,
            "compression_superiority_established": False,
        },
    }
    report_path = out.with_suffix(out.suffix + ".eval.json")
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
