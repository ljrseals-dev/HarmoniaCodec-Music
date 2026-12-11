# Learned Phase-Coherence RVQ (Phase 2.3)

## What this adds

`complex_rvq_nn.py` provides a PyTorch gradient-trained residual vector
quantizer over joint real/imaginary STFT frames. Its codebooks are optimized
with codebook and commitment losses; straight-through estimates allow the
reconstruction and complex spectral losses to train the quantizer. The model
is separate from the NumPy k-means baseline in `complex_rvq.py`.

The training entry point is `train_complex_rvq.py`. It reuses the project's
rights gate and manifest contract: recordings must be `own` or `written`,
include a consent-document SHA-256 and speaker ID, and exist as 24 kHz mono
16-bit PCM WAV. As in the existing training guide, the final manifest entry
is reserved for held-out evaluation. The training script does not silently
resample, mix channels, or change this split.

## Run

```bash
python train_complex_rvq.py \
  --manifest manifest.json \
  --out checkpoints/complex_rvq_nn.pt \
  --steps 20000 --batch 8 --device cuda
```

The checkpoint contains a format version, config, CPU state dict, manifest
hash, training-file hashes, held-out-file hash, seed, and step count. The
adjacent `.eval.json` report binds the held-out metrics to the checkpoint
hash. Load state dictionaries with PyTorch's safe `weights_only=True`
loading path and validate the format/config before use; do not load untrusted
pickle checkpoints.

## Metrics and limitations

The held-out report includes waveform L1, complex-spectrum L1, and
magnitude-spectrum L1. This milestone does not add entropy coding or a
production bitstream, and it does not claim a compressed bitrate advantage.
The current evaluation is a single final held-out recording, matching the
existing manifest policy; broader file-level cross-validation is a follow-up.
A trained checkpoint is not evidence of perceptual quality: matched-bitrate
comparison with trained Harmonia RVQ weights and blinded listening remain
required. The script does not change the default codec or trained-model
attestation fingerprint.
