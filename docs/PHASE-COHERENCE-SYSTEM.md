# Harmonia Phase-Coherence System

## Scope

This branch implements an opt-in complex-domain codec path from analysis through
trained residual quantization, packed packet serialization, reconstruction,
and held-out evaluation. The existing Harmonia RVQ path remains the default and
is not replaced.

The new path jointly represents the real and imaginary STFT coefficients.
It therefore retains phase information rather than reducing each frame to
magnitude-only features.

## Pipeline

1. **Analysis** — STFT with fixed sample rate, FFT size, hop length, and Hann
   window. Each frame becomes one vector containing interleaved real and
   imaginary frequency coefficients.
2. **Training** — residual vector quantization codebooks are fitted stage by
   stage on explicitly supplied training recordings. Later stages quantize
   the residual left by earlier stages.
3. **Encoding** — each frame is represented by one codebook index per stage.
4. **Bitstream** — token indices are packed at the minimum fixed bit width.
   A small JSON header records the schema, codec configuration, frame count,
   original sample count, codebook fingerprint, and SHA-256 payload digest.
5. **Decoding** — validated indices are looked up, residual vectors summed,
   complex spectra reconstructed, then inverse STFT produces audio.
6. **Evaluation** — held-out files report waveform MSE, complex spectral L1,
   normalized spectral convergence, magnitude-weighted phase coherence, and
   serialized bitrate.

## API

```python
from complex_rvq import ComplexRVQConfig
from harmonia import Config, HarmoniaCodec

codec = HarmoniaCodec(Config(sr=24000))
codec.train_complex_rvq(
    training_audio_arrays,
    ComplexRVQConfig(
        sample_rate=24000, n_fft=512, hop_length=128,
        codebook_size=256, stages=4, iterations=30,
    ),
)
packet = codec.encode(held_out_audio, complex_rvq=True)
bitstream = codec.complex_rvq.serialize(packet)
packet_again = codec.complex_rvq.deserialize(bitstream)
reconstructed = codec.decode(packet_again)
codec.complex_rvq.save("checkpoints/complex_rvq.npz")
```

For a later process, load codebooks with
`ComplexRVQCodec.load("checkpoints/complex_rvq.npz")` and attach them through
`HarmoniaCodec.load_complex_rvq(...)`.

The earlier unquantized `complex_spectrum=True` reference route remains
available as a reconstruction upper-bound/control. It is not the compressed
mode. Ordinary `codec.encode(audio)` calls continue to use the existing RVQ
path.

## Training and held-out benchmark

Install the optional WAV reader with `pip install soundfile`. Supply explicit,
disjoint lists of authorized training and held-out WAV recordings:

```bash
python tools/benchmark_complex_rvq.py \
  --train data/train_a.wav --train data/train_b.wav \
  --eval data/heldout_a.wav --eval data/heldout_b.wav \
  --out checkpoints/complex_rvq.npz \
  --report reports/phase_coherence_eval.json
```

The tool refuses overlapping train/evaluation paths and sample-rate mismatch.
It records SHA-256 hashes for the source files, the configuration, held-out
metrics, and bitrate. Stereo inputs are downmixed to mono. Resampling must be
performed explicitly before running the benchmark. To build a rate-distortion
curve over multiple configurations, add for example
\`--sweep-stages 2 4 6 --sweep-codebook-sizes 64 128 256\`. Each point gets its
own checkpoint and is evaluated on the same held-out split.

## Rate accounting

The report includes actual serialized packet bytes and bits per second, plus
an estimated unquantized complex-float32 STFT rate. Token payload rate is
reported separately. The header estimate is not substituted for actual packet
size. No entropy coding is claimed.

## Acceptance gates for a superiority claim

- Train only on recordings with documented rights and consent.
- Keep file-level held-out recordings disjoint from training.
- Compare against an RVQ baseline with trained, frozen weights on the exact
  same held-out recordings, sample rate, duration, and loudness policy.
- Match bitrate (or report rate-distortion curves) rather than comparing
  unlike bitrates.
- Report all objective metrics and run blinded listening tests.
- Verify default RVQ regression tests and packet corruption rejection.

## Known limits / not claimed

- The current codebook trainer is deterministic k-means residual VQ, not a
  gradient-trained complex neural quantizer.
- The first implementation is mono.
- Fixed-width indices are packed; entropy coding is not implemented.
- No trained music dataset or codebook checkpoint is committed.
- No RVQ-versus-complex rate-matched comparison or listening test has been run.
- A successful synthetic unit test demonstrates software behavior, not
  perceptual superiority or production readiness.
