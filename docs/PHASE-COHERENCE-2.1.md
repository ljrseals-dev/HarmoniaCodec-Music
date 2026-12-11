# Phase Coherence 2.1 — Complex-Spectrum Integration

## Scope of this first implementation slice

This branch adds an **opt-in complex-STFT reference path** in
`complex_spectrum.py`, wired into `HarmoniaCodec.encode/decode`. It carries both real and imaginary spectral
components in an explicit float32 pair representation and reconstructs audio
with inverse STFT. It does not replace, mutate, or silently enable the existing
RVQ encoder/decoder.

The path is intentionally an uncompressed reference representation. It is
useful as a phase-preserving upper-bound/control and as a test oracle for later
learned or quantized complex representations. It is **not** yet a compressed
codec mode, a trained model, or evidence that a compact complex codec beats RVQ.

## API

```python
from complex_spectrum import (
    ComplexSpectrumCodec, ComplexSpectrumConfig, complex_spectral_metrics,
)

codec = ComplexSpectrumCodec(ComplexSpectrumConfig(
    sample_rate=24000, n_fft=1024, hop_length=256
))
packet = codec.encode(mono_float32_audio)
reconstructed = codec.decode(packet)
metrics = complex_spectral_metrics(mono_float32_audio, reconstructed)
```

The encoded object records schema/version, sample rate, FFT and hop sizes,
original sample count, and `spectrum_ri[frequency, frame, (real, imag)]`.
The decoder rejects unknown schemas, mismatched configuration, invalid shape,
and non-finite coefficients.

## Metrics

- waveform MSE
- complex spectral L1
- normalized spectral convergence
- magnitude-weighted phase coherence

The phase-shift test deliberately compares signals with similar spectral
magnitude but changed phase, ensuring phase error is not hidden by a
magnitude-only metric.

## Acceptance gates before a compressed complex path

1. Keep RVQ default behavior and existing bitstream compatibility unchanged.
2. Establish held-out, file-level RVQ baseline measurements.
3. Add a trained/quantized complex representation with explicit rate accounting.
4. Compare RVQ and complex mode on identical held-out music clips and sample
   rates; report bitrate, waveform MSE, spectral convergence, complex L1,
   phase coherence, and listening-test results.
5. Verify no regressions in the default RVQ tests and no data leakage between
   training and held-out recordings.

## Current limitations

- Mono only.
- The real/imaginary coefficient payload is not entropy-coded or quantized.
- No trained weights are used.
- No claim of compression efficiency or perceptual superiority is made.
- The path is wired through `HarmoniaCodec.encode(audio, complex_spectrum=True)`.
  The ordinary `encode(audio)` and `encode(audio, mode=...)` calls retain the
  RVQ path. The new path is opt-in and uses no trained weights.
