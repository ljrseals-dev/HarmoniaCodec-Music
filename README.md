# HarmoniaCodec Music

<p align="center">
  <img src="img/harmonia-music-hero.svg" alt="HarmoniaCodec Music — phoneme-to-waveform audio research visualization" width="100%">
</p>

## A research-grade singing-voice synthesis and audio-codec project

**HarmoniaCodec Music explores a codec-conditioned path from phonetic and expressive controls to synthesized singing audio.** It combines a NumPy reference codec, an optional PyTorch training stack, an F0-conditioned synthesis head, and a verification-first development workflow.

> **Research status — not a production streaming service.** This repository currently ships no trained codec or synthesis weights, no listening-test results, and no production-ready streaming decoder. The causal decoder has a proposed overlap-add repair awaiting PyTorch streaming-equivalence verification. Treat the project as an active research scaffold, not a finished commercial music platform.

[Core codec README](README.md) · [Music synthesis overview](README_MUSIC.md) · [Training guide](TRAINING.md) · [Model status](MODEL_STATUS.json) · [Responsible use](RESPONSIBLE_USE.md)

---

## The science in one view

```text
Rights-cleared singing audio
        │
        ├── phoneme alignment ──────┐
        ├── F0 / voicing analysis ──┤  external tools / weights
        └── loudness features ──────┘
                                    │  120 frames / second
                                    ▼
                         HarmoniaSynth prediction head
                                    │
                              latent z [64, T]
                                    │
                                    ▼
                          SubBandDecoder / codec
                                    │
                              24 kHz waveform
```

The music path conditions synthesis on phonetic content, fundamental frequency, voicing, and loudness. The synthesis head predicts a continuous latent representation; the codec decoder renders the waveform. The pipeline and its current dependencies are described in [README_MUSIC.md](README_MUSIC.md).

## What is in the repository

| Area | Purpose | Current evidence / status |
|---|---|---|
| NumPy reference codec | Residual vector quantization, variable-rate stage allocation, lossless escape path | Self-test coverage is documented in the core README; random initialization is not a quality-trained model |
| PyTorch codec stack | Trainable encoder/decoder and supporting neural components | Training path exists; real training and perceptual quality are not established |
| Singing synthesis head | Predict codec latents from phoneme, F0, voicing, and loudness features | Requires training; no trained weights ship |
| Alignment and F0 | Produce phoneme and pitch features | External dependencies; not bundled |
| Streaming decoder | Causal/chunked rendering | **Pending verification:** a chunk-overlap state fix is proposed on the `fix/causal-transposed-conv-streaming` branch; it is not yet declared fixed |
| Benchmark harness | Compare supported classical codecs using real local encoder subprocesses | Classical codec measurements are documented; HarmoniaCodec is not yet a trained competitor row |

Run `python tools/model_status.py` for the machine-readable component status summarized for humans. Presence of source code or a checkpoint file alone is not proof of model quality.

## Music and audio delivery formats

The following are **industry delivery and playback categories**, not a claim that HarmoniaCodec currently implements every format or streaming protocol.

| Category | Typical use | Engineering considerations |
|---|---|---|
| Lossless file delivery | FLAC, ALAC, WAV | Archival, mastering handoff, offline libraries; larger payloads |
| Lossy music delivery | MP3, AAC-LC, Ogg Vorbis, Opus | Bandwidth-efficient playback; quality depends on encoder, bitrate, and source |
| Adaptive HTTP streaming | HLS, MPEG-DASH | Segmented delivery with bitrate adaptation; requires packaging, manifests, CDN/origin, and player support |
| Low-latency interactive audio | WebRTC / RTP | Real-time conversational or collaborative audio; latency, jitter buffers, packet loss, and clock drift matter |
| Live broadcast / radio | Icecast / SHOUTcast-style workflows | Continuous streams, metadata, reconnect behavior, and operational monitoring |
| Download-and-play / offline | Local files and cached segments | Explicit storage policy, integrity checks, and rights-aware offline access |
| Studio / production interchange | PCM WAV, AIFF, stems | Predictable sample rates, bit depth, channel layouts, and synchronization |

**Codec research is not the same as a streaming platform.** HLS/DASH packaging, transport, CDN delivery, authentication, subscriptions, catalog licensing, and a production player are separate system layers and are not represented as shipped features here.

## Supported codec families in the benchmark harness

The existing classical benchmark path documents FLAC, ALAC, WavPack, MP3, AAC-LC, Vorbis, and Opus via local FFmpeg subprocesses. Optional DAC and Encodec adapters are unverified and may skip when their packages or weights are unavailable. HarmoniaCodec itself is not yet included as a measured competitor because a trained checkpoint and adapter are not present.

No competitor-superiority claim is made. No PESQ, STOI, ViSQOL, MUSHRA, or UTMOS result is claimed.

## Quick start

Python 3.9+.

```bash
pip install numpy scipy soundfile
python harmonia.py selftest --expanded
python harmonia_signalgen.py
python tools/model_status.py
```

Optional neural development:

```bash
pip install torch torchaudio
python harmonia_neural.py train --dry-run
```

The dry-run is a pipeline smoke exercise, not evidence of convergence or perceptual quality. Read [TRAINING.md](TRAINING.md) before attempting a real training run. The guide specifies rights-cleared data, external feature extraction, training order, and acceptance gates.

## Causal streaming decoder: current diagnosis

The previous `CausalTransposedConv1d` implementation retained earlier latent frames, concatenated them to each new chunk, ran the transposed convolution again, and removed a fixed number of samples from the right. That strategy does not remove the already-emitted overlap at the *left* edge of the new chunk. It therefore re-emits samples, while the fixed right trim also produces the wrong per-chunk output length.

The candidate repair replaces latent-frame replay with **output-domain overlap-add**:

- Each new latent frame contributes exactly `stride` newly emitted samples.
- The not-yet-emitted convolution tail is retained as state and added to the next chunk's prefix.
- Convolution bias is applied after overlap accumulation, so overlap regions do not receive the bias twice.
- `reset()` clears the pending overlap state.
- The registered convolution weight and bias names are retained for checkpoint compatibility.

**Verification status: pending.** The change is committed to the troubleshooting branch, but this environment could not clone the repository or execute PyTorch tests. Do not mark the streaming decoder production-ready until `test_streaming_equivalence.py` passes on the branch, including the full decoder test and irregular chunk boundaries. `test_causal_streaming.py` is a separate causal-Conv1d regression suite; it does not exercise the transposed-convolution decoder. The existing tests are the acceptance gate; this documentation does not claim a pass.

Suggested local verification:

```bash
python -m pytest -q test_streaming_equivalence.py
python test_causal_streaming.py
python tools/model_status.py
```

If a failure remains, record the failing kernel/stride/dilation/chunk tuple, expected and actual output lengths, and maximum absolute error. Keep non-causal decoding as the supported path until those gates pass.

## Legacy decoder source (archival)

The original failing causal transposed-convolution implementation is preserved at
[src/legacy/causal_transposed_conv_legacy.py](src/legacy/causal_transposed_conv_legacy.py).
It is retained for forensic comparison only and is not imported by the active model.
The implementation replays cached latent frames and applies a fixed right-side crop,
which can re-emit overlap and produce incorrect chunk lengths. The candidate
overlap-add implementation remains in harmonia_neural.py and is not considered
verified until the decoder streaming-equivalence tests pass.

## Research and validation roadmap

1. **Resolve codec training blockers** — fix and test the known neural loss-shape and missing-WavLM guard issues before a real training run.
2. **Train and attest the codec** — use a documented, rights-cleared manifest; retain evaluation artifacts and human listening review.
3. **Train the synthesis head** — evaluate on held-out speakers/recordings and compare against the zero-latent baseline.
4. **Repair causal decoding** — make chunked output equivalent to single-pass output within an explicit tolerance; test boundaries, state reset, and long-duration drift.
5. **Establish perceptual evidence** — publish reproducible objective metrics and controlled listening-test methodology before making quality claims.
6. **Define a versioned bitstream** — specify framing, metadata, error handling, compatibility, and security before claiming interoperable encoded files.
7. **Only then explore streaming delivery** — separately design HLS/DASH or low-latency transport, player integration, buffering, and operational deployment.

## Responsible data and voice use

Train only on recordings you own or for which you hold documented written permission. Preserve the dataset manifest and consent evidence required by the project. Review [RESPONSIBLE_USE.md](RESPONSIBLE_USE.md) and [docs/DATA_MANIFEST.md](docs/DATA_MANIFEST.md) before preparing training data.

A codec is not a consent system, identity-verification system, or legal clearance mechanism. External aligners, pitch trackers, and pretrained models have their own licenses and usage conditions; verify those before commercial deployment.

## Privacy and network behavior

Do not interpret “local-first” as “every optional workflow is offline.” The NumPy reference path and local classical FFmpeg benchmark can run locally. Optional semantic-model setup and optional DAC/Encodec integrations may retrieve external model weights. Review the network-behavior disclosure in the [core README](README.md) and configure optional components deliberately for air-gapped environments.

## Documentation map

- [README.md](README.md) — codec architecture, verified behavior, known issues, privacy/network disclosure
- [README_MUSIC.md](README_MUSIC.md) — singing synthesis pipeline and current limitations
- [TRAINING.md](TRAINING.md) — data requirements, training sequence, and acceptance gates
- [MODEL_STATUS.json](MODEL_STATUS.json) — machine-readable model/component status
- [RESPONSIBLE_USE.md](RESPONSIBLE_USE.md) — responsible voice-data guidance
- [docs/DATA_MANIFEST.md](docs/DATA_MANIFEST.md) — dataset manifest requirements

## License

MIT. See [LICENSE](LICENSE) and retain the existing contributor notice.


## Phase-Coherence Complex Codec (opt-in)

The Phase-Coherence pathway now includes complex STFT analysis, a trainable
residual vector quantizer over joint real/imaginary spectral frames, packed
checksummed token packets, inverse-STFT decoding, and a held-out benchmark
utility. The original RVQ encoder remains the default. This is a research
implementation; no trained codebooks or perceptual superiority claim are
included.

See [the full Phase-Coherence system guide](docs/PHASE-COHERENCE-SYSTEM.md)
for training, serialization, bitrate accounting, and acceptance gates.


The learned Phase-Coherence RVQ training path is documented in [PHASE-COHERENCE-LEARNED-RVQ.md](docs/PHASE-COHERENCE-LEARNED-RVQ.md). It is opt-in, rights-gated, and does not replace the default RVQ.
