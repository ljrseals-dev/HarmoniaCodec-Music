import tempfile
import unittest
from pathlib import Path

import numpy as np

from complex_rvq import ComplexRVQCodec, ComplexRVQConfig
from harmonia import Config, HarmoniaCodec


class ComplexRVQTests(unittest.TestCase):
    def setUp(self):
        self.sr = 24000
        t = np.arange(8192, dtype=np.float32) / self.sr
        self.train_audio = (
            0.4*np.sin(2*np.pi*330*t) +
            0.2*np.sin(2*np.pi*880*t + 0.3) +
            0.01*np.random.default_rng(4).standard_normal(len(t))
        ).astype(np.float32)
        self.eval_audio = (
            0.35*np.sin(2*np.pi*440*t + 0.2) +
            0.15*np.sin(2*np.pi*1100*t)
        ).astype(np.float32)
        self.cfg = ComplexRVQConfig(
            sample_rate=self.sr, n_fft=64, hop_length=16,
            codebook_size=8, stages=2, iterations=8, seed=19,
        )

    def test_fit_encode_decode_and_rate(self):
        codec = ComplexRVQCodec(self.cfg)
        report = codec.fit([self.train_audio])
        self.assertGreater(report["training_frames"], 8)
        packet = codec.encode(self.eval_audio)
        self.assertEqual(packet["schema"], ComplexRVQCodec.SCHEMA)
        self.assertEqual(len(packet["tokens"]), self.cfg.stages)
        decoded = codec.decode(packet)
        self.assertEqual(decoded.shape, self.eval_audio.shape)
        self.assertTrue(np.isfinite(decoded).all())
        rate = codec.bitrate(packet)
        self.assertGreater(rate["estimated_total_bps"], 0)
        self.assertGreater(rate["serialized_bps"], 0)
        self.assertGreater(rate["serialized_bytes"], 0)
        self.assertGreater(rate["payload_bits"], 0)

    def test_packed_bitstream_roundtrip_and_corruption_detection(self):
        codec = ComplexRVQCodec(self.cfg)
        codec.fit([self.train_audio])
        packet = codec.encode(self.eval_audio)
        blob = codec.serialize(packet)
        restored_packet = codec.deserialize(blob)
        self.assertTrue(np.allclose(codec.decode(restored_packet), codec.decode(packet)))
        damaged = bytearray(blob)
        damaged[-1] ^= 0x01
        with self.assertRaises(ValueError):
            codec.deserialize(bytes(damaged))

    def test_model_roundtrip_and_fingerprint_guard(self):
        codec = ComplexRVQCodec(self.cfg)
        codec.fit([self.train_audio])
        packet = codec.encode(self.eval_audio)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "complex_rvq.npz"
            codec.save(path)
            restored = ComplexRVQCodec.load(path)
            self.assertTrue(np.allclose(restored.decode(packet), codec.decode(packet)))
            wrong = ComplexRVQCodec(self.cfg)
            wrong.fit([self.eval_audio])
            with self.assertRaises(ValueError):
                wrong.decode(packet)

    def test_rejects_untrained_and_insufficient_training_data(self):
        codec = ComplexRVQCodec(self.cfg)
        with self.assertRaises(RuntimeError):
            codec.encode(self.eval_audio)
        with self.assertRaises(ValueError):
            codec.fit([self.eval_audio[:64]])

    def test_harmonia_codec_api_integration(self):
        codec = HarmoniaCodec(Config(sr=self.sr), seed=7)
        codec.train_complex_rvq([self.train_audio], self.cfg)
        packet = codec.encode(self.eval_audio, complex_rvq=True)
        self.assertEqual(packet["mode"], "complex_rvq")
        decoded = codec.decode(packet)
        self.assertEqual(decoded.shape, self.eval_audio.shape)
        self.assertIn("estimated_total_bps", packet["rate"])


if __name__ == "__main__":
    unittest.main()
