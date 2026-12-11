import unittest

import numpy as np

from complex_spectrum import (
    ComplexSpectrumCodec, ComplexSpectrumConfig, complex_spectral_metrics,
)


class ComplexSpectrumTests(unittest.TestCase):
    def setUp(self):
        self.cfg = ComplexSpectrumConfig(sample_rate=24000, n_fft=512, hop_length=128)
        self.codec = ComplexSpectrumCodec(self.cfg)
        t = np.arange(12000, dtype=np.float32) / self.cfg.sample_rate
        self.audio = (0.35*np.sin(2*np.pi*440*t) +
                      0.12*np.sin(2*np.pi*997*t + 0.4)).astype(np.float32)

    def test_roundtrip_preserves_complex_spectrum(self):
        encoded = self.codec.encode(self.audio)
        self.assertEqual(encoded["schema"], ComplexSpectrumCodec.SCHEMA)
        self.assertEqual(encoded["spectrum_ri"].shape[-1], 2)
        reconstructed = self.codec.decode(encoded)
        self.assertEqual(reconstructed.shape, self.audio.shape)
        metrics = complex_spectral_metrics(self.audio, reconstructed, self.cfg)
        self.assertLess(metrics["waveform_mse"], 1e-9)
        self.assertGreater(metrics["phase_coherence"], 0.999)

    def test_phase_shift_is_detected_even_when_magnitude_matches(self):
        encoded = self.codec.encode(self.audio)
        shifted = self.audio.copy()
        # A quarter-cycle shift of the dominant 440 Hz tone preserves its
        # magnitude spectrum while changing phase.
        t = np.arange(shifted.size, dtype=np.float32) / self.cfg.sample_rate
        shifted = (0.35*np.sin(2*np.pi*440*t + np.pi/2) +
                   0.12*np.sin(2*np.pi*997*t + 0.4)).astype(np.float32)
        metrics = complex_spectral_metrics(self.audio, shifted, self.cfg)
        self.assertLess(metrics["phase_coherence"], 0.95)
        self.assertGreater(metrics["complex_l1"], 0.0)
        self.assertIn("spectrum_ri", encoded)

    def test_rejects_non_finite_and_wrong_shape(self):
        with self.assertRaises(ValueError):
            self.codec.encode(np.array([0.0, np.nan], dtype=np.float32))
        with self.assertRaises(ValueError):
            self.codec.encode(np.zeros((2, 32), dtype=np.float32))

    def test_rejects_config_mismatch(self):
        encoded = self.codec.encode(self.audio)
        other = ComplexSpectrumCodec(ComplexSpectrumConfig(
            sample_rate=24000, n_fft=1024, hop_length=256))
        with self.assertRaises(ValueError):
            other.decode(encoded)


if __name__ == "__main__":
    unittest.main()
