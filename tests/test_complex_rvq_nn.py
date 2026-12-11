import unittest
import tempfile
from pathlib import Path

try:
    import torch
    from complex_rvq_nn import (ComplexSTFTRVQNN, save_complex_rvq_checkpoint,
                                load_complex_rvq_checkpoint)
except Exception:
    torch = None
    ComplexSTFTRVQNN = None
    save_complex_rvq_checkpoint = None
    load_complex_rvq_checkpoint = None


@unittest.skipIf(torch is None, "PyTorch is optional in the base CI environment")
class LearnedComplexRVQTests(unittest.TestCase):
    def test_forward_backward_and_index_roundtrip(self):
        torch.manual_seed(3)
        model = ComplexSTFTRVQNN(24000, 64, 16, 8, 2)
        x = torch.randn(2, 2048) * 0.05
        result = model(x)
        self.assertEqual(result["audio"].shape, x.shape)
        self.assertTrue(torch.isfinite(result["loss"]))
        result["loss"].backward()
        self.assertTrue(any(p.grad is not None for p in model.parameters()))
        indices = model.encode_indices(x)
        decoded = model.decode_indices(indices, x.shape[-1])
        self.assertEqual(decoded.shape, x.shape)
        self.assertTrue(torch.isfinite(decoded).all())

    def test_packet_roundtrip_and_integrity(self):
        torch.manual_seed(7)
        model = ComplexSTFTRVQNN(24000, 64, 16, 10, 3)
        x = torch.randn(1, 1024) * 0.02
        packet = model.encode_packet(x)
        decoded = model.decode_packet(packet)
        self.assertEqual(decoded.shape, x.shape)
        self.assertTrue(torch.isfinite(decoded).all())
        damaged = bytearray(packet)
        damaged[-1] ^= 1
        with self.assertRaises(ValueError):
            model.decode_packet(damaged)
        other = ComplexSTFTRVQNN(24000, 64, 16, 10, 3)
        with self.assertRaises(ValueError):
            other.decode_packet(packet)

    def test_safe_checkpoint_roundtrip(self):
        model = ComplexSTFTRVQNN(24000, 64, 16, 8, 2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.pt'
            save_complex_rvq_checkpoint(model, path)
            loaded = load_complex_rvq_checkpoint(path)
            self.assertEqual(model.codebook_fingerprint(),
                             loaded.codebook_fingerprint())

    def test_rejects_invalid_input_and_indices(self):
        model = ComplexSTFTRVQNN(24000, 64, 16, 8, 2)
        with self.assertRaises(ValueError):
            model(torch.randn(128))
        with self.assertRaises(ValueError):
            model.decode_indices([], 1024)


if __name__ == "__main__":
    unittest.main()
