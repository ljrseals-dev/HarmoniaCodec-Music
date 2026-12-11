import unittest

try:
    import torch
    from complex_rvq_nn import ComplexSTFTRVQNN
except Exception:
    torch = None
    ComplexSTFTRVQNN = None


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

    def test_rejects_invalid_input_and_indices(self):
        model = ComplexSTFTRVQNN(24000, 64, 16, 8, 2)
        with self.assertRaises(ValueError):
            model(torch.randn(128))
        with self.assertRaises(ValueError):
            model.decode_indices([], 1024)


if __name__ == "__main__":
    unittest.main()
