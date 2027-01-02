"""What higher-precision trace diagnostics can and cannot establish."""
import math
import unittest

from jaxtyping import Float
import torch


def diagnostic_alignment(old, new, gradient, dtype):
    # Detached diagnostic copies only: no mutation, loss, or write update.
    delta = new.detach().to(dtype) - old.detach().to(dtype)
    proposed = gradient.detach().to(dtype)
    return (-proposed * delta).sum() / (proposed.norm() * delta.norm())


class TraceAlignmentPrecisionTests(unittest.TestCase):
    def test_float64_can_resolve_dot_reduction_cancellation_without_changing_state(self):
        old: Float[torch.Tensor, "3"] = torch.zeros(3, requires_grad=True)
        new: Float[torch.Tensor, "3"] = torch.tensor([1e8, 1.0, -1e8], requires_grad=True)
        gradient: Float[torch.Tensor, "3"] = torch.ones(3, requires_grad=True)
        originals = [value.detach().clone() for value in (old, new, gradient)]
        fp32 = diagnostic_alignment(old, new, gradient, torch.float32)
        fp64 = diagnostic_alignment(old, new, gradient, torch.float64)
        expected = -1 / (math.sqrt(3) * math.sqrt(2e16 + 1))
        self.assertAlmostEqual(fp64.item(), expected, places=16)
        self.assertGreater(abs(fp32.item() - expected), abs(fp64.item() - expected))
        self.assertFalse(fp64.requires_grad)
        for value, original in zip((old, new, gradient), originals, strict=True):
            torch.testing.assert_close(value, original, atol=0, rtol=0)
            self.assertIsNone(value.grad)

    def test_higher_precision_cannot_recover_already_quantized_weight_updates(self):
        old: Float[torch.Tensor, "2"] = torch.tensor([1e8, 0.0])
        new: Float[torch.Tensor, "2"] = torch.tensor([1e8 + 1.0, 1.0])
        self.assertEqual((new.double() - old.double()).tolist(), [0.0, 1.0])
        # The lost first-coordinate update never reached the stored FP32 tensor.
        self.assertNotEqual((new.double() - old.double()).tolist(), [1.0, 1.0])

    def test_matching_norms_do_not_imply_matching_alignment(self):
        old: Float[torch.Tensor, "2"] = torch.zeros(2, dtype=torch.float64)
        new: Float[torch.Tensor, "2"] = torch.tensor([1.0, 0.0], dtype=torch.float64)
        cosines = (0.015637719944230393, 0.015384960035220155)
        gradients = [torch.tensor([-c, math.sqrt(1 - c * c)], dtype=torch.float64) for c in cosines]
        self.assertAlmostEqual(gradients[0].norm().item(), gradients[1].norm().item(), places=14)
        measured = [diagnostic_alignment(old, new, gradient, torch.float64).item() for gradient in gradients]
        self.assertAlmostEqual(measured[0] - measured[1], cosines[0] - cosines[1], places=14)
        self.assertGreater(abs(measured[0] - measured[1]), 2e-5)
