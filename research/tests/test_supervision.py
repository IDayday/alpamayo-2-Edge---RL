import unittest

import torch

from research.reference.supervision import (
    bound_track,
    controller_loss,
    denoising_ids,
    losses,
    packed_endpoint,
    response_rows,
)


class Supervision(unittest.TestCase):
    @staticmethod
    def batch():
        n = 3
        native = torch.zeros(n, 64, 2)
        state = torch.tensor([[3.0, 0.0], [5.0, 0.0], [0.0, 0.0]])
        ctx = torch.zeros(n, 41)
        ctx[:, 31:36] = 1
        ctx[0, 35] = 0
        ctx[:, 36:] = torch.tensor([3.1, 4.8, 0.0])[:, None]
        ctx[:, 21:31] = 0.3
        repair = torch.tensor([True, False, True])
        return dict(
            native=native,
            s=state,
            ctx=ctx,
            repair=repair,
            alpha=torch.ones(n, 11),
            weight=torch.ones(n),
            xy=torch.zeros(n, 40, 2),
            valid=torch.ones(n, 40),
        )

    def test_zero_shift_and_mask(self):
        b = self.batch()
        feat = torch.zeros(3, 64, 5)
        X, y, alpha, nominal, _ = response_rows(
            b["native"], feat, b["s"], b["ctx"], b["repair"], torch.ones(3)
        )
        self.assertEqual(tuple(X.shape), (3, 11, 12))
        self.assertTrue(torch.isfinite(X).all())
        self.assertTrue(torch.equal(y[1], torch.zeros(11)))
        self.assertTrue(torch.equal(y[0], -nominal[0]))
        self.assertEqual(float(alpha[0, 5]), 0.0)
        self.assertEqual(float(alpha[0, 10]), 0.0)
        self.assertEqual(float(controller_loss(b["native"], b)[1]), 0.0)

    def test_preserve_value_clip_gradient(self):
        b = self.batch()
        u = b["native"].clone().requires_grad_(True)
        original = controller_loss(u, b)
        bounded, _ = bound_track(u, b, 0.01)
        torch.testing.assert_close(original, bounded, rtol=0, atol=0)
        (grad,) = torch.autograd.grad(bounded.sum(), u)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertLessEqual(float(grad.flatten(1).norm(dim=1).max()), 0.010001)
        self.assertEqual(float(grad[1].abs().max()), 0.0)

    def test_cached_steps(self):
        b = self.batch()
        old = torch.zeros(3, 4, 64, 2)
        new = old.clone().requires_grad_(True)
        u, v = packed_endpoint(b["native"], new, old)
        self.assertTrue(torch.equal(u, b["native"]))
        ell, _ = losses(b, u, v, dict(mode="tracking", cap=0.2, preserve=1.0))
        ell.backward()
        self.assertTrue(torch.isfinite(new.grad).all())
        self.assertGreater(float(new.grad[0].abs().sum()), 0.0)
        schedule = torch.cat([denoising_ids(4, k) for k in range(1, 11)])
        self.assertEqual(torch.bincount(schedule).tolist(), [4] * 10)
