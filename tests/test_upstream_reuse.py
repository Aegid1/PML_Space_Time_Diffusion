import math
import unittest

import torch

from diffusion.denoiser import SinusoidalEmbedding
from diffusion.sde import euler_maruyama_step
from geometry.spline import CubicSpline


class UpstreamReuseTest(unittest.TestCase):
    def test_cubic_spline_endpoints_and_c2_continuity(self):
        begin = torch.tensor([-0.8, 0.25, -1.1], dtype=torch.float64)
        end = torch.tensor([0.7, 0.55, -1.1], dtype=torch.float64)
        num_nodes = 5
        spline = CubicSpline(begin, end, num_nodes=num_nodes)
        with torch.no_grad():
            spline.params.copy_(torch.linspace(-0.4, 0.5, spline.params.numel(), dtype=torch.float64).view_as(spline.params))

        endpoints = spline(torch.tensor([0.0, 1.0], dtype=torch.float64))
        torch.testing.assert_close(endpoints[0], begin)
        torch.testing.assert_close(endpoints[1], end)

        eps = 1e-4
        coeffs = spline.get_coefficients()  # (num_edges, 4, D)
        knots = torch.linspace(0, 1, num_nodes, dtype=torch.float64)[1:-1]
        for idx, knot in enumerate(knots):
            left, right = coeffs[idx], coeffs[idx + 1]
            # Exact C^0, C^1, C^2 match between adjacent polynomial segments.
            powers0 = torch.tensor([1.0, knot, knot**2, knot**3], dtype=torch.float64)
            powers1 = torch.tensor([0.0, 1.0, 2.0 * knot, 3.0 * knot**2], dtype=torch.float64)
            powers2 = torch.tensor([0.0, 0.0, 2.0, 6.0 * knot], dtype=torch.float64)
            for powers in (powers0, powers1, powers2):
                torch.testing.assert_close(powers @ left, powers @ right, atol=1e-12, rtol=0)

            # Also check evaluated forward() values with uniform finite-difference stencils.
            s_left = torch.tensor([knot - 1e-9 - 2 * eps, knot - 1e-9 - eps, knot - 1e-9], dtype=torch.float64)
            s_right = torch.tensor([knot + 1e-9, knot + 1e-9 + eps, knot + 1e-9 + 2 * eps], dtype=torch.float64)
            v_left = spline(s_left)
            v_right = spline(s_right)
            d2_left = (v_left[2] - 2 * v_left[1] + v_left[0]) / (eps**2)
            d2_right = (v_right[2] - 2 * v_right[1] + v_right[0]) / (eps**2)
            torch.testing.assert_close(d2_left, d2_right, atol=1e-2, rtol=0)

    def test_sinusoidal_embedding_supports_2d_and_float64(self):
        emb = SinusoidalEmbedding(8, scale=25.0)
        angles = torch.tensor([[0.1, -0.2], [1.2, -1.5]], dtype=torch.float64)
        out = emb(angles)
        self.assertEqual(out.shape, (2, 2, 8))
        self.assertEqual(out.dtype, torch.float64)

    def test_euler_maruyama_matches_scoremd_drift_and_diffusion(self):
        x = torch.tensor([[1.0, -2.0], [0.5, 0.25]], dtype=torch.float64)
        drift = torch.tensor([[-0.5, 1.0], [0.2, -0.4]], dtype=torch.float64)
        diffusion = torch.tensor([[0.3], [0.7]], dtype=torch.float64)
        dt = 0.01
        gen_a = torch.Generator().manual_seed(123)
        gen_b = torch.Generator().manual_seed(123)
        x_next, x_mean = euler_maruyama_step(x, drift, diffusion, dt, generator=gen_a)
        expected_mean = x + drift * dt
        expected_next = expected_mean + diffusion * math.sqrt(dt) * torch.randn(x.shape, dtype=x.dtype, generator=gen_b)
        torch.testing.assert_close(x_mean, expected_mean)
        torch.testing.assert_close(x_next, expected_next)


if __name__ == "__main__":
    unittest.main()
