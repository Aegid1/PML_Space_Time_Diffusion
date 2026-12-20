import unittest

import torch

from diffusion.schedules import VP
from geometry.reference import (
    StandardGaussianDenoiser,
    exact_gaussian_geodesic_curve,
    gaussian_curve_check,
)
from geometry.spacetime import compute_geodesic, curve_energy, expectation_parameter, natural_parameter
from geometry.transition_paths import transition_path


class GaussianDenoiser:
    def __init__(self, mean=(0.0, 0.0), variance=(1.0, 1.0)):
        self.vp = VP()
        self.mean = mean
        self.variance = variance

    def __call__(self, x, lam):
        alpha = torch.sigmoid(lam).sqrt()[:, None]
        noise_variance = torch.sigmoid(-lam)[:, None]
        prior_mean = x.new_tensor(self.mean)
        prior_variance = x.new_tensor(self.variance)
        return (prior_mean / prior_variance + alpha * x / noise_variance) / (1 / prior_variance + alpha.square() / noise_variance)

    def posterior(self, x, t):
        alpha = self.vp.log_mean_coeff(t).exp()[:, None]
        noise_variance = self.vp.variance(t)[:, None]
        prior_mean = x.new_tensor(self.mean)
        prior_variance = x.new_tensor(self.variance)
        noisy_variance = alpha.square() * prior_variance + noise_variance
        gain = prior_variance * alpha / noisy_variance
        return prior_mean + gain * (x - alpha * prior_mean), prior_variance * noise_variance / noisy_variance


class SpacetimeGeometryTest(unittest.TestCase):
    def test_gaussian_parameters(self):
        model = GaussianDenoiser(mean=(0.2, 1.5), variance=(0.7, 1.4))
        x = torch.tensor([[-2., 1.5], [0.2, 0.8], [1.8, -1.]], dtype=torch.float64)
        t = x.new_tensor([0.06, 0.20, 0.55])
        alpha = model.vp.log_mean_coeff(t).exp()
        variance = model.vp.variance(t)
        eta = natural_parameter(x, t, model.vp)
        torch.testing.assert_close(eta[:, :-1], alpha[:, None] * x / variance[:, None])
        torch.testing.assert_close(eta[:, -1], -0.5 * (2 * model.vp.log_mean_coeff(t) - variance.log()).exp())
        mean, cov_diagonal = model.posterior(x, t)
        with torch.no_grad():
            mu = expectation_parameter(model, x, t)
        torch.testing.assert_close(mu[:, :-1], mean)
        torch.testing.assert_close(mu[:, -1], (mean.square() + cov_diagonal).sum(dim=-1))
        self.assertFalse(mu.requires_grad)

    def test_straight_fixed_time_has_exact_continuous_energy(self):
        model = GaussianDenoiser()
        start = torch.tensor([-1., 2.], dtype=torch.float64)
        stop = start.new_tensor([2., 4.])
        for n_points in (2, 5, 65):
            s = torch.linspace(0, 1, n_points, dtype=start.dtype)
            t = torch.full_like(s, 0.27)
            z = torch.cat((torch.lerp(start, stop, s[:, None]), t[:, None]), dim=-1)
            estimated = curve_energy(model, z)
            exact = 0.5 * model.vp.log_snr(t[0]).exp() * (stop - start).square().sum()
            torch.testing.assert_close(estimated, exact)

    def test_varying_time_energy_matches_gaussian_symmetric_kl(self):
        model = GaussianDenoiser(mean=(0.5, 2.3), variance=(0.2, 1.3))
        z = torch.tensor([[-1., 4., 0.08], [-0.2, 3.2, 0.19], [0.7, 2., 0.36], [1.4, 1.1, 0.07]], dtype=torch.float64)
        mean, variance = model.posterior(z[:, :-1], z[:, -1])
        vp, vq = variance[:-1], variance[1:]
        mean_diff = mean.diff(dim=0).square()
        kl_both_directions = 0.5 * (vp / vq + vq / vp - 2 + mean_diff * (vp.reciprocal() + vq.reciprocal())).sum(dim=-1)
        expected = 0.5 * (len(z) - 1) * kl_both_directions
        torch.testing.assert_close(curve_energy(model, z, return_segments=True), expected)

    def test_geodesic_improves_initialization_and_keeps_fixed_endpoints(self):
        model = GaussianDenoiser()
        start = torch.tensor([-2., 0., 0.13], dtype=torch.float64)
        stop = start.new_tensor([2., 0.35, 0.13])
        with torch.no_grad():
            result = compute_geodesic(model, start, stop, n_points=33, n_iter=30, n_controls=5, lr=0.07)
        self.assertEqual(len(result.energies), 31)
        self.assertTrue(torch.equal(result.points[0], start))
        self.assertTrue(torch.equal(result.points[-1], stop))
        self.assertTrue(((0.0 < result.points[:, -1]) & (result.points[:, -1] < 1.0)).all())
        self.assertEqual(result.best_iteration, min(range(31), key=result.energies.__getitem__))
        self.assertLess(result.energies[result.best_iteration], result.energies[0])
        self.assertAlmostEqual(result.energies[result.best_iteration], float(result.segment_energies.sum()))
        self.assertAlmostEqual(result.energies[result.best_iteration], float(curve_energy(model, result.points).detach()))
        last_step_best = compute_geodesic(model, start, stop, n_points=33, n_iter=1, n_controls=5, lr=0.07)
        self.assertEqual(last_step_best.best_iteration, 1)

    def test_gaussian_expectation_moment_gradients(self):
        x = torch.tensor([[2., -0.5], [1., 0.25]], dtype=torch.float64, requires_grad=True)
        t = x.new_tensor([0.3, 0.6]).requires_grad_()
        gaussian = GaussianDenoiser(mean=(0.2, 1.5), variance=(0.7, 1.4))
        actual = expectation_parameter(gaussian, x, t)
        mean, variance = gaussian.posterior(x, t)
        expected = torch.cat((mean, (mean.square() + variance).sum(dim=-1, keepdim=True)), dim=-1)
        actual_grad = torch.autograd.grad(actual.sum(), (x, t))
        expected_grad = torch.autograd.grad(expected.sum(), (x, t))
        for got, want in zip(actual_grad, expected_grad):
            torch.testing.assert_close(got, want)

    def test_exact_trace_with_cross_coordinate_dependence(self):
        x = torch.tensor([[2., -0.5], [1., 0.25]], dtype=torch.float64, requires_grad=True)
        t = x.new_tensor([0.3, 0.6]).requires_grad_()
        vp = VP()

        def denoiser(x_t, lam):
            phi, psi = x_t.unbind(-1)
            return torch.stack((phi.square() * psi, phi * psi.sin() + lam), dim=-1)

        expected_mean = denoiser(x, vp.log_snr(t))
        phi, psi = x.unbind(-1)
        trace = 2 * phi * psi + phi * psi.cos()
        expected_second_moment = expected_mean.square().sum(dim=-1) + vp.variance(t) / vp.log_mean_coeff(t).exp() * trace
        actual = expectation_parameter(denoiser, x, t, vp)
        torch.testing.assert_close(actual[:, :-1], expected_mean)
        torch.testing.assert_close(actual[:, -1], expected_second_moment)
        actual_grad = torch.autograd.grad(actual[:, -1].sum(), (x, t))
        expected_grad = torch.autograd.grad(expected_second_moment.sum(), (x, t))
        for got, want in zip(actual_grad, expected_grad):
            torch.testing.assert_close(got, want)

    def test_exact_trace_for_time_only_denoiser_is_zero(self):
        x = torch.ones(3, 2, dtype=torch.float64)
        t = x.new_tensor([0.2, 0.4, 0.6]).requires_grad_()
        vp = VP()

        def denoiser(x_t, lam):
            return torch.stack((lam, lam.square()), dim=-1)

        actual = expectation_parameter(denoiser, x, t, vp)
        expected_mean = denoiser(x, vp.log_snr(t))
        torch.testing.assert_close(actual[:, :-1], expected_mean)
        torch.testing.assert_close(actual[:, -1], expected_mean.square().sum(dim=-1))

    def test_exact_gaussian_geodesic_matches_spline_optimization(self):
        z_a = torch.tensor([-0.8, 0.25, 0.25], dtype=torch.float64)
        z_b = torch.tensor([0.7, 0.55, 0.25], dtype=torch.float64)
        exact_curve_2d, exact_energy = exact_gaussian_geodesic_curve(z_a, z_b, n_points=128)
        result = compute_geodesic(StandardGaussianDenoiser(), z_a, z_b, n_points=128, n_controls=10, n_iter=150, lr=0.1)
        best_energy = result.energies[result.best_iteration]
        self.assertLess(abs(best_energy - exact_energy) / exact_energy, 1e-3)
        self.assertLess(abs(float(result.points[:, -1].max()) - float(exact_curve_2d[:, -1].max())), 1e-2)

        _, estimates = gaussian_curve_check()
        self.assertLess(estimates[-1][2], 1e-4)

        z1_a = torch.tensor([-1.0, 0.25], dtype=torch.float64)
        z1_b = torch.tensor([1.0, 0.25], dtype=torch.float64)
        exact_curve, exact_energy_1d = exact_gaussian_geodesic_curve(z1_a, z1_b, n_points=128)
        result_1d = compute_geodesic(StandardGaussianDenoiser(), z1_a, z1_b, n_points=128, n_controls=10, n_iter=800, lr=0.15)
        best_energy_1d = result_1d.energies[result_1d.best_iteration]
        self.assertLess(abs(best_energy_1d - exact_energy_1d) / exact_energy_1d, 1e-3)
        self.assertLess(abs(float(result_1d.points[:, -1].max()) - float(exact_curve[:, -1].max())), 1e-2)
        self.assertLess(float((result_1d.points[:, 0] - exact_curve[:, 0]).abs().max()), 2e-2)

    def test_transition_path_accepts_milestone2_signature(self):
        geodesic = torch.tensor([[-0.5, 1.0, 0.05], [0.0, 0.5, 0.2], [0.5, 0.0, 0.05]], dtype=torch.float32)

        def quadratic_potential(x):
            return 0.5 * x.square().sum(dim=-1)

        paths = transition_path(geodesic, quadratic_potential, 4, n_paths=3)
        self.assertEqual(paths.shape, (3, 3 * 4 + 1, 2))
        torch.testing.assert_close(torch.from_numpy(paths[:, 0]), geodesic[0, :-1].repeat(3, 1))


if __name__ == "__main__":
    unittest.main()
