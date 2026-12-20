import io
import math
import unittest

import numpy as np
import torch
from torch import nn

from ala2.data import load_energy_grid
from ala2.plotting import ramachandran_histogram
from ala2.potential import (
    EnergyMLP,
    boltzmann_grid_distribution,
    energy_fit_diagnostics,
    equilibrium_diagnostics,
    find_downhill_basins,
    fit_energy_surrogate,
    nearest_cell_indices,
    tabulated_grid_distribution,
)
from simulation.metrics import probability_metrics
from simulation.overdamped import (
    sample_langevin,
    sample_parallel_tempering,
    uniform_grid_initial_positions,
    wrap_angles,
)


class TwoWells(nn.Module):
    def forward(self, x):
        return torch.cos(2 * x[..., 0]) - x[..., 1].cos()


def tabulated_wells(n):
    phi, psi = np.meshgrid(np.linspace(-math.pi, math.pi, n, endpoint=False), np.linspace(-math.pi, math.pi, n, endpoint=False), indexing="ij")
    values = np.stack((phi, psi, np.cos(2 * phi) - np.cos(psi)), axis=-1).reshape(-1, 3)
    stream = io.StringIO()
    np.savetxt(stream, values[::-1], header="phi psi U")
    stream.seek(0)
    return load_energy_grid(stream)


class SurrogateTests(unittest.TestCase):
    def test_grid_size_and_phi_psi_order_are_inferred(self):
        grid = tabulated_wells(12)
        self.assertEqual(grid.shape, (12, 12))
        torch.testing.assert_close(grid.angles, torch.cartesian_prod(grid.phi, grid.psi))
        torch.testing.assert_close(grid.energies, TwoWells()(grid.angles), atol=5e-7, rtol=0)

    def test_energy_mlp_maps_angle_pairs_to_scalars(self):
        model = EnergyMLP().double()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 4417)
        args = torch.tensor([[-1.2, 0.21], [0.4, 1.1], [-0.32, -2.5]], dtype=torch.double, requires_grad=True)
        energy = model(args)
        force, = torch.autograd.grad(-energy.sum(), args)
        self.assertEqual(energy.shape, (3,))
        self.assertTrue(torch.isfinite(force).all())
        grid_start = uniform_grid_initial_positions(side=4)
        self.assertEqual(grid_start.shape, (16, 2))
        self.assertTrue(((grid_start >= -math.pi) & (grid_start < math.pi)).all())

    def test_fit_converges_and_reports_full_grid_diagnostics(self):
        grid = tabulated_wells(16)
        model, history = fit_energy_surrogate(grid, epochs=120, lr=0.005)
        diagnostics = energy_fit_diagnostics(model, grid)
        self.assertEqual(history["n_train"], 256)
        self.assertEqual(len(history["train"]), 120)
        self.assertLess(history["train"][-1], history["train"][0])
        self.assertLess(diagnostics["rmse"], 0.2)
        with torch.no_grad():
            expected_mse = float((model(grid.angles) - grid.energies).square().mean())
        self.assertAlmostEqual(diagnostics["rmse"] ** 2, expected_mse, places=7)
        self.assertTrue(math.isfinite(diagnostics["border_rmse"]) and math.isfinite(diagnostics["interior_rmse"]))

    def test_langevin_uses_negative_gradient_and_periodic_wrapping(self):
        start = torch.tensor([[math.pi + 0.2, 0.3]])
        dt = 0.001
        generator = torch.Generator().manual_seed(7)
        angle = wrap_angles(start)
        force = torch.stack((2 * (2 * angle[..., 0]).sin(), -angle[..., 1].sin()), dim=-1)
        expected = wrap_angles(angle + dt * force + math.sqrt(2 * dt) * torch.randn(start.shape, generator=generator))
        result = sample_langevin(TwoWells(), initial=start, n_rounds=1, steps_per_round=1, dt=dt, seed=7)
        torch.testing.assert_close(result.samples, expected)
        self.assertEqual(result.energy_evaluations, 1)

    def test_kT_scales_langevin_drift_and_boltzmann_weights(self):
        start = torch.tensor([[math.pi + 0.2, 0.3]])
        dt, kT = 0.001, 1.5
        generator = torch.Generator().manual_seed(7)
        angle = wrap_angles(start)
        force = torch.stack((2 * (2 * angle[..., 0]).sin(), -angle[..., 1].sin()), dim=-1)
        expected = wrap_angles(angle + dt * (force / kT) + math.sqrt(2 * dt) * torch.randn(start.shape, generator=generator))
        result = sample_langevin(TwoWells(), initial=start, n_rounds=1, steps_per_round=1, dt=dt, kT=kT, seed=7)
        torch.testing.assert_close(result.samples, expected)

        class TiltedTwoWells(nn.Module):
            def forward(self, x):
                return torch.cos(2 * x[..., 0]) - x[..., 1].cos() + 0.3 * torch.sin(x[..., 0])

        grid = tabulated_wells(32)
        tilted = TiltedTwoWells()
        unscaled = equilibrium_diagnostics(tilted, grid, result, kT=1.0)
        scaled = equilibrium_diagnostics(tilted, grid, result, kT=kT)
        self.assertEqual(len(scaled["boltzmann_weights"]), 2)
        expected_probs = torch.softmax(-tilted(grid.angles).to(scaled["boltzmann_weights"].dtype) / kT, dim=0)
        expected_weights = torch.bincount(scaled["basin_labels"].ravel(), weights=expected_probs, minlength=2).sort(descending=True).values
        torch.testing.assert_close(scaled["boltzmann_weights"], expected_weights)
        self.assertLess(float(scaled["boltzmann_weights"][0]), float(unscaled["boltzmann_weights"][0]))
        with self.assertRaises(ValueError):
            sample_langevin(TwoWells(), kT=0.0)

    def test_basin_diagnostics_recognize_symmetric_periodic_wells(self):
        model = TwoWells()
        result = sample_langevin(model, n_chains=256, n_rounds=3, steps_per_round=25, burn_in=10)
        diagnostics = equilibrium_diagnostics(model, tabulated_wells(32), result)
        weights = diagnostics["boltzmann_weights"]
        torch.testing.assert_close(weights, torch.tensor([0.5, 0.5], dtype=weights.dtype), atol=0.01, rtol=0)
        torch.testing.assert_close(diagnostics["langevin_steps"], torch.tensor([35, 60, 85]))
        metrics = probability_metrics(weights.numpy(), diagnostics["cumulative_fractions"][-1].numpy())
        self.assertLess(metrics["js_divergence_nats"], 0.02)
        self.assertLess(metrics["pmf_weighted_mse_kbt_squared"], 0.15)
        ref = boltzmann_grid_distribution(model, kT=1.0, bins=16)
        self.assertEqual(ref.shape, (16, 16))
        self.assertAlmostEqual(float(ref.sum()), 1.0, places=12)
        tab_grid = tabulated_wells(32)
        tab_native = tabulated_grid_distribution(tab_grid, kT=1.0)
        self.assertEqual(tab_native.shape, (32, 32))
        expected_native = torch.softmax(-tab_grid.energies.double(), dim=0).numpy().reshape(32, 32)
        np.testing.assert_allclose(tab_native, expected_native, rtol=1e-12, atol=1e-15)
        self.assertEqual(probability_metrics(ref, ref), {"js_divergence_nats": 0.0, "pmf_weighted_mse_kbt_squared": 0.0})
        self.assertEqual(result.energy_evaluations, 85 * 256)
        self.assertTrue(((result.samples >= -math.pi) & (result.samples < math.pi)).all())

    def test_basin_diagnostics_partition_tabulated_grid_with_surrogate_weights(self):
        class PerturbedTwoWells(nn.Module):
            def forward(self, x):
                base = torch.cos(2 * x[..., 0]) - x[..., 1].cos()
                d_phi = torch.atan2(torch.sin(x[..., 0]), torch.cos(x[..., 0]))
                d_psi = torch.atan2(torch.sin(x[..., 1] - math.pi), torch.cos(x[..., 1] - math.pi))
                spurious_dip = -0.6 * torch.exp(-((d_phi**2 + d_psi**2) / (2 * 0.2**2)))
                tilt = 0.3 * torch.sin(x[..., 0])
                return base + spurious_dip + tilt

        grid = tabulated_wells(32)
        perturbed_model = PerturbedTwoWells()
        result = sample_langevin(perturbed_model, n_chains=128, n_rounds=2, steps_per_round=10, burn_in=5)
        diagnostics = equilibrium_diagnostics(perturbed_model, grid, result)
        weights = diagnostics["boltzmann_weights"]
        self.assertEqual(len(weights), 2)
        expected_probs = torch.softmax(-perturbed_model(grid.angles).to(weights.dtype), dim=0)
        labels = diagnostics["basin_labels"].ravel()
        expected_weights = torch.bincount(labels, weights=expected_probs, minlength=2).sort(descending=True).values
        torch.testing.assert_close(weights, expected_weights)
        self.assertGreater(float((weights - 0.5).abs().max()), 0.05)

    def test_find_downhill_basins_merges_shallow_basins_below_barrier(self):
        grid = tabulated_wells(32)
        energy = grid.energies.reshape(grid.shape).numpy().copy()
        phi, psi = np.meshgrid(grid.phi.numpy(), grid.psi.numpy(), indexing="ij")
        d_phi = np.arctan2(np.sin(phi), np.cos(phi))
        d_psi = np.arctan2(np.sin(psi - math.pi), np.cos(psi - math.pi))
        energy -= 1.2 * np.exp(-((d_phi**2 + d_psi**2) / (2 * 0.25**2)))
        spacing = tuple(2 * math.pi / n for n in grid.shape)
        raw_centers, _ = find_downhill_basins(energy, *spacing, min_barrier=0.0)
        merged_centers, merged_labels = find_downhill_basins(energy, *spacing, min_barrier=1.0)
        self.assertEqual(len(raw_centers), 3)
        self.assertEqual(len(merged_centers), 2)
        self.assertEqual(set(merged_labels.tolist()), {0, 1})

    def test_nearest_cell_indices_wraps_periodically_for_numpy_and_torch(self):
        points_np = np.array([[-np.pi, np.pi], [np.pi - 1e-6, -np.pi + 1e-6], [0.0, 0.0]])
        i_np, j_np = nearest_cell_indices(points_np, (89, 89))
        i_t, j_t = nearest_cell_indices(torch.from_numpy(points_np), (89, 89))
        np.testing.assert_array_equal(i_np, i_t.numpy())
        np.testing.assert_array_equal(j_np, j_t.numpy())
        self.assertEqual((int(i_np[0]), int(j_np[0])), (0, 0))
        self.assertEqual((int(i_np[1]), int(j_np[1])), (0, 0))

    def test_histogram_matches_periodic_cell_centered_grid(self):
        samples = np.random.default_rng(42).uniform(-np.pi, np.pi, (500, 2))
        samples[0] = [-np.pi, np.pi]
        histogram89, phi89, psi89 = ramachandran_histogram(samples)
        self.assertEqual(histogram89.shape, (89, 89))
        self.assertAlmostEqual(float(histogram89.sum()), 1.0, places=12)
        spacing = 2 * np.pi / 89
        phi_idx = np.floor((samples[:, 0] + np.pi) / spacing + 0.5).astype(np.int64) % 89
        psi_idx = np.floor((samples[:, 1] + np.pi) / spacing + 0.5).astype(np.int64) % 89
        self.assertEqual((phi_idx[0], psi_idx[0]), (0, 0))
        expected89 = np.zeros((89, 89), dtype=np.float64)
        np.add.at(expected89, (phi_idx, psi_idx), 1.0)
        np.testing.assert_array_equal(histogram89, expected89 / len(samples))
        np.testing.assert_allclose(phi89, -np.pi + (np.arange(90) - 0.5) * spacing)
        np.testing.assert_array_equal(phi89, psi89)

    def test_parallel_tempering_validation_reproducibility_and_high_barrier_equilibrium(self):
        with self.assertRaises(ValueError):
            sample_parallel_tempering(TwoWells(), kT=0.0)
        with self.assertRaises(ValueError):
            sample_parallel_tempering(TwoWells(), n_replicas=1)
        with self.assertRaises(ValueError):
            sample_parallel_tempering(TwoWells(), max_temp_ratio=1.0)
        with self.assertRaises(ValueError):
            sample_parallel_tempering(TwoWells(), swap_every=0)

        class HighBarrierTiltedTwoWells(nn.Module):
            def forward(self, x):
                return 8.0 * (torch.cos(2 * x[..., 0]) - x[..., 1].cos() + 0.15 * torch.sin(x[..., 0]))

        model = HighBarrierTiltedTwoWells()
        res_a = sample_parallel_tempering(
            model, n_chains=128, n_replicas=6, n_rounds=40, steps_per_round=20, burn_in=300, dt=0.002, max_dt=0.005, kT=1.0, max_temp_ratio=16.0, swap_every=2, seed=17
        )
        res_b = sample_parallel_tempering(
            model, n_chains=128, n_replicas=6, n_rounds=40, steps_per_round=20, burn_in=300, dt=0.002, max_dt=0.005, kT=1.0, max_temp_ratio=16.0, swap_every=2, seed=17
        )
        torch.testing.assert_close(res_a.rounds, res_b.rounds)
        self.assertEqual(res_a.rounds.shape, (40, 128, 2))
        self.assertTrue(((res_a.samples >= -math.pi) & (res_a.samples < math.pi)).all())
        self.assertEqual(res_a.energy_evaluations, (300 + 40 * 20) * 128 * 6)
        self.assertTrue(((res_a.swap_acceptance_rates >= 0.0) & (res_a.swap_acceptance_rates <= 1.0)).all())
        self.assertAlmostEqual(float(res_a.temperatures[0]), 1.0, places=5)
        self.assertAlmostEqual(float(res_a.temperatures[-1]), 16.0, places=5)

        diagnostics = equilibrium_diagnostics(model, tabulated_wells(32), res_a, kT=1.0)
        metrics = probability_metrics(diagnostics["boltzmann_weights"].numpy(), diagnostics["cumulative_fractions"][-1].numpy())
        self.assertLess(metrics["js_divergence_nats"], 0.015)
        self.assertLess(metrics["pmf_weighted_mse_kbt_squared"], 0.12)

    def test_parallel_tempering_slice_matches_burn_in_run(self):
        model = TwoWells()
        full = sample_parallel_tempering(model, n_chains=16, n_replicas=3, n_rounds=4, steps_per_round=5, burn_in=0, seed=7)
        burned = sample_parallel_tempering(model, n_chains=16, n_replicas=3, n_rounds=2, steps_per_round=5, burn_in=10, seed=7)
        torch.testing.assert_close(full.rounds[2:], burned.rounds, rtol=0, atol=0)
        torch.testing.assert_close(full.initial, burned.initial, rtol=0, atol=0)
        self.assertEqual(full.energy_evaluations, burned.energy_evaluations)


if __name__ == "__main__":
    unittest.main()
