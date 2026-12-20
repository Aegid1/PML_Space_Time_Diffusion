import copy
import math
import unittest

import torch

from diffusion.denoiser import AdaptiveLogSNRSampler, Denoiser
from diffusion.schedules import VP
from diffusion.sde import ddpm_posterior, gaussian_perturbation
from diffusion.train import denoising_weight, edm_denoising_error, train_loop, weighted_denoising_error


class TestDenoiser(unittest.TestCase):
    def test_log_snr_and_vp_marginals(self):
        t = torch.linspace(0.001, 1, 21, dtype=torch.float64)
        for vp in (VP(), VP(beta_min=0), VP(beta_min=0.1, beta_max=0.1)):
            lam = vp.log_snr(t)
            torch.testing.assert_close(vp.log_mean_coeff(t).exp().square(), torch.sigmoid(lam))
            torch.testing.assert_close(vp.variance(t), torch.sigmoid(-lam))

    def test_ddpm_posterior_matches_gaussian_conditioning(self):
        x = torch.tensor([[2.0, -3.0]], dtype=torch.float64)
        clean = torch.tensor([[-1.0, 0.5]], dtype=torch.float64)
        alpha, previous_alpha = x.new_tensor([0.3, 0.85])
        variance, previous_variance = 1 - alpha.square(), 1 - previous_alpha.square()
        mean, std = ddpm_posterior(x, clean, alpha.log(), variance, previous_alpha.log(), previous_variance)
        prior_mean = previous_alpha * clean
        cross_covariance = previous_variance * alpha / previous_alpha
        gain = cross_covariance / variance
        expected_mean = prior_mean + gain * (x - alpha * clean)
        expected_std = (previous_variance - gain * cross_covariance).sqrt()
        torch.testing.assert_close(mean, expected_mean)
        torch.testing.assert_close(std, expected_std)
        noise = x.new_tensor([[0.7, -0.5]])
        sample, used_noise, used_std = gaussian_perturbation(mean, std, noise=noise)
        torch.testing.assert_close(sample, expected_mean + expected_std * noise)
        self.assertIs(used_noise, noise)
        self.assertIs(used_std, std)

    def test_adaptive_sampler_combines_probes_and_corrects_proposal(self):
        sampler = AdaptiveLogSNRSampler(-2, 2, bins=2, decay=0)
        sampler.update(torch.tensor([-1.0, -0.5, 0.2]), torch.tensor([1.0, 3.0, 8.0]))
        torch.testing.assert_close(sampler.p, torch.tensor([2.0, 8.0]))
        histogram = sampler.histogram()
        self.assertAlmostEqual(sum(histogram["probabilities"]), 1)
        lam, correction = sampler.sample(8000, torch.Generator().manual_seed(7))
        self.assertGreater((lam >= 0).float().mean().item(), 0.75)
        self.assertAlmostEqual((correction * lam).mean().item(), 0, places=3)
        self.assertAlmostEqual((correction * lam.square()).mean().item(), 4 / 3, places=3)

    def test_energy_objective_uses_unwrapped_noisy_inputs(self):
        clean = torch.tensor([[2.9, -2.9]])
        noise = torch.tensor([[5.0, -5.0]])
        lam = torch.tensor([0.0])

        def model(x, l):
            torch.testing.assert_close(x, (clean + noise) / math.sqrt(2))
            self.assertTrue((x.abs() > math.pi).all())
            return torch.zeros_like(x)

        expected = denoising_weight(lam) * clean.square().sum(-1)
        torch.testing.assert_close(weighted_denoising_error(model, clean, lam, noise), expected)

    def test_denoiser_architecture_and_forward_shapes(self):
        default_model = Denoiser()
        self.assertEqual(sum(p.numel() for p in default_model.parameters()), 99074)
        model = Denoiser(hidden_size=16, hidden_layers=1, emb_size=8).double()
        x = torch.tensor([[2.0, -3.0], [-4.0, 3.5]], dtype=torch.float64)
        out_vec = model(x, torch.tensor([-12.0, 12.0], dtype=torch.float64))
        out_scalar = model(x, torch.tensor(0.5, dtype=torch.float64))
        self.assertEqual(out_vec.shape, (2, 2))
        self.assertEqual(out_scalar.shape, (2, 2))
        self.assertTrue(torch.isfinite(out_vec).all())

    def test_train_loop_is_deterministic_and_updates_adaptive_schedule(self):
        torch.manual_seed(7)
        model_a = Denoiser(hidden_size=16, hidden_layers=1, emb_size=8)
        model_b = copy.deepcopy(model_a)
        samples = torch.randn(32, 2)
        settings = dict(epochs=3, batch_size=12, schedule_warmup=0, schedule_interval=2, seed=42)
        fit_a = train_loop(
            samples,
            weighted_denoising_error,
            model=model_a,
            optimizer=torch.optim.AdamW(model_a.parameters(), lr=1e-3),
            **settings,
        )
        fit_b = train_loop(
            samples,
            weighted_denoising_error,
            model=model_b,
            optimizer=torch.optim.AdamW(model_b.parameters(), lr=1e-3),
            **settings,
        )
        self.assertEqual(len(fit_a["train"]), 3)
        self.assertTrue(all(math.isfinite(x) for x in fit_a["train"]))
        self.assertEqual(fit_a["train"], fit_b["train"])
        self.assertEqual(model_a.noise_schedule.histogram(), model_b.noise_schedule.histogram())
        self.assertFalse(torch.equal(model_a.noise_schedule.p, torch.ones_like(model_a.noise_schedule.p)))
        for param_a, param_b in zip(model_a.parameters(), model_b.parameters()):
            torch.testing.assert_close(param_a, param_b, atol=0, rtol=0)

    def test_sampling_local_rng_and_canonical_angles(self):
        class ConstantDenoiser(Denoiser):
            def forward(self, x, lam):
                return x.new_tensor([4.0, -4.0]).expand_as(x)

        model = ConstantDenoiser(hidden_size=16, hidden_layers=1, emb_size=8)
        rng_state = torch.get_rng_state()
        raw = model.sample(4, 10, wrap=False)
        wrapped = model.sample(4, 10)
        torch.testing.assert_close(raw, torch.tensor([4.0, -4.0]).expand_as(raw))
        torch.testing.assert_close(wrapped, torch.tensor([4.0 - 2 * math.pi, -4.0 + 2 * math.pi]).expand_as(wrapped))
        torch.testing.assert_close(torch.get_rng_state(), rng_state)

    def test_ancestral_sampler_with_analytic_gaussian_denoiser(self):
        class GaussianDenoiser(Denoiser):
            def forward(self, x, lam):
                return torch.sigmoid(lam).sqrt() * x

        model = GaussianDenoiser(hidden_size=8, hidden_layers=1, emb_size=8)
        samples = model.sample(12000, 256, seed=7, wrap=False)
        torch.testing.assert_close(samples.mean(dim=0), torch.zeros(2), atol=0.035, rtol=0)
        torch.testing.assert_close(samples.std(dim=0), torch.ones(2), atol=0.05, rtol=0)

    def test_edm_denoiser_architecture_scalings_training_and_sampling(self):
        default_edm = Denoiser(sigma_data=1.0)
        self.assertEqual(sum(p.numel() for p in default_edm.parameters()), 99074)
        c_in_hi, c_skip_hi, c_out_hi = default_edm.scalings(torch.tensor([12.0]))
        c_in_lo, c_skip_lo, c_out_lo = default_edm.scalings(torch.tensor([-12.0]))
        self.assertAlmostEqual(float(c_skip_hi), 1.0, places=4)
        self.assertLess(float(c_out_hi), 1e-2)
        self.assertLess(float(c_skip_lo), 1e-2)
        self.assertAlmostEqual(float(c_out_lo), 1.0, places=4)
        self.assertAlmostEqual(float(c_in_lo), 1.0, places=4)

        torch.manual_seed(7)
        edm = Denoiser(hidden_size=16, hidden_layers=1, emb_size=8, sigma_data=1.5)
        clean = torch.randn(4, 2)
        noise = torch.randn(4, 2)
        lam = torch.linspace(-4.0, 4.0, 4)
        alpha = torch.sigmoid(lam).sqrt()
        sigma = torch.sigmoid(-lam).sqrt()
        noisy = alpha[:, None] * clean + sigma[:, None] * noise
        _, _, c_out = edm.scalings(lam)
        expected_err = (edm(noisy, lam) - clean).square().sum(dim=-1) / c_out.square()
        torch.testing.assert_close(edm_denoising_error(edm, clean, lam, noise), expected_err)

        samples = torch.randn(32, 2)
        optimizer = torch.optim.AdamW(edm.parameters(), lr=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=3)
        history = train_loop(
            samples,
            edm_denoising_error,
            epochs=3,
            batch_size=12,
            model=edm,
            optimizer=optimizer,
            seed=44,
            adaptive_schedule=False,
            scheduler=scheduler,
        )
        self.assertEqual(len(history["train"]), 3)
        self.assertTrue(all(math.isfinite(x) for x in history["train"]))
        torch.testing.assert_close(edm.noise_schedule.p, torch.ones_like(edm.noise_schedule.p))

        reloaded = Denoiser(hidden_size=16, hidden_layers=1, emb_size=8, sigma_data=1.5)
        reloaded.load_state_dict(edm.state_dict())
        for key, value in edm.state_dict().items():
            torch.testing.assert_close(reloaded.state_dict()[key], value, atol=0, rtol=0)

        rng_state = torch.get_rng_state()
        out_a = edm.sample(8, 10, seed=9, wrap=True, batch_size=4)
        out_b = edm.sample(8, 10, seed=9, wrap=True, batch_size=4)
        torch.testing.assert_close(out_a, out_b)
        torch.testing.assert_close(torch.get_rng_state(), rng_state)
        self.assertEqual(out_a.shape, (8, 2))
        self.assertTrue(((out_a >= -math.pi) & (out_a < math.pi)).all())


if __name__ == "__main__":
    unittest.main()
