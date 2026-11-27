"""Generate the Müller--Brown training trajectory."""
from dataclasses import asdict
import json
from pathlib import Path

import h5py
import torch

from mueller_brown.mueller_brown_potential import mueller_brown_force
from simulation.langevin import LangevinConfig, langevin_integrator, save_trajectory


def generate_data(output_dir, train_steps=5000000, burn_in=0, save_every=50):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    config = LangevinConfig(dt=0.005, n_steps=train_steps, kT=23.0, gamma=1.0, mass=0.5, seed=0, save_every=save_every)
    torch.manual_seed(config.seed)
    x0 = torch.tensor([[-0.55828035, 1.44169]], dtype=torch.float32)
    v0 = (config.kT / config.mass) ** 0.5 * torch.randn_like(x0)
    samples = langevin_integrator(x0, v0, mueller_brown_force, config, burn_in=burn_in)
    path = output_dir / "traj0.h5"
    save_trajectory(path, samples, config, x0, v0, burn_in=burn_in, burn_in_applied=True)
    with h5py.File(path, "a") as data:
        data.attrs["integration_dtype"] = "float32"
        data.attrs["integrator"] = "underdamped Langevin BAOAB"
    protocol = {path.name: asdict(config)}
    print(f"Saved {len(samples)} configurations to {path}")
    (output_dir / "simulation_protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    generate_data(root / "data" / "mueller_brown")
