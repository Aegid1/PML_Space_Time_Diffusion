from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from torch.optim import AdamW
from torch.utils.data import DataLoader
from pml_model.data import DATA_DIR, HDF5Dataset, load_datasets
from pml_model.model import Model
from pml_model.vp import VP

vp = VP()
SEED = 42


def perturb(t, data, noise=None):
    """
    Perturb the data x(0) using the forward SDE to get x(t).

    Returns:
        x_t: noisy sample
        noise: sampled noise
        std: standard deviation at time t
    """
    noise = torch.randn_like(data) if noise is None else noise
    mean, std = vp.marginal_prob(data, t)
    return mean + std * noise, noise, std


def errors(noise, score, std):
    return noise + std * score


def diffusion_loss_fn(batch, ts, model):
    batch = batch.reshape(len(batch), -1)
    x_t, noise, std = perturb(ts, batch)
    score = model(x_t, ts)
    e = errors(noise, score, std)
    return torch.mean(e**2)


def load_data(dataset="aldp", transformation=None, n_train=None, n_test=None, root=DATA_DIR):
    """Return lazy training and test generators."""
    train_data, test_data = load_datasets(dataset, transformation, n_train, n_test, root, validation_transformation=transformation)

    def generate(data):
        try:
            for index in range(len(data)):
                yield data[index]
        finally:
            data.close()

    return generate(train_data), generate(test_data)


def train_loop(data, loss_fn, epochs, BS, model, optimizer, validation_data=None):
    """Train from lazy datasets or tensors; validation uses fixed-noise DSM."""
    losses, validation_losses = [], []
    parameter = next(model.parameters())
    # Fetch and transform samples each epoch without caching the full trajectory.
    # Keep partial batches and weight their losses by size so no frames are silently discarded.
    train_loader = data if isinstance(data, DataLoader) else DataLoader(data, batch_size=BS, shuffle=True, drop_last=False)
    validation_loader = None if validation_data is None else validation_data if isinstance(validation_data, DataLoader) else DataLoader(validation_data, batch_size=BS, shuffle=False)

    for _ in tqdm(range(epochs)):
        model.train()
        epoch_loss, n_values = 0.0, 0
        for batch in train_loader:
            batch = batch.to(device=parameter.device, dtype=parameter.dtype)
            optimizer.zero_grad()
            ts = torch.rand(len(batch), 1, device=batch.device, dtype=batch.dtype) * (1 - 1e-5) + 1e-5
            loss = loss_fn(batch, ts, model)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * batch.numel()
            n_values += batch.numel()

        losses.append(epoch_loss / n_values)
        if validation_loader is None:
            continue
        
        model.eval()
        # Reuse the same validation times and noise each epoch.
        validation_rng = torch.Generator(device=parameter.device).manual_seed(SEED + 1)
        validation_loss, n_values = 0.0, 0
        for batch in validation_loader:
            batch = batch.to(device=parameter.device, dtype=parameter.dtype)
            batch = batch.reshape(len(batch), -1)
            validation_t = torch.rand(len(batch), 1, device=batch.device, dtype=batch.dtype, generator=validation_rng) * (1 - 1e-5) + 1e-5
            validation_noise = torch.randn(batch.shape, device=batch.device, dtype=batch.dtype, generator=validation_rng)
            validation_x, validation_noise, std = perturb(validation_t, batch, noise=validation_noise)
            # Input gradients are required by the energy-based score even during evaluation.
            with torch.enable_grad():
                score = model(validation_x.detach(), validation_t, create_graph=False)
            loss = torch.mean(errors(validation_noise, score, std) ** 2)
            validation_loss += loss.item() * batch.numel()
            n_values += batch.numel()
        validation_losses.append(validation_loss / n_values)

    model.train()

    return {"train": losses, "validation": validation_losses}


def train(data_dir, epochs=180, batch_size=128):
    torch.manual_seed(42)
    data = HDF5Dataset(data_dir / "traj0.h5")
    model = Model(dim=2, hidden_dim=92, n_layers=3)
    optimizer = AdamW(model.parameters(), lr=3e-4)
    try:
        train_loop(data, diffusion_loss_fn, epochs, batch_size, model, optimizer)
    finally:
        data.close()
    torch.save(model.state_dict(), data_dir / "model.pt")
    return model


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data" / "mueller_brown"
    torch.set_num_threads(1)
    model = train(data_dir)
    data = HDF5Dataset(data_dir / "traj0.h5")
    n_samples = len(data)
    data.close()
    generated = model.sample(n_samples, num_steps=1000, seed=42).detach()
    np.save(data_dir / "figure_generated_samples.npy", generated.numpy())
    print(f"Saved {data_dir / 'model.pt'}")
    print(f"Saved {data_dir / 'figure_generated_samples.npy'}")

