"""Topology, backbone dihedrals, and tabulated energy grids for alanine dipeptide (ala2)."""
from dataclasses import dataclass
import json
import math
from pathlib import Path
import urllib.request

import h5py
import numpy as np
from scipy.interpolate import RectBivariateSpline
import torch

PHI_INDICES = [4, 6, 8, 14]
PSI_INDICES = [6, 8, 14, 16]
FINAL_FRAME_URL = (
    "https://raw.githubusercontent.com/rafalkarczewski/spacetime-geometry/"
    "1cbc54f2ae59b28bb2d6bc799a2c7b475d395cbb/molecular_experiments/final_frame.dat"
)


def ensure_energy_grid(path):
    """Download the tabulated (phi, psi, U) grid once from the pinned upstream commit."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(FINAL_FRAME_URL, path)
        print(f"Downloaded {path}")
    return path


@dataclass(frozen=True)
class EnergyGrid:
    """Uniform, endpoint-exclusive periodic grid stored in (phi, psi) order."""

    phi: torch.Tensor
    psi: torch.Tensor
    angles: torch.Tensor
    energies: torch.Tensor

    @property
    def shape(self):
        return len(self.phi), len(self.psi)


def load_energy_grid(path):
    """Read finite (phi, psi, U) columns on a uniform endpoint-exclusive [-pi, pi)^2 grid."""
    table = np.loadtxt(path, ndmin=2)
    # Unlike upstream energy_function_approximation.ipynb#L39-L71, infer grid dimensions.
    # The current file is 89 by 89, not 90 by 90, so hard-coding 90 creates false zero energies.
    coords = table[:, :2].copy()
    coords[np.isclose(coords, -math.pi, atol=1e-8, rtol=0)] = -math.pi
    phi, i = np.unique(coords[:, 0], return_inverse=True)
    psi, j = np.unique(coords[:, 1], return_inverse=True)
    flat = i * len(psi) + j
    phi, psi = (torch.from_numpy(axis).float() for axis in (phi, psi))
    angles = torch.cartesian_prod(phi, psi)
    return EnergyGrid(phi, psi, angles, torch.from_numpy(table[np.argsort(flat), 2].copy()).float())


def periodic_energy_spline(grid, pad=4):
    """Build a periodically padded bicubic spline on a tabulated (phi, psi, U) grid."""
    phi = np.asarray(grid.phi, dtype=np.float64)
    psi = np.asarray(grid.psi, dtype=np.float64)
    energies = np.asarray(grid.energies, dtype=np.float64).reshape(len(phi), len(psi))
    phi_ext = np.concatenate([phi[-pad:] - 2 * np.pi, phi, phi[:pad] + 2 * np.pi])
    psi_ext = np.concatenate([psi[-pad:] - 2 * np.pi, psi, psi[:pad] + 2 * np.pi])
    return RectBivariateSpline(phi_ext, psi_ext, np.pad(energies, pad, mode="wrap"), kx=3, ky=3)


def compute_dihedrals(positions, phi_indices=PHI_INDICES, psi_indices=PSI_INDICES):
    """Return signed phi and psi angles in radians, preserving the notebook convention."""
    atom_indices = [phi_indices, psi_indices]
    p0, p1, p2, p3 = positions[..., atom_indices, :].unbind(dim=-2)
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1 = b1 / torch.linalg.vector_norm(b1, dim=-1, keepdim=True).clamp_min(1e-12)
    v = b0 - (b0 * b1).sum(dim=-1, keepdim=True) * b1
    w = b2 - (b2 * b1).sum(dim=-1, keepdim=True) * b1
    x = (v * w).sum(dim=-1)
    y = (torch.linalg.cross(b1, v, dim=-1) * w).sum(dim=-1)
    return torch.atan2(y, x)


def load_topology_and_dihedrals(trajectory_file, chunk_size=10000):
    """Read the topology and backbone torsions without loading all Cartesian frames."""
    with h5py.File(trajectory_file, "r") as data:
        topology = json.loads(data["topology"][0])
        coordinates = data["coordinates"]
        angles = np.empty((len(coordinates), 2), dtype=np.float64)
        for start in range(0, len(coordinates), chunk_size):
            # Float64 chunks limit memory use and reduce torsion roundoff.
            positions = torch.from_numpy(coordinates[start:start + chunk_size]).double()
            angles[start:start + len(positions)] = compute_dihedrals(positions).numpy()
    return topology, angles


def select_representative_conformers(trajectory_file, angles, regions):
    """Select actual trajectory frames nearest the observed basin peaks in torsion space."""
    angles = np.asarray(angles, dtype=np.float64)
    structures = []
    records = []
    with h5py.File(trajectory_file, "r") as data:
        coordinates = data["coordinates"]
        for label, center in regions.items():
            target_degrees = np.asarray(center, dtype=np.float64)
            # Select observed frames without averaging or minimizing coordinates.
            offsets = np.angle(np.exp(1j * (angles - np.deg2rad(target_degrees))))
            squared_distances = np.square(offsets).sum(axis=1)
            frame_index = int(squared_distances.argmin())
            structure = coordinates[frame_index].copy()
            structures.append(structure)
            records.append({
                "label": label,
                "angles_degrees": np.rad2deg(angles[frame_index]).tolist(),
            })
    return np.stack(structures), records
