"""Recompute the stored alanine dipeptide energies and forces with BGMol/OpenMM."""
from pathlib import Path

import h5py
import numpy as np
import openmm as mm
from openmm import unit
from bgmol.systems import MiniPeptide


def check_consistency(data_root, n_per_stratum=128):
    """Print energy and force-component MAEs over time-spaced and energy-quantile frames."""
    data_root = Path(data_root)
    MiniPeptide.url = MiniPeptide.url.replace("http://", "https://", 1)
    molecule = MiniPeptide("A", solvated=False, constraints=None, root=str(data_root), download=False)
    platform = mm.Platform.getPlatformByName("Reference")
    integrator = mm.VerletIntegrator(0.001 * unit.picosecond)
    context = mm.Context(molecule.system, integrator, platform)
    trajectory = data_root / "AImplicitUnconstrained" / "traj0.h5"
    with h5py.File(trajectory, "r") as handle:
        assert handle["coordinates"].attrs["units"].decode() == "nanometers"
        assert handle["potentialEnergy"].attrs["units"].decode() == "kilojoules_per_mole"
        assert handle["forces"].attrs["units"].decode() == "kilojoules_per_mole/nanometers"
        energies = np.asarray(handle["potentialEnergy"][:], dtype=np.float64)
        n_per_stratum = min(n_per_stratum, len(energies))
        time_indices = np.rint(np.linspace(0, len(energies) - 1, n_per_stratum)).astype(int)
        energy_order = np.argsort(energies, kind="stable")
        energy_indices = energy_order[np.rint(np.linspace(0, len(energies) - 1, n_per_stratum)).astype(int)]
        indices = np.unique(np.concatenate([time_indices, energy_indices]))
        reevaluated_energy = np.empty(len(indices))
        force_absolute_error = 0.0
        force_components = 0
        for j, index in enumerate(indices):
            coordinates = np.asarray(handle["coordinates"][index], dtype=np.float64)
            context.setPositions(coordinates * unit.nanometer)
            state = context.getState(getEnergy=True, getForces=True)
            reevaluated_energy[j] = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
            force = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
            stored_force = np.asarray(handle["forces"][index], dtype=np.float64)
            force_absolute_error += np.sum(np.abs(force - stored_force))
            force_components += force.size
    energy_mae = float(np.mean(np.abs(reevaluated_energy - energies[indices])))
    force_mae = float(force_absolute_error / force_components)
    print(f"Energy MAE: {energy_mae:.6e} kJ/mol")
    print(f"Force MAE: {force_mae:.6e} kJ/mol/nm")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    check_consistency(root / "data" / "aldp")
