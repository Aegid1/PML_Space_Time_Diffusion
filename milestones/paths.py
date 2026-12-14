"""Locations of data, trained models and results, shared by all milestones.

    data/mueller_brown/       traj0.h5, model.pt, figure_generated_samples.npy  (Milestone 1)
    data/aldp/                AImplicitUnconstrained/traj0.h5, A.pdb, final_frame.dat
    results/milestone1/       metrics.json, figures/
    results/milestone2/       geometry/, alanine/ (energy.pt, denoiser_edm.pt), geodesics.pt, figures/

"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINAL_FRAME_URL = ("https://raw.githubusercontent.com/rafalkarczewski/spacetime-geometry/"
                   "1cbc54f2ae59b28bb2d6bc799a2c7b475d395cbb/molecular_experiments/final_frame.dat")


def mueller_brown_data():
    return ROOT / "data" / "mueller_brown"


def aldp_data():
    return ROOT / "data" / "aldp"


def results(milestone):
    return ROOT / "results" / milestone


def missing(*files):
    """True if any of the files does not exist (used to skip finished steps)."""
    return any(not Path(file).exists() for file in files)
