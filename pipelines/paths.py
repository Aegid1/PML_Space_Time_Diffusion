"""Locations of data, trained models, and results shared across pipelines.

    data/mueller_brown/       traj0.h5, model.pt, figure_generated_samples.npy
    data/ala2/                AImplicitUnconstrained/traj0.h5, A.pdb, final_frame.dat
    results/milestone1/       metrics.json, figures/
    results/milestone2/       geometry/, ala2/, geodesics.pt, ablation.tex, figures/
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def mueller_brown_data():
    return ROOT / "data" / "mueller_brown"


def ala2_data():
    return ROOT / "data" / "ala2"


def results(milestone):
    return ROOT / "results" / milestone


def missing(*files):
    """True if any of the files does not exist (used to skip finished steps)."""
    return any(not Path(file).exists() for file in files)
