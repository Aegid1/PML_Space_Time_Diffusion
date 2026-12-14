"""Milestone 2: spacetime geometry check, alanine denoiser, geodesics and transition paths, report figures."""
import numpy as np

from milestones.paths import aldp_data, missing, results



def run(force=False):
    """Reproduce all Milestone-2 results in results/milestone2. Uses the Milestone-1 Müller–Brown model (trained if
    missing). Finished steps are reused unless force, so re-running only re-plots the figures."""
    from milestones.milestone1.mueller_brown import ensure_data_and_model
    from milestones.milestone2 import alanine_dipeptide, geodesics
    from milestones.milestone2.report_figures import make_report_figures
    from geometry.reference import run_geometry

    output = results("milestone2")
    data_dir = ensure_data_and_model()
    run_geometry(output / "geometry")                                              # Gaussian check of the curve energy

    alanine_dir = output / "alanine"
    if force or missing(alanine_dir / "energy.pt", alanine_dir / "denoiser_edm.pt"):
        energy_grid = alanine_dipeptide.ensure_energy_grid(aldp_data() / "final_frame.dat")   # path, downloaded if missing
        alanine_dipeptide.run_alanine(energy_grid, alanine_dir)

    if force or missing(output / "geodesics.pt"):
        geodesic_results = geodesics.compute(data_dir, alanine_dir, output, geodesics.SETTINGS)
    else:
        geodesic_results = geodesics.load(output)
    angles = np.load(alanine_dir / "alanine_samples.npz")["train"]        # RELD samples of the vacuum surrogate at 300 K
    geodesics.write_ablation_table(geodesic_results, output)
    make_report_figures(geodesic_results, angles, alanine_dir, output / "figures")