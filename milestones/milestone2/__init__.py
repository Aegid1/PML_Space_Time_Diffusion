"""Milestone 2: spacetime geometry check, alanine denoiser, geodesics and transition paths, report figures."""
from milestones.paths import aldp_data, missing, results


def run(force=False):
    """Reproduce all Milestone-2 results in results/milestone2. Uses the Milestone-1 Müller–Brown model (trained if
    missing). Finished steps are reused unless force, so re-running only re-plots the figures."""
    from alanine_dipeptide.data import load_topology_and_dihedrals
    from alanine_dipeptide.prepare import download_aldp
    from milestones.milestone1.mueller_brown import ensure_data_and_model
    from milestones.milestone2 import alanine_dipeptide, geodesics
    from milestones.milestone2.report_figures import make_report_figures
    from geometry.reference import run_geometry

    output = results("milestone2")
    data_dir = ensure_data_and_model()
    run_geometry(output / "geometry")                                              # Gaussian check of the curve energy

    alanine_dir = output / "alanine"
    if force or missing(alanine_dir / "energy.pt", alanine_dir / "denoiser.pt"):
        energy_grid = alanine_dipeptide.ensure_energy_grid(aldp_data() / "final_frame.dat")
        alanine_dipeptide.run_alanine(energy_grid, alanine_dir)

    if force or missing(output / "geodesics.pt"):
        geodesic_results = geodesics.compute(data_dir, alanine_dir, output, geodesics.SETTINGS)
    else:
        geodesic_results = geodesics.load(output)
    angles = load_topology_and_dihedrals(download_aldp(aldp_data()))[1]
    make_report_figures(geodesic_results, angles, alanine_dir, output / "figures")
