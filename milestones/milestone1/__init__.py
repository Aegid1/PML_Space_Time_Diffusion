"""Milestone 1: Müller–Brown MD data, energy-based score model, metrics and figures; alanine dipeptide overview."""
from milestones.paths import aldp_data, results


def run(force=False):
    """Reproduce all Milestone-1 results in results/milestone1 (existing data and models are reused unless force)."""
    from milestones.milestone1.alanine_dipeptide import generate_figure
    from milestones.milestone1.mueller_brown import ensure_data_and_model, run_figures, run_metrics

    output = results("milestone1")
    data_dir = ensure_data_and_model(force)
    run_metrics(data_dir, output)
    run_figures(data_dir, output / "figures")
    generate_figure(aldp_data(), output / "figures" / "alanine_dipeptide_overview")
