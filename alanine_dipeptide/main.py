from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from alanine_dipeptide.data import load_topology_and_dihedrals, select_representative_conformers
from alanine_dipeptide.prepare import download_aldp
from alanine_dipeptide.plotting import RAMACHANDRAN_REGIONS, visualize_alanine_dipeptide
from alanine_dipeptide.rendering import render_conformers
from visualization.utils import setup_plotting


def generate_figure(data_root, output):
    """Write the PDF and PNG."""
    torch.set_num_threads(1)
    setup_plotting()
    trajectory_file = download_aldp(data_root)
    topology, angles = load_topology_and_dihedrals(trajectory_file)
    structures, representatives = select_representative_conformers(trajectory_file, angles, RAMACHANDRAN_REGIONS)
    conformer_images = render_conformers(structures, topology)
    fig = visualize_alanine_dipeptide(angles, conformer_images, representatives)
    fig.canvas.draw()
    fig.canvas.draw()
    fig.set_layout_engine("none")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ["pdf", "png"]:
        fig.savefig(output.with_suffix("." + suffix), dpi=300, bbox_inches=None)
    plt.close(fig)
    print(f"Saved {output}.pdf and {output}.png")


if __name__ == "__main__":
    from alanine_dipeptide.energy_consistency import check_consistency

    root = Path(__file__).resolve().parents[1]
    data_root = root / "data" / "aldp"
    output = root / "results" / "figures" / "alanine_dipeptide_overview"
    generate_figure(data_root, output)
    check_consistency(data_root)
