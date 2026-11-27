"""Obtain the BGMol alanine trajectory and canonical molecular structure."""
from pathlib import Path


def download_aldp(root):
    """Download ScoreMD's AImplicitUnconstrained trajectory and canonical A.pdb."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    trajectory_file = root / "AImplicitUnconstrained" / "traj0.h5"
    if trajectory_file.exists() and (root / "A.pdb").exists():
        return trajectory_file

    from bgmol.datasets import AImplicitUnconstrained
    from bgmol.systems.minipeptides import MiniPeptide
    from bgmol.tpl.download import download_and_extract_archive

    # Use HTTPS for dataset and structure downloads.
    MiniPeptide.url = MiniPeptide.url.replace("http://", "https://", 1)
    dataset = AImplicitUnconstrained
    if not trajectory_file.exists():
        download_and_extract_archive(dataset.url.replace("http://", "https://", 1), str(root), md5=dataset.md5, remove_finished=True)

    MiniPeptide("A", solvated=False, constraints=None, root=str(root), download=True)

    return trajectory_file



if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    print(download_aldp(root / "data" / "aldp"))
