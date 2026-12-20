# Spacetime Geometry of Diffusion Models (PML)

## Structure

```text
src/
  diffusion/        VP schedules, SDE helpers, score/denoiser models, training loops, HDF5 dataset
  geometry/         cubic spline, Fisher-Rao curve energy, geodesics, transition paths, reference validation
  simulation/       underdamped (BAOAB) & overdamped (LD / RELD) Langevin samplers, JS / PMF metrics
  mueller_brown/    potential, analysis (grid, Boltzmann, MEP), metrics, data generation, plots
  ala2/             data, download, energy surrogate & basin diagnostics, conformer rendering, plots
  plotting/         shared report style, fonts, panel/colorbar helpers, Gaussian & geodesic figures
pipelines/          symmetric runnable workflows (`milestone1.py`, `milestone2.py`, CLI in `__main__.py`)
tests/              unit tests
reports/            LaTeX reports (`milestone1/`, `milestone2/`) and assignment sheets (`sheets/`)
data/               input trajectories and tabulated grids (`mueller_brown/`, `ala2/`)
results/            generated checkpoints, metrics, and figures (`milestone1/`, `milestone2/`)
```

## Reproduction locally

```sh
python -m pipelines milestone1                 # -> results/milestone1/{metrics.json, figures/}
python -m pipelines milestone2                 # -> results/milestone2/{geometry/, ala2/, geodesics.pt, ablation.tex, figures/}
python -m pipelines milestone2 --stage ala2    # run only one Milestone 2 stage (geometry|ala2|geodesics|figures)
python pipelines/milestone2.py                 # equivalent direct script invocation
python -m unittest discover -s tests
```

## Setup for reproduction on cluster

**Get GPU session:**
```bash
srun --partition=gpu-teaching-2h --gpus-per-node=1 --ntasks-per-node=2 --mem=8GB --pty bash
```

**Move to folder:**
```bash
cd /home/gregorlied/PML-MS2
```

**Build the Apptainer image (`container.def`):**
```bash
apptainer build container.sif container.def
apptainer overlay create --size 12288 container.sif
cp container.sif /tmp/
apptainer shell --writable /tmp/container.sif
uv run --frozen --extra ala2 python -c "import torch"
exit
cp /tmp/container.sif container.sif
```

**Run on cluster:**
```sh
srun --partition=gpu-teaching-2h --gpus-per-node=1 --ntasks-per-node=2 --mem=8GB --pty bash
cd /home/gregorlied/PML-MS2
cp container.sif /tmp/container.sif
apptainer run --writable /tmp/container.sif uv run --frozen -- python -m pipelines milestone2
apptainer run --writable /tmp/container.sif uv run --frozen -- python -m unittest discover -s tests
```
