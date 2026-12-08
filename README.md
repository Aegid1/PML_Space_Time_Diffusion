## Structure

```
diffusion/          schedules, SDE helpers, both models, both training loops, HDF5 dataset
geometry/           Milestone 2: spline, curve energy and geodesics, transition paths, reference denoisers, plots
mueller_brown/      potential, analysis (grid, Boltzmann, MEP), metrics, data generation, plots
alanine_dipeptide/  data, download, energy surrogate and Langevin sampling, rendering, plots
simulation/         underdamped Langevin (BAOAB) and trajectory I/O
visualization/      report style: fonts, sizes, colormap, panel headings, colorbars, save
milestones/         entry points only: what each milestone adds
  milestone1/       mueller_brown.py (data, model, metrics, figures), alanine_dipeptide.py (overview figure)
  milestone2/       alanine_dipeptide.py (surrogate + denoiser), geodesics.py (compute), report_figures.py (plot)
tests/              checks without data (Gaussian curve energy, schedule inverses, Tweedie adapter)
```

## Reproduce results

Every milestone is one command.

```sh
python -m experiments milestone1            # -> results/milestone1/{metrics.json, figures/}
python -m experiments milestone2            # -> results/milestone2/{geometry/, alanine/, geodesics.pt, figures/, figures/numbers.txt}
```

Milestone 2 uses the Müller–Brown model of Milestone 1 and trains it first if `data/mueller_brown/model.pt` is missing.
The alanine trajectory (BGMol) and the energy grid `final_frame.dat` are downloaded on first use.

### On the cluster (apptainer)
**Get GPU session:**
```bash
srun --partition=gpu-teaching-2h --gpus-per-node=1 --ntasks-per-node=2 --mem=8GB --pty bash
```

**Move to folder:**
```bash
cd /home/gregorlied/PML-MS1
```

**Create container file:**
container.def:
```apptainer
Bootstrap: docker
From: ubuntu:24.04

%post
	export TMPDIR=/var/tmp
	apt-get update
	apt-get install -y build-essential vim tmux screen nano htop curl bash zsh wget git less tar gzip procps gnupg unzip zlib1g-dev

	mkdir  /uv_bin
	curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="/uv_bin" sh

%environment
	export UV_HOME=/uv_data
	export UV_NO_GLOBAL=1
	export PATH=/uv_bin:$PATH
	export UV_CACHE_DIR=/uv_cache
	export UV_PROJECT_ENVIRONMENT=/uv_venv
```

**Build the apptainer image:**
```bash
apptainer build container.sif container.def
```

and now we expand the file size and make it writable ... 
```bash
apptainer overlay create --size 12288 container.sif
```

we always need to copy the image to tmp otherwise it is too slow
```bash
cp container.sif /tmp/
apptainer shell --writable /tmp/container.sif
```

**Install the packages for the first time**
```bash
uv run --frozen --extra aldp python
exit()  # go out of the python environment if everything was successful 
```

**Exit apptainer and copy it back**
Now we finished setting up the container so we can copy it back to our directory
```bash
exit
cp /tmp/container.sif container.sif
```

## Reproduce results

```sh
srun --partition=gpu-teaching-2h --gpus-per-node=1 --ntasks-per-node=2 --mem=8GB --pty bash
cd /home/gregorlied/PML-MS2
mkdir -p data/aldp
curl -fL https://raw.githubusercontent.com/rafalkarczewski/spacetime-geometry/1cbc54f2ae59b28bb2d6bc799a2c7b475d395cbb/molecular_experiments/final_frame.dat -o data/aldp/final_frame.dat
cp container.sif /tmp/container.sif
apptainer run --writable /tmp/container.sif uv run --frozen -- python -m alanine_dipeptide.main
apptainer run --writable /tmp/container.sif uv run --frozen -- python -m model.geometry
apptainer run --writable /tmp/container.sif uv run --frozen -- python -m unittest discover -s tests
```
```