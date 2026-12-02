# Milestone 1

## Setup

**Get CPU session:**
```bash
srun --partition=cpu-2h --ntasks-per-node=2 --mem=8GB --pty bash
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
srun --partition=cpu-2h --ntasks-per-node=2 --mem=8GB --pty bash
# or srun --partition=gpu-2h --gpus-per-node=1 --ntasks-per-node=2 --mem=8GB --pty bash
cd /home/gregorlied/PML-MS1
cp container.sif /tmp/container.sif
apptainer run --writable /tmp/container.sif uv run --no-sync -- python mueller_brown/generate_data.py
apptainer run --writable /tmp/container.sif uv run --no-sync -- python model/train.py
apptainer run --writable /tmp/container.sif uv run --no-sync -- python metrics.py
apptainer run --writable /tmp/container.sif uv run --no-sync -- python figures.py
apptainer run --writable /tmp/container.sif uv run --no-sync -- python alanine_dipeptide/main.py
```
