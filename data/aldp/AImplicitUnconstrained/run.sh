#! /bin/sh
#SBATCH -p gpu --exclusive -J 1mu
#SBATCH --time 48:00:00

export OPENMM_CUDA_COMPILER=/usr/local/cuda-10.1
python run.py -n 1000 -e 1.0 -p "CUDA"

