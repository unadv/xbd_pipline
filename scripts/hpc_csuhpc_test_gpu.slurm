#!/bin/bash
#SBATCH -J xbd_env_gpu
#SBATCH -p gpu2Q
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -t 00:10:00
#SBATCH -o logs/xbd_env_gpu_%j.out
#SBATCH -e logs/xbd_env_gpu_%j.err

mkdir -p logs
bash scripts/hpc_csuhpc_env_check.sh
