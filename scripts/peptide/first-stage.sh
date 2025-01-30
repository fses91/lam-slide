#!/bin/bash
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export WANDB_BASE_URL="https://api.wandb.ai"
export HYDRA_FULL_ERROR=1

ulimit -n 65535

python src/train.py \
    experiment=peptide/first-stage_v3 \
    trainer.devices=1 \
    data.batch_size=256 \
    trainer.max_epochs=200000 \
    data.n_jobs=50 \
    model.compile=True \
    model.backbone.encoder.num_latents=4 \
    -m
