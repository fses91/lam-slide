#!/bin/bash
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export WANDB_BASE_URL="https://api.wandb.ai"
export HYDRA_FULL_ERROR=1

ulimit -n 65535

python src/train.py \
    experiment=peptide/second-stage_v3 \
    trainer.devices=4 \
    data.batch_size=16 \
    dataset=4AA-sims \
    model.compile=True \
    model.backbone.mlp_ratio=2 \
    model.backbone.depth=1,2,3,4 \
    data.rand_rotation=False \
    data.rand_translation=0.0 \
    trainer.max_epochs=1500 \
    -m
