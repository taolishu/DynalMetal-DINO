#!/bin/bash

# modify these augments if you want to try other datasets, splits or methods
# dataset: ['pascal', 'cityscapes', 'ade20k', 'coco']
# method: ['unimatch_v2', 'fixmatch', 'supervised']
# exp: just for specifying the 'save_path'
# split: ['92', '1_16', ...]. Please check directory './splits/$dataset' for concrete splits
# export HSA_FORCE_FINE_GRAIN_PCIE=1
# export HIP_LAUNCH_BLOCKING=1
dataset='dam'
method='unimatch_v2'
exp='dinov2_large'
split='42'

config=configs/${dataset}.yaml
labeled_id_path=splits/$dataset/$split/labeled.txt
unlabeled_id_path=splits/$dataset/$split/unlabeled.txt
save_path=exp/$dataset/$method/$exp/$split/20250725_0.90

mkdir -p $save_path

torchrun \
    --nnodes 1 \
    --nproc_per_node=$1 \
    --master_addr=localhost \
    --master_port=$2 \
    --rdzv_endpoint localhost:$2 \
    $method.py \
    --config=$config --labeled-id-path $labeled_id_path --unlabeled-id-path $unlabeled_id_path \
    --save-path $save_path --port $2 2>&1 | tee $save_path/out.log
