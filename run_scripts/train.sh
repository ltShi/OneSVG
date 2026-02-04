#!/bin/bash

gpu="0"
np=$(echo $gpu | tr -cd ',' | wc -c)
np=$((np + 1))
omp=8

MASTER_PORT=29660

dataset_name="refcoco" 
config_name="base_320.yaml"
OMP_NUM_THREADS=$omp CUDA_VISIBLE_DEVICES=$gpu torchrun --nproc_per_node=$np --master_port=$MASTER_PORT ./train.py --config config/$dataset_name/$config_name --aug_crop --aug_scale --aug_translate

dataset_name="refcoco+" 
config_name="base_320.yaml"
OMP_NUM_THREADS=$omp CUDA_VISIBLE_DEVICES=$gpu torchrun --nproc_per_node=$np --master_port=$MASTER_PORT ./train.py --config config/$dataset_name/$config_name --aug_crop --aug_scale --aug_translate

dataset_name="refcocog_g" 
config_name="base_320.yaml"
OMP_NUM_THREADS=$omp CUDA_VISIBLE_DEVICES=$gpu torchrun --nproc_per_node=$np --master_port=$MASTER_PORT ./train.py --config config/$dataset_name/$config_name --aug_crop --aug_scale --aug_translate

dataset_name="refcocog_u" 
config_name="base_320.yaml"
OMP_NUM_THREADS=$omp CUDA_VISIBLE_DEVICES=$gpu torchrun --nproc_per_node=$np --master_port=$MASTER_PORT ./train.py --config config/$dataset_name/$config_name --aug_crop --aug_scale --aug_translate


dataset_name="refcoco" 
config_name="large_320.yaml"
OMP_NUM_THREADS=$omp CUDA_VISIBLE_DEVICES=$gpu torchrun --nproc_per_node=$np --master_port=$MASTER_PORT ./train.py --config config/$dataset_name/$config_name --aug_crop --aug_scale --aug_translate

dataset_name="refcoco+" 
config_name="large_320.yaml"
OMP_NUM_THREADS=$omp CUDA_VISIBLE_DEVICES=$gpu torchrun --nproc_per_node=$np --master_port=$MASTER_PORT ./train.py --config config/$dataset_name/$config_name --aug_crop --aug_scale --aug_translate

dataset_name="refcocog_g" 
config_name="large_320.yaml"
OMP_NUM_THREADS=$omp CUDA_VISIBLE_DEVICES=$gpu torchrun --nproc_per_node=$np --master_port=$MASTER_PORT ./train.py --config config/$dataset_name/$config_name --aug_crop --aug_scale --aug_translate

dataset_name="refcocog_u" 
config_name="large_320.yaml"
OMP_NUM_THREADS=$omp CUDA_VISIBLE_DEVICES=$gpu torchrun --nproc_per_node=$np --master_port=$MASTER_PORT ./train.py --config config/$dataset_name/$config_name --aug_crop --aug_scale --aug_translate

