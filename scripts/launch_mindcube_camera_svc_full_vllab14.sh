#!/usr/bin/env bash
set -euo pipefail

mkdir -p /ssd3/jxhe_cache/mindjourney/logs

source /home/jxhe/miniconda3/etc/profile.d/conda.sh
export HF_HOME=/ssd3/jxhe_cache/huggingface
export TRANSFORMERS_CACHE=/ssd3/jxhe_cache/huggingface
export CONDA_ENVS_PATH=/ssd3/jxhe_cache/conda/envs
conda activate mindjourney

cd /home/jxhe/code/cv/3d_dense_ann/third_party/MindJourney

nohup bash scripts/inference_pipeline_svc_scaling_parallel_mindcube_camera.sh 0 0 > /ssd3/jxhe_cache/mindjourney/logs/mindcube_svc_chunk0.log 2>&1 &
nohup bash scripts/inference_pipeline_svc_scaling_parallel_mindcube_camera.sh 1 3 > /ssd3/jxhe_cache/mindjourney/logs/mindcube_svc_chunk1.log 2>&1 &
nohup bash scripts/inference_pipeline_svc_scaling_parallel_mindcube_camera.sh 2 4 > /ssd3/jxhe_cache/mindjourney/logs/mindcube_svc_chunk2.log 2>&1 &
nohup bash scripts/inference_pipeline_svc_scaling_parallel_mindcube_camera.sh 3 5 > /ssd3/jxhe_cache/mindjourney/logs/mindcube_svc_chunk3.log 2>&1 &
nohup bash scripts/inference_pipeline_svc_scaling_parallel_mindcube_camera.sh 4 6 > /ssd3/jxhe_cache/mindjourney/logs/mindcube_svc_chunk4.log 2>&1 &

jobs -l
