#!/bin/bash

eval "$(conda shell.bash hook)"
conda activate qwen_finetune

export CUDA_VISIBLE_DEVICES=0,1,2,3
export HF_ENDPOINT=https://hf-mirror.com

# 固定分布式端口，避免随机冲突
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29500

echo "=== 开始运行 Qwen2-VL 微调 Demo ==="
llamafactory-cli train config/qwen2vl_lora.yaml
echo "=== 运行结束！检查 saves/qwen2vl_lora/dummy_test 目录下的结果 ==="
