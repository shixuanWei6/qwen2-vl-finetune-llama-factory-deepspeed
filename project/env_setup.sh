#!/bin/bash


sudo apt update
sudo apt install -y aria2

# 初始化 Conda 环境
conda create -n qwen_finetune python=3.10 -y
eval "$(conda shell.bash hook)"
conda activate qwen_finetune

# 升级构建工具
pip install --upgrade pip setuptools wheel -i https://pypi.tuna.tsinghua.edu.cn/simple

# 安装 PyTorch (CUDA 12.1)   如果显卡不一样的话，这里需要下载的也不一样（不一定是CUDA12.1）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 安装 LLaMA-Factory
git clone https://github.com/hiyouga/LLaMA-Factory.git
cd LLaMA-Factory
pip install -e ".[torch,metrics]" -i https://pypi.tuna.tsinghua.edu.cn/simple
cd ..

# 安装 DeepSpeed 和 FlashAttention
pip install deepspeed -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install ninja cmake
pip install flash-attn --no-build-isolation -i https://pypi.tuna.tsinghua.edu.cn/simple

# 安装 Qwen2-VL 依赖
pip install qwen-vl-utils transformers accelerate datasets huggingface_hub addict -i https://pypi.tuna.tsinghua.edu.cn/simple

echo "=== 环境搭建完成！请运行 'conda activate qwen_finetune' 激活环境 ==="
