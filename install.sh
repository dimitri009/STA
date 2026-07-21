#!/bin/bash

python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip

# Install PyTorch CPU
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
  --index-url https://download.pytorch.org/whl/cpu

# Install Paddle CPU
# python -m pip install paddlepaddle==3.0.0 \
#  -i https://www.paddlepaddle.org.cn/packages/stable/cpu/

# Install rest
pip install -r requirements.txt