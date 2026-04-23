#!/bin/bash

echo "🚀 开始创建Anaconda环境..."
echo ""

if ! command -v conda &> /dev/null; then
    echo "❌ 未检测到conda，请先安装Anaconda"
    echo "访问: https://www.anaconda.com/download"
    exit 1
fi

echo "✓ 检测到conda"
echo ""

echo "请选择要安装的版本："
echo "1) CPU版本（适合所有电脑）"
echo "2) GPU版本（需要NVIDIA GPU和CUDA 11.8）"
read -p "请输���选择 (1 或 2): " choice

if [ "$choice" = "2" ]; then
    ENV_FILE="environment_gpu.yml"
    echo "📦 创建GPU环境..."
else
    ENV_FILE="environment_cpu.yml"
    echo "📦 创建CPU环境..."
fi

echo ""
echo "⏳ 这可能需要5-10分钟，请耐心等待..."
echo ""

conda env create -f $ENV_FILE

if [ $? -eq 0 ]; then
    echo ""
    echo "✓ 环境创建完成！"
    echo ""
    echo "🔍 验证安装..."
    source activate pancreas-segmentation
    
    python -c "
import torch
import cv2
import nibabel
print('✅ PyTorch:', torch.__version__)
print('✅ OpenCV:', cv2.__version__)
print('✅ Nibabel: 已安装')
print('✅ CUDA可用:', torch.cuda.is_available())
"
    
    echo ""
    echo "🎉 所有配置完成！"
    echo ""
    echo "下次使用时，只需运行："
    echo "  conda activate pancreas-segmentation"
else
    echo "❌ 环境创建失败，请检查错误信息"
    exit 1
fi