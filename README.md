# 胰腺分割模型 - Pancreas Segmentation U-Net

医学图像分割模型，用于胰腺CT/MRI分割，采用改进的2D U-Net架构，包含解剖注意力机制和边界增强。

## ✨ 核心特性

- **改进的U-Net架构** - 解剖注意力 + 边界增强跳跃连接
- **4种专业损失函数** - Dice Loss、Focal Loss、Boundary Loss、Topology Loss
- **完整推理管道** - 包含5层后处理（CRF + 形态学 + 边界平滑）
- **CPU友好** - 支持CPU和GPU训练
- **一键Anaconda配置** - 自动化环境部署

## 🚀 快速开始

### 方法1: 一键自动安装（推荐）⚡

**Windows用户** - 直接双击运行：