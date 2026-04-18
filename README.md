# dino_gan | DINOv3 + GAN 图像分割与特征提取

基于 DINOv3 自监督特征与 GAN 判别器的图像分割与目标检测系统，支持跨域迁移和小样本分割。

## 功能特性

- DINOv3 深度特征提取与可视化
- GAN 辅助训练提升分割精度
- Few-shot 分割支持（FSS 系列实验）
- 多尺度训练与消融实验
- VOC 格式数据集支持

## 快速开始

```bash
pip install -r requirements.txt

# 批量处理图像
python batch_process_dino.py --input dataset/ --output results/

# 训练 GAN 增强模型
python train_gai.py --config config.yaml

# 可视化特征图
python visualize_heatmap.py --image test.jpg
```

## 实验脚本

```bash
# 运行所有实验
bash run_all_experiments.sh

# SlowFast 系列实验
bash run_slowfast_v2_experiments.sh
```

## 目录结构

```
dino_gan/
├── src/                   # 核心模型代码
├── dinov3-main/           # DINOv3 实现
├── dataset/               # 训练数据集
├── voc_project/           # VOC 格式项目
├── paper_figures/         # 论文图表
├── visualizations_sci/    # 科学可视化结果
└── batch_process_dino.py
```
