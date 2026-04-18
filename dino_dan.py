# -*- coding: utf-8 -*-

import os
import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
import torchvision.transforms.functional as TF
import psutil
import gc
from pathlib import Path
from tqdm import tqdm
from sklearn.model_selection import train_test_split

# ---------- 固定配置 ----------
CONFIG = {
    "input_folder": "/home/siton02/md0/crf/gjzw/ancient_images/test",  # 测试集文件夹
    "mapping_csv": "/home/siton02/md0/crf/gjzw/ancient_images/test_mapping.csv",  # 测试集标签映射
    "output_npy": "/home/siton02/md0/crf/gjzw/ancient_images/test.npy",  # 输出路径
    "gpu": 1,
    "dinov3_repo": "/home/siton02/md0/crf/dino_gan/dinov3-main",
    "weights_dir": "/home/siton02/md0/crf/dino_gan/dino_model/models",
    "model_name": "dinov3_vits16plus",  # 修改为 vits16plus 模型
    "image_size": 768,
    "patch_size": 16,
    
    # 新增配置
    "pooling_method": "mean",  # 特征池化方法: 'mean'(全局平均), 'max'(全局最大), 'cls'(CLS token), 'none'(保持patch tokens)
    "split_validation": False  ,  # 是否划分训练集和验证集
    "val_ratio": 0.3,  # 验证集比例
    "random_seed": 42,  # 随机种子
}

# ---------- 常量 ----------
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
N_LAYERS = 24
MODEL_FILES = {
    "dinov3_vits16plus": "dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth",  # 添加权重文件映射
}

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}

# ---------- 内存监控 ----------
def print_memory_usage(stage=""):
    """打印当前显存和RAM使用情况"""
    if torch.cuda.is_available():
        gpu_memory_allocated = torch.cuda.memory_allocated() / 1024**3
        gpu_memory_reserved = torch.cuda.memory_reserved() / 1024**3
        gpu_memory_total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"\n{'='*60}")
        print(f"[{stage}] GPU 显存使用情况:")
        print(f"  已分配: {gpu_memory_allocated:.2f} GB")
        print(f"  已保留: {gpu_memory_reserved:.2f} GB")
        print(f"  总显存: {gpu_memory_total:.2f} GB")
        print(f"  使用率: {(gpu_memory_allocated/gpu_memory_total)*100:.1f}%")
    
    process = psutil.Process()
    ram_used = process.memory_info().rss / 1024**3
    ram_total = psutil.virtual_memory().total / 1024**3
    ram_available = psutil.virtual_memory().available / 1024**3
    print(f"\n[{stage}] RAM 内存使用情况:")
    print(f"  进程使用: {ram_used:.2f} GB")
    print(f"  系统总量: {ram_total:.2f} GB")
    print(f"  系统可用: {ram_available:.2f} GB")
    print(f"  系统使用率: {psutil.virtual_memory().percent:.1f}%")
    print(f"{'='*60}\n")

# ---------- 读取标签映射 ----------
def load_label_mapping(csv_path, image_folder):
    """从CSV文件读取图片标签映射"""
    if not os.path.exists(csv_path):
        print(f"警告: 未找到标签映射文件 {csv_path}")
        return None
    
    df = pd.read_csv(csv_path)
    print(f"\n读取标签映射文件: {csv_path}")
    print(f"  包含 {len(df)} 条记录")
    print(f"  列名: {df.columns.tolist()}")
    
    # 创建文件名到标签的映射（标签从1开始，转为从0开始）
    label_map = {}
    for _, row in df.iterrows():
        filename = row['文件名']
        label = int(row['标签']) - 1  # 转为0-based索引
        img_path = os.path.join(image_folder, filename)
        if os.path.exists(img_path):
            label_map[filename] = label
    
    print(f"  成功映射 {len(label_map)} 个文件")
    
    # 统计标签分布
    label_counts = pd.Series(list(label_map.values())).value_counts().sort_index()
    print(f"\n标签分布:")
    for label, count in label_counts.items():
        print(f"  类别 {label}: {count} 张")
    
    return label_map

# ---------- 特征池化 ----------
def pool_features(feats, method='mean'):
    """
    对patch tokens进行池化
    Args:
        feats: (H*W, C) 形状的特征
        method: 池化方法 'mean', 'max', 'none'
    Returns:
        pooled_feats: 池化后的特征
    """
    if method == 'none':
        return feats
    elif method == 'mean':
        return np.mean(feats, axis=0, keepdims=False)  # (C,)
    elif method == 'max':
        return np.max(feats, axis=0, keepdims=False)  # (C,)
    else:
        raise ValueError(f"Unknown pooling method: {method}")

# ---------- 特征抽取 ----------
def resize_transform(img: Image.Image, image_size: int, patch_size: int) -> torch.Tensor:
    w, h = img.size
    new_h = image_size
    new_w = int(w * new_h / h)
    new_w = (new_w // patch_size) * patch_size
    return TF.to_tensor(TF.resize(img, (new_h, new_w)))

def get_model(repo_path: str, weights_dir: str, model_name: str, gpu_id: int):
    device = f"cuda:{gpu_id}"
    model = torch.hub.load(repo_or_dir=repo_path, model=model_name,
                           source="local", pretrained=False)
    
    weight_file = MODEL_FILES[model_name]
    weight_path = os.path.join(weights_dir, weight_file)
    if not os.path.isfile(weight_path):
        raise FileNotFoundError(f"Weight file not found: {weight_path}")
    
    state_dict = torch.load(weight_path, map_location=device)
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    return model

def extract_features(img_bgr, model, device, image_size, patch_size, pooling_method='mean'):
    """
    提取特征
    Returns:
        feats: 根据pooling_method返回不同形状的特征
               'none': (H*W, C)
               'mean'/'max': (C,)
        shape_info: (h_patches, w_patches, C) 形状信息
    """
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    
    x = resize_transform(pil_img, image_size, patch_size)
    h_patches, w_patches = x.shape[1] // patch_size, x.shape[2] // patch_size
    
    x = TF.normalize(x, mean=IMAGENET_MEAN, std=IMAGENET_STD)
    x = x.unsqueeze(0).to(device)
    
    with torch.no_grad():
        out = model.forward_features(x)
        feats = out["x_norm_patchtokens"]  # (1, H*W, C)
        cls_token = out["x_norm_clstoken"]  # (1, C) CLS token
    
    if pooling_method == 'cls':
        # 使用CLS token
        feats = cls_token.squeeze(0).cpu().numpy()  # (C,)
        shape_info = (1, 1, feats.shape[0])
    else:
        # 使用patch tokens
        feats = feats.squeeze(0).cpu().numpy()  # (H*W, C)
        feats = pool_features(feats, method=pooling_method)
        
        if pooling_method == 'none':
            shape_info = (h_patches, w_patches, feats.shape[-1])
        else:
            shape_info = (1, 1, feats.shape[0])
    
    return feats, shape_info

def get_image_files(folder_path):
    """获取文件夹中所有支持的图片文件"""
    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"文件夹不存在: {folder_path}")
    
    image_files = []
    for ext in IMAGE_EXTENSIONS:
        image_files.extend(folder.glob(f"*{ext}"))
        image_files.extend(folder.glob(f"*{ext.upper()}"))
    
    image_files = sorted(list(set(image_files)))
    return image_files

# ---------- 主逻辑 ----------
def main():
    print("="*60)
    print("DINOv3 特征提取 - 面向分类任务")
    print("="*60)
    
    print(f"\n配置信息:")
    print(f"  模型: {CONFIG['model_name']}")
    print(f"  权重文件: {MODEL_FILES[CONFIG['model_name']]}")
    print(f"  池化方法: {CONFIG['pooling_method']}")
    print(f"  是否划分验证集: {CONFIG['split_validation']}")
    if CONFIG['split_validation']:
        print(f"  验证集比例: {CONFIG['val_ratio']}")
    
    print_memory_usage("程序启动")
    
    # 读取标签映射
    label_map = load_label_mapping(CONFIG['mapping_csv'], CONFIG['input_folder'])
    if label_map is None:
        print("\n警告: 未找到标签映射，将仅提取特征而不保存标签")
    
    # 获取所有图片文件
    print(f"\n扫描文件夹: {CONFIG['input_folder']}")
    image_files = get_image_files(CONFIG['input_folder'])
    
    if len(image_files) == 0:
        raise ValueError(f"在文件夹中未找到任何图片文件: {CONFIG['input_folder']}")
    
    # 如果有标签映射，只处理有标签的图片
    if label_map is not None:
        valid_image_files = [f for f in image_files if f.name in label_map]
        print(f"找到 {len(image_files)} 张图片，其中 {len(valid_image_files)} 张有标签")
        image_files = valid_image_files
    else:
        print(f"找到 {len(image_files)} 张图片")
    
    for i, img_path in enumerate(image_files[:5]):
        label_str = f" (标签: {label_map[img_path.name]})" if label_map and img_path.name in label_map else ""
        print(f"  {i+1}. {img_path.name}{label_str}")
    if len(image_files) > 5:
        print(f"  ... 还有 {len(image_files) - 5} 张")
    
    # 加载模型
    torch.cuda.set_device(CONFIG['gpu'])
    device = f"cuda:{CONFIG['gpu']}"
    print(f"\n正在加载模型到 {device}...")
    model = get_model(CONFIG['dinov3_repo'], CONFIG['weights_dir'], 
                     CONFIG['model_name'], CONFIG['gpu'])
    
    print_memory_usage("模型加载后")
    
    # 批量提取特征
    all_features = []
    all_labels = []
    all_image_names = []
    all_shapes = []
    
    print(f"\n开始提取特征 (池化方法: {CONFIG['pooling_method']})...")
    for img_path in tqdm(image_files, desc="处理图片"):
        try:
            # 读取图片
            img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img_bgr is None:
                print(f"\n警告: 无法读取图片 {img_path.name}, 跳过")
                continue
            
            # 提取特征
            feats, shape_info = extract_features(
                img_bgr, model, device, 
                CONFIG['image_size'], CONFIG['patch_size'],
                pooling_method=CONFIG['pooling_method']
            )
            
            all_features.append(feats)
            all_image_names.append(img_path.name)
            all_shapes.append(shape_info)
            
            # 添加标签
            if label_map and img_path.name in label_map:
                all_labels.append(label_map[img_path.name])
            
        except Exception as e:
            print(f"\n错误: 处理图片 {img_path.name} 时出错: {e}")
            continue
    
    print(f"\n成功处理 {len(all_features)} 张图片")
    
    # 转换为numpy数组
    all_features = np.array(all_features)
    all_labels = np.array(all_labels) if len(all_labels) > 0 else None
    
    print(f"\n特征形状: {all_features.shape}")
    if all_labels is not None:
        print(f"标签形状: {all_labels.shape}")
        print(f"类别数量: {len(np.unique(all_labels))}")
    
    print_memory_usage("特征提取后")
    
    # 数据划分（如果需要）
    if CONFIG['split_validation'] and all_labels is not None:
        print(f"\n划分训练集和验证集 (验证集比例: {CONFIG['val_ratio']})...")
        
        indices = np.arange(len(all_features))
        train_idx, val_idx = train_test_split(
            indices, 
            test_size=CONFIG['val_ratio'],
            random_state=CONFIG['random_seed'],
            stratify=all_labels
        )
        
        X_train = all_features[train_idx]
        y_train = all_labels[train_idx]
        names_train = [all_image_names[i] for i in train_idx]
        
        X_val = all_features[val_idx]
        y_val = all_labels[val_idx]
        names_val = [all_image_names[i] for i in val_idx]
        
        print(f"  训练集: {len(X_train)} 张")
        print(f"  验证集: {len(X_val)} 张")
        print(f"  训练集标签分布: {pd.Series(y_train).value_counts().sort_index().to_dict()}")
        print(f"  验证集标签分布: {pd.Series(y_val).value_counts().sort_index().to_dict()}")
        
        # 保存数据
        save_data = {
            'X_train': X_train,
            'y_train': y_train,
            'names_train': names_train,
            'X_val': X_val,
            'y_val': y_val,
            'names_val': names_val,
            'num_classes': len(np.unique(all_labels)),
            'feature_dim': X_train.shape[1] if X_train.ndim == 2 else X_train.shape[1:],
            'pooling_method': CONFIG['pooling_method'],
            'config': CONFIG
        }
    else:
        # 不划分，保存全部数据
        save_data = {
            'features': all_features,
            'labels': all_labels,
            'image_names': all_image_names,
            'shapes': all_shapes,
            'num_classes': len(np.unique(all_labels)) if all_labels is not None else None,
            'feature_dim': all_features.shape[1] if all_features.ndim == 2 else all_features.shape[1:],
            'pooling_method': CONFIG['pooling_method'],
            'config': CONFIG
        }
    
    # 保存特征
    print("\n准备保存特征...")
    output_path = Path(CONFIG['output_npy'])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    np.save(output_path, save_data, allow_pickle=True)
    
    file_size = output_path.stat().st_size / 1024 / 1024
    print(f"\n✓ 特征已保存到: {output_path}")
    print(f"  文件大小: {file_size:.2f} MB")
    
    print_memory_usage("保存完成")
    
    # 清理显存
    del model
    torch.cuda.empty_cache()
    gc.collect()
    
    print_memory_usage("清理显存后")
    
    print("\n" + "="*60)
    print("处理完成!")
    print("="*60)

if __name__ == "__main__":
    main()

