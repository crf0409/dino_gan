# train_detector.py
import argparse
import os
import numpy as np
import tensorflow as tf
import cv2
from tqdm import tqdm
'''

CUDA_VISIBLE_DEVICES=3 python train_detector.py \
    --train_npz /home/siton02/md0/crf/dino_gan/dataset/Peanut_Segmentation_Dataset/train_dino_dataset.npz \
    --valid_npz /home/siton02/md0/crf/dino_gan/dataset/Peanut_Segmentation_Dataset/valid_dino_dataset.npz \
    --test_npz /home/siton02/md0/crf/dino_gan/dataset/Peanut_Segmentation_Dataset/test_dino_dataset.npz \
    --epochs 50 \
    --batch_size 8 \
    --lr 0.0001
    
'''

# ---------- 1. 数据加载与预处理 -----------

# DINO特征图的高度是固定的，因为原始图像长边resize到了768，patch_size是16
# H_patches = 768 / 16 = 48
DINO_FEAT_H = 48
# 训练时将原始图统一缩放到的尺寸
IMG_SIZE = 512
# 假设一个样本最多有50个目标框，用于padding
MAX_BOXES = 50

def parse_yolo_labels(label_bytes):
    """将YOLO格式的label字节流解析为 (N, 4) 的浮点数Tensor"""
    if label_bytes.shape[0] == 0:
        return np.zeros((0, 4), dtype=np.float32)

    label_str = label_bytes.tobytes().decode('utf-8').strip()
    lines = label_str.split('\n')
    boxes = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) == 5:
            # 忽略 class_id，只取 cx, cy, w, h
            boxes.append([float(p) for p in parts[1:]])
    return np.array(boxes, dtype=np.float32)

def data_generator(npz_path):
    """
    Python生成器，从npz文件中逐个yield样本。
    这是 tf.data.Dataset.from_generator 的数据源。
    """
    data = np.load(npz_path, allow_pickle=False)
    # 从文件名中提取样本的唯一键名
    sample_keys = sorted([k.removesuffix('_features') for k in data.keys() if k.endswith('_features')])

    print(f"Found {len(sample_keys)} samples in {npz_path}")

    for key in tqdm(sample_keys, desc="Loading data"):
        # Dino 特征 (HW, C) -> (H_p, W_p, C)
        feats = data[f"{key}_features"]
        c = feats.shape[1] # 特征维度, e.g., 1024
        w_p = feats.shape[0] // DINO_FEAT_H
        if DINO_FEAT_H * w_p != feats.shape[0]:
            print(f"Skipping {key} due to incompatible feature shape.")
            continue
        dino_features = feats.reshape(DINO_FEAT_H, w_p, c)

        # 原始图像
        jpg_bytes = data[f"{key}_image_jpeg"]
        img_bgr = cv2.imdecode(jpg_bytes, cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_resized = tf.image.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
        img_normalized = img_resized / 255.0

        # 标签
        label_bytes = data[f"{key}_label_bytes"]
        boxes = parse_yolo_labels(label_bytes)

        # Padding boxes to fixed size
        num_boxes = boxes.shape[0]
        padded_boxes = np.zeros((MAX_BOXES, 4), dtype=np.float32)
        if num_boxes > 0:
            count = min(num_boxes, MAX_BOXES)
            padded_boxes[:count] = boxes[:count]

        # 生成器需要yield一个元组，对应模型的输入和标签
        # 我们将 padded_boxes 和一个表示有效框数量的 mask 一起作为标签
        # 为了简化，这里我们只输出 padded_boxes，损失函数需要处理padding
        yield (dino_features, img_normalized), padded_boxes

def create_dataset(npz_path, batch_size):
    """创建 tf.data.Dataset 对象"""
    dino_c = 1024 # 从你的脚本输出可知

    dataset = tf.data.Dataset.from_generator(
        lambda: data_generator(npz_path),
        output_signature=(
            (tf.TensorSpec(shape=(DINO_FEAT_H, None, dino_c), dtype=tf.float16),
             tf.TensorSpec(shape=(IMG_SIZE, IMG_SIZE, 3), dtype=tf.float32)),
            tf.TensorSpec(shape=(MAX_BOXES, 4), dtype=tf.float32)
        )
    )

    # padded_batch 会自动将不同长度的DINO特征图（宽度不同）padding到批次内最大宽度
    dataset = dataset.padded_batch(
        batch_size,
        padded_shapes=(
            # Group the input shapes into a tuple to match the data structure
            ( (DINO_FEAT_H, None, dino_c), (IMG_SIZE, IMG_SIZE, 3) ),
            # The label shape remains at the top level
            (MAX_BOXES, 4)
        ),
        padding_values=(
            # Also group the padding values to match
            ( tf.constant(0, dtype=tf.float16), tf.constant(0.0, dtype=tf.float32) ),
            tf.constant(0.0, dtype=tf.float32)
        )
    )

    # 优化性能
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset

# ---------- 2. 模型定义 -----------

def build_model(dino_input_shape, img_input_shape):
    """构建双输入模型"""
    # --- DINO特征处理分支 ---
    dino_input = tf.keras.Input(shape=dino_input_shape, name="dino_input", dtype=tf.float16)

    # THE FIX IS HERE: Wrap tf.cast in a Lambda layer
    dino_x = tf.keras.layers.Lambda(
        lambda x: tf.cast(x, tf.float32), name='cast_to_float32'
    )(dino_input)

    dino_x = tf.keras.layers.Conv2D(256, (3, 3), padding="same", activation="relu")(dino_x)
    dino_x = tf.keras.layers.BatchNormalization()(dino_x)
    dino_x = tf.keras.layers.Conv2D(128, (3, 3), padding="same", activation="relu")(dino_x)
    dino_x = tf.keras.layers.GlobalAveragePooling2D(name="dino_pooling")(dino_x) # (Batch, 128)

    # --- 原始图像处理分支 ---
    img_input = tf.keras.Input(shape=img_input_shape, name="image_input")
    # 使用一个预训练模型作为特征提取器，效果更好。这里用简单的CNN做演示
    img_x = tf.keras.layers.Conv2D(32, (3, 3), padding="same", activation="relu")(img_input)
    img_x = tf.keras.layers.MaxPooling2D()(img_x)
    img_x = tf.keras.layers.Conv2D(64, (3, 3), padding="same", activation="relu")(img_x)
    img_x = tf.keras.layers.MaxPooling2D()(img_x)
    img_x = tf.keras.layers.Conv2D(128, (3, 3), padding="same", activation="relu")(img_x)
    img_x = tf.keras.layers.GlobalAveragePooling2D(name="image_pooling")(img_x) # (Batch, 128)

    # --- 融合两个分支 ---
    concatenated = tf.keras.layers.Concatenate(axis=-1)([dino_x, img_x])
    x = tf.keras.layers.Dense(512, activation="relu")(concatenated)
    x = tf.keras.layers.Dropout(0.5)(x)

    # --- 输出头 (Prediction Head) ---
    # 输出 MAX_BOXES 个边界框，每个框4个坐标 (cx, cy, w, h)
    # 输出层激活函数用 sigmoid，因为YOLO坐标是0-1之间
    output = tf.keras.layers.Dense(MAX_BOXES * 4, activation='sigmoid')(x)
    output = tf.keras.layers.Reshape((MAX_BOXES, 4), name="bboxes_output")(output)

    model = tf.keras.Model(inputs=[dino_input, img_input], outputs=output)
    return model

# ---------- 3. 自定义损失函数 -----------

def masked_mse_loss(y_true, y_pred):
    """
    自定义的MSE损失，只计算真实存在的box (y_true中非padding部分)
    """
    # 真实框的w,h > 0, padding的框w,h=0。用w>0来创建mask
    mask = tf.cast(y_true[:, :, 2] > 0, dtype=tf.float32)
    mask = tf.expand_dims(mask, -1) # shape: (batch, MAX_BOXES, 1)

    # 计算每个box的平方误差
    squared_error = tf.square(y_true - y_pred) # shape: (batch, MAX_BOXES, 4)

    # 应用mask
    masked_squared_error = squared_error * mask

    # 计算总损失
    total_loss = tf.reduce_sum(masked_squared_error)

    # 除以真实box的数量来求平均
    num_boxes = tf.reduce_sum(mask)

    return total_loss / (num_boxes * 4.0 + 1e-8) # 乘以4是因为每个box有4个值

# ---------- 4. 主训练逻辑 -----------

def main(args):
    # --- 设置多GPU策略 ---
    strategy = tf.distribute.MirroredStrategy()
    print(f"Number of devices: {strategy.num_replicas_in_sync}")

    # 全局批大小
    GLOBAL_BATCH_SIZE = args.batch_size * strategy.num_replicas_in_sync

    # --- 创建数据集 ---
    train_dataset = create_dataset(args.train_npz, GLOBAL_BATCH_SIZE)
    valid_dataset = create_dataset(args.valid_npz, GLOBAL_BATCH_SIZE)

    # --- 在策略范围内构建和编译模型 ---
    with strategy.scope():
        # 输入shape中的None表示该维度可变
        model = build_model(
            dino_input_shape=(DINO_FEAT_H, None, 1024),
            img_input_shape=(IMG_SIZE, IMG_SIZE, 3)
        )
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
            loss=masked_mse_loss,
            # 你可以添加其他评估指标
            metrics=[tf.keras.metrics.MeanSquaredError(name="mse")]
        )

    model.summary()

    # --- 训练模型 ---
    print("\nStarting training...")
    history = model.fit(
        train_dataset,
        epochs=args.epochs,
        validation_data=valid_dataset,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(
                filepath="best_model.keras",
                save_best_only=True,
                monitor="val_loss"
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=5,
                verbose=1
            )
        ]
    )

    # --- 评估模型 ---
    print("\nStarting evaluation on test set...")
    if os.path.exists(args.test_npz):
        test_dataset = create_dataset(args.test_npz, GLOBAL_BATCH_SIZE)
        results = model.evaluate(test_dataset)
        print("Test Loss, Test MSE:", results)
    else:
        print(f"Test file not found: {args.test_npz}, skipping evaluation.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a multi-input detector on DINO features.")
    parser.add_argument("--train_npz", required=True, help="Path to the training NPZ file (e.g., train_dino_dataset.npz)")
    parser.add_argument("--valid_npz", required=True, help="Path to the validation NPZ file (e.g., valid_dino_dataset.npz)")
    parser.add_argument("--test_npz", required=True, help="Path to the test NPZ file (e.g., test_dino_dataset.npz)")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size PER GPU")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")

    args = parser.parse_args()
    main(args)