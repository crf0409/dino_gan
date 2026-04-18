# DINOv3 图像特征数据集打包器（README）

将图片目录（含 `train/valid/test` 三个子集）批量抽取 **DINOv3 ViT-L/16** 的 patch 特征，并与原图 JPEG、图像尺寸、标签（COCO-JSON 或 YOLO-Text 自动兼容）一起**流式写入单个 `.npz`** 文件，供后续检测/分割/分类等下游任务直接加载。

---

## 亮点功能

* **多 GPU + 多进程**：按 GPU 列表切分数据并行抽取。
* **自动对齐 patch 栅格**：长边 resize 到 `--image_size`，短边按比例取整使其**能被 `patch_size` 整除**。
* **半精度推理**：`torch.autocast(cuda, float16)` 加速 + 降显存。
* **标签自动兼容**：优先读取**同名 COCO-JSON**；若无则把**YOLO `.txt`**（含 `bbox` 或 `polygon`）**转换为 COCO-JSON** 存入。
* **一次成包**：每个 split 输出一个 `*_dino_dataset.npz`，内部是 zip 容器里的 `.npy` 数组，既可随机访问又便于传输。
* **可选压缩**：`--compress_npz` 使用 `DEFLATE`（更小，稍慢）。

---

## 目录结构约定

```
DATASET_ROOT/
  train/
    images/            # 必需
    labels/            # 可选（YOLO）
    annotations/       # 可选（COCO JSON）
  valid/
    images/
    labels/ | annotations/
  test/
    images/
    labels/ | annotations/
```

* **同名标签**：

    * 优先查找 `images/.. → labels/..` 或 `annotations/..` 下**同名 .json**；
    * 若无 JSON，则查找 **同名 .txt（YOLO）**。

> 例如 `images/a/b/cat.jpg`：
>
> * JSON 候选：`labels/a/b/cat.json` 或 `annotations/a/b/cat.json`
> * YOLO 候选：`labels/a/b/cat.txt`

---

## 安装 & 依赖

* Python 3.9+（建议）
* PyTorch + CUDA（与本机驱动匹配）
* 其它：`torchvision`, `opencv-python`, `numpy`, `Pillow`, `tqdm`

```bash
pip install torch torchvision opencv-python numpy pillow tqdm
```

### 准备 DINOv3 代码与权重

* `--dinov3_repo`：本地 `dinov3-main` 仓库路径（用于 `torch.hub.load(..., source="local")`）。
* `--weights_dir`：预训练权重目录（需包含：
  `dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`）。

示例：

```bash
# 假设已在 /opt/models 下克隆并放置权重
/opt/models/dinov3-main/
/opt/models/weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
```

---

## 命令行用法

```bash
python build_dino_dataset.py \
  --dataset_root /data/peanut \
  --out_root /data/peanut_out \
  --gpus 0 1 2 3 \
  --dinov3_repo /opt/models/dinov3-main \
  --weights_dir /opt/models/weights \
  --model_name dinov3_vitl16 \
  --image_size 768 \
  --patch_size 16 \
  --jpeg_quality 90 \
  --compress_npz
```

参数说明：

* `--dataset_root`：数据根目录（含 train/valid/test）。
* `--out_root`：输出目录（保存中间分片及最终 `*.npz`）。
* `--gpus`：可用 GPU ID 列表（如 `0 1 2`）。按数量自动切分任务。
* `--dinov3_repo`：本地 `dinov3-main` 路径。
* `--weights_dir`：预训练权重目录。
* `--model_name`：当前支持 `dinov3_vitl16`。
* `--image_size`：长边 resize 尺寸（**需能被 `patch_size` 整除**后保存）。
* `--patch_size`：ViT patch 大小（常见为 16）。
* `--jpeg_quality`：原图保存为 JPG 的质量（0–100）。
* `--compress_npz`：开启则对最终 `npz` 使用压缩。

输出：

* `train_dino_dataset.npz`
* `valid_dino_dataset.npz`
* `test_dino_dataset.npz`

---

## 生成内容与键名规范

对每张 `some_image.jpg`，写入以下数组：

* `some_image.jpg_features`：`float16`（默认）二维数组，形状 **(H'×W', C)**。

    * **来源**：`model.get_intermediate_layers(..., reshape=True, norm=True)`，取最后一层特征并展平为 `(HW, C)`。
    * `C` 依模型而定（ViT-L/16 为 1024）。
* `some_image.jpg_image_jpeg`：`uint8` 一维数组（字节流），原始 BGR 图经 `cv2.imencode('.jpg', quality)` 压缩后得到。
* `some_image.jpg_image_hw`：`int32`，形如 `[H, W, C]`（原图尺寸与通道）。
* `some_image.jpg_label_bytes`：`uint8` 一维数组（字节流）。

    * 若存在 **JSON**：原样写入（需能被 `json.loads` 解析）。
    * 若仅有 **YOLO `.txt`**：

        * 支持三种格式：

            * 仅框：`cls cx cy w h`
            * 仅多边形：`cls x1 y1 x2 y2 ...`（归一化）
            * 框 + 多边形：`cls cx cy w h x1 y1 ...`
        * 解析后转换为 **COCO-JSON**（像素坐标），失败则**退回**写入原 YOLO 文本。

> **注意**：
>
> * YOLO 中的坐标视为**归一化到 \[0,1]**；写入 JSON 时已换算为像素坐标并裁剪到图像边界。
> * 若多边形能形成有效外接框且未显式提供 bbox，则由 polygon 计算 bbox。

---

## 下游加载示例

```python
import numpy as np, cv2, json

npz = np.load('/data/peanut_out/train_dino_dataset.npz')
key = 'some_image.jpg'

feats = npz[f'{key}_features']     # (HW, C), float16
jpg   = npz[f'{key}_image_jpeg']   # uint8 bytes
H, W, C = npz[f'{key}_image_hw']   # 原图尺寸

# 还原图像（BGR）
img_bgr = cv2.imdecode(jpg, cv2.IMREAD_COLOR)

# 解析标签
lb_bytes = bytes(memoryview(npz[f'{key}_label_bytes']))
if not lb_bytes:
    ann = None
else:
    try:
        ann = json.loads(lb_bytes.decode('utf-8'))  # COCO-JSON 情况
    except Exception:
        ann = lb_bytes.decode('utf-8')               # YOLO 原文
```

> 若需要将 `(HW, C)` 复原为栅格 `(H', W', C)`：
>
> * 先通过 `features.shape[0]` 与已知 patch 栅格（由 `resize_transform` 计算）求出 `H'`、`W'`，再 `reshape(H', W', C)`。

---

## 运行过程与内部机制

1. **样本切分**：将每个 split 的所有图片 `np.array_split(..., len(gpus))` 按 GPU 数量均分。
2. **多进程池**：为每个 GPU 启一个进程，`torch.cuda.set_device(gpu_id)` 固定设备。
3. **模型加载**：从 `--dinov3_repo` 以 `torch.hub.load(..., source='local')` 构建模型，并从 `--weights_dir` 加载权重。
4. **预处理**：

    * BGR→RGB→PIL；
    * `resize_transform`：长边= `image_size`，短边按比例，并向下取整到 `patch_size` 的整数倍；
    * 标准化到 ImageNet mean/std。
5. **特征抽取**：`inference_mode + autocast(float16)`；调用 `get_intermediate_layers(..., reshape=True, norm=True)`，取最后一层，得到 `(C,H',W') → (HW, C)`。
6. **打包**：为每张图写入四个键（特征、原图 JPEG、尺寸、标签），过程先写入**临时分片** `tmp_*.npz`。
7. **流式合并**：所有分片通过 zip 流式拷贝到最终输出 `*_dino_dataset.npz`；可选压缩。
8. **清理**：合并后删除临时分片。

---

## 性能与内存建议

* **GPU 利用**：合理设置 `--gpus` 与磁盘 IO；NVMe 盘能显著减少瓶颈。
* **显存**：`autocast(float16)` 已降低占用；如仍不足，可适度降低 `--image_size`。
* **进程数**：与任务数相同（最多为 GPU 数），通常无需额外调参。
* **JPEG 质量**：`--jpeg_quality` 越小，`npz` 越小但有损更明显。



核心模块：

* **`extract_features`**：DINOv3 特征抽取与 `(HW, C)` 排布。
* **`_build_label_bytes`**：标签读取（JSON 优先）与 YOLO→COCO 转换。
* **`worker`**：每 GPU 进程的处理逻辑。
* **`stream_merge`**：临时分片的 zip 流式合并。

---

## 训练端对接提示

下游训练脚本只需：

```python
npz = np.load('.../train_dino_dataset.npz')
key = 'some_image.jpg'
feats = npz[f'{key}_features']      # (HW, C)
jpg   = npz[f'{key}_image_jpeg']
hw    = npz[f'{key}_image_hw']
lab   = bytes(memoryview(npz[f'{key}_label_bytes'])).decode('utf-8')
```

# `train_gai.py` 训练脚本（README）

> 用 **DINOv3** 提取的特征 `(HW, C)` 作为 backbone 输入，训练一个统一的 **检测 / 语义分割 / （可选）分类** 轻量级多任务头（TensorFlow/Keras）。支持 **mIoU（seg）+ mAP\@0.5（det）+ seg\_map（像素级 AP）** 指标评估。

---

## 1. 工作原理概览

* **输入**：来自上游“特征打包器”的 `*_dino_dataset.npz`（详见对应 README）。每张图对应四个键：

    * `{key}_features`：`(HW, C)`，通常 `C=1024`（ViT-L/16），`H×W = H'×W'` 为 patch 网格尺寸。
    * `{key}_image_hw`：`[H0, W0, 3]` 原图尺寸。
    * `{key}_label_bytes`：COCO-JSON 或 YOLO 文本（模型内自动解析并可从 YOLO→COCO）。
    * `{key}_image_jpeg`：原图 JPEG 字节（训练头部时不必使用）。
* **数据对齐**：通过 `resize_rule` 复现上游预处理（长边 = `image_size`，短边按比例；宽度向下取整使其能被 `patch_size` 整除），得到 `H' = image_size/patch_size`, `W' = new_w/patch_size`。
* **模型**：`PatchAnchorHead`

    * 输入 `(B, H', W', C)` 特征图；
    * 检测分支（per-cell anchor）：输出 `obj(1) / cls(K) / box(4: tx,ty,tw,th)`；
    * 分割分支：转置卷积逐步上采样回到像素级 `(H', W') → (image_size, new_w)`（当 `patch_size=16` 时总 16× 上采样）；
    * 训练损失：`focal(obj) + focal(cls) + IoU(box, pos) + (BCE+Dice)(seg)`。
* **评估**：

    * **Seg mIoU**：阈值 0.5 的二值化 IoU；
    * **Seg mAP（seg\_map）**：像素级 AP（对每张图的像素概率展开计算 AP，再求均值）；
    * **Det mAP\@0.5**：以 per-cell 分数 `sigmoid(obj)*sigmoid(cls)` 排序 + NMS，再与 GT（由 per-cell target 反解）匹配。

---

## 2. 环境依赖

* Python ≥ 3.9
* TensorFlow 2.12+（或与本机 CUDA/驱动匹配的 TF 版本）
* 其它：`numpy`, `opencv-python`, `tqdm`


---

## 3. 数据要求与约定

* 使用上游脚本生成的 `*_dino_dataset.npz`：

    * `{key}_features`：`(HW, C)`；训练时 reshape → `(H', W', C)`；
    * `{key}_image_hw`：用于将标签从原尺寸缩放到 `image_size × new_w`；
    * `{key}_label_bytes`：

        * **优先 COCO-JSON**：结构 `{width,height, anns:[{category_id, bbox?, segmentation?}]}`；
        * 若为 **YOLO 文本**，本脚本会自动解析（支持仅框、仅 polygon、框+polygon），并转换到 COCO 风格（像素坐标）；
    * 标签缺失时将产生空标注（跳过对应损失）。

---

## 4. 训练/验证命令示例

```bash
CUDA_VISIBLE_DEVICES=2 \
python train_gai.py \
  --train_npz /path/to/train_dino_dataset.npz \
  --valid_npz /path/to/valid_dino_dataset.npz \
  --image_size 768 \
  --patch_size 16 \
  --epochs 50 \
  --lr 1e-3 \
  --augment
```

### 参数说明

* `--train_npz` / `--valid_npz`：训练/验证特征包路径。
* `--image_size`：长边 resize 尺寸（需与上游一致，且能被 `patch_size` 整除）。
* `--patch_size`：ViT 的 patch 大小（通常 16）。
* `--epochs`：训练轮数。
* `--lr`：Adam 学习率。
* `--batch_size`：默认 32（**建议保持 1**，不同样本 `new_w` 不同，便于逐样本训练）。
* `--num_classes`：≤0 则**自动推断**（扫描标注 `max(category_id)+1`）。
* `--augment`：启用基础增强（当前为水平翻转示例）。

> **多卡**：当前实现以 **单进程单卡** 运行；如需分布式，请自行封装 `strategy` 或改写为 `tf.distribute`。

---

## 5. 训练过程与日志

* 每个 epoch：

    * 逐样本生成 `(feats2d, obj, cls, box, seg_mask, aux)` 并执行 `trainer.train_step(...)`；
    * `tqdm` 实时显示 `loss / loss_obj / loss_cls / loss_box / loss_seg` 的滑动均值；
* 每个 epoch 结束后运行验证：

    * 输出：`Seg mIoU | Seg mAP(pixels) | Det mAP@0.5 | Det mean IoU(TP)`；
* 训练完成后保存权重：`patch_head_tf.ckpt`（Keras weights）。

---

## 6. 模型细节（PatchAnchorHead）

* **Stem**：两个 `Conv2D(ch,3)` 提取/融合局部上下文；
* **Detection head**：再堆两层 `Conv2D(ch,3)` 后接三个 `1×1` 头：

    * `det_obj`（logits, 1 通道）
    * `det_cls`（logits, K 通道）
    * `det_box`（线性值, 4 通道），训练时以 cell 坐标系的 `(tx,ty,tw,th)` 回归；
* **Seg head**：`Conv → Deconv(×2) → Conv → Deconv(×2) ...` 堆叠到与像素对齐的分辨率；
* **解码框**：`decode_boxes` 将 `(tx,ty,tw,th)` 解码到像素 `(cx,cy,w,h)`，`tx,ty` 经过 `sigmoid` 限定在 cell 内，`tw,th` 用 `softplus` 保正；
* **损失**：

    * `sigmoid_focal_loss(obj)` + `sigmoid_focal_loss(cls)`；
    * `iou_loss_xywh`（**仅正样本位置**）
    * `bce_dice_loss(seg)`；

---

## 7. 指标计算

* **Seg mIoU**：二值化后像素 IoU 均值；
* **Seg mAP（seg\_map）**：

    * 将 `(H, W)` 概率图展平为向量；
    * 按分数降序累积 TP/FP，积分得到每图 AP；
    * 对有前景的样本求均值；
* **Det mAP\@0.5**：

    * `score = sigmoid(obj) * sigmoid(cls)`，展平排序；
    * 过滤 `conf_thr`，经 `tf.image.non_max_suppression`（`nms_iou`）；
    * 与 GT（由 per-cell target 反解的 `xyxy`）做一对一匹配，IoU≥0.5 计 TP；
* **Det mean IoU (TP)**：所有 TP 的 IoU 平均值。

---

## 8. 下游/推理提示

* **独立推理**：可复用 `ValEvaluator._predict_single` 的流程（`obj/cls`→打分、decode→NMS、`sigmoid(seg)` 得概率图）。
* **多类别**：确保 `category_id ∈ [0, K-1]`（或在加载时 clamp）。
* **结果可视化**：

    * 分割：`(seg_prob>=0.5).astype(uint8)` 与原图混合显示；
    * 检测：`xyxy` 画框 + 分数文本；

---

## 9. 性能与实践建议

* **Batch=1**：不同样本 `new_w` 往往不同，固定 batch 需要按宽度分桶或动态 padding；当前实现默认逐样本训练更稳妥。
* **学习率**：`1e-3` 对小头部通常足够；若不稳定可降至 `3e-4`。
* **类别不均衡**：可调 `focal` 的 `alpha`/`gamma`；也可对 `obj/cls` 分支设置不等权重。
* **显存/速度**：`image_size` 越大、`C` 越大越耗显存；必要时减小 `image_size` 或在特征抽取阶段改用 `vit-b/16`。

---

## 10. 常见问题（FAQ）

**Q1. 为何建议 `batch_size=1`？**
因为 `new_w` 由原图宽高比决定，同一 batch 内各样本网格宽度不同会导致张量形状不一致。

**Q2. YOLO polygon 如何处理？**
按归一化坐标解析到像素，自动裁剪到边界，并在必要时由 polygon 计算外接框。

**Q3. 没有标注能训练吗？**
能跑通但只会优化分割/检测中可计算的项；若完全无 GT，指标会退化为 0。

**Q4. 指标与 COCO 官方实现是否可比？**
检测仅计算 **AP\@0.5** 且是简化实现；seg\_map 为像素级 AP，与通用语义分割 mAP 的定义接近但不完全等同。

---

## 11. 最小可运行示例

```bash
CUDA_VISIBLE_DEVICES=0 \
python train_gai.py \
  --train_npz /data/sample/train_dino_dataset.npz \
  --valid_npz /data/sample/valid_dino_dataset.npz \
  --image_size 768 --patch_size 16 \
  --epochs 10 --lr 3e-4 --augment
```

期望控制台输出示例（片段）：

```
Epoch 1/10: 100%|████| ... | loss=1.23 loss_obj=0.08 loss_cls=0.11 loss_box=0.45 loss_seg=0.59
[Valid] Seg mIoU=0.4123 | Seg mAP(pixels)=0.5031 | Det mAP@0.5=0.2875 | Det mean IoU(TP)=0.6120
...
Saved weights -> patch_head_tf.ckpt
```

---

## 12. 代码结构导航

* **数据**：`DinoNPZDataset`（解析/增强/target 构造）
* **模型**：`PatchAnchorHead`（多任务头）
* **损失**：`sigmoid_focal_loss` / `iou_loss_xywh` / `bce_dice_loss`
* **训练器**：`Trainer`（一步一图）
* **评估器**：`ValEvaluator`（seg mIoU / seg\_map / det AP\@0.5 / det mean IoU）
* **入口**：`main()`（参数解析 → 数据集 → 训练 → 验证 → 保存权重）

---

## 13. 扩展方向

* **更强上采样头**：替换为 U-Net 形解码器或添加 skip features；
* **多层特征融合**：上游导出多层 token（浅层细节 + 深层语义），在 head 内做 FPN 融合；
* **更规范的评测**：引入 pycocotools，扩展到 `AP@[.5:.95]`；
* **多卡/混合精度**：封装 `tf.distribute.MirroredStrategy` 与 `tf.keras.mixed_precision`。

---



