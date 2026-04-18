# -*- coding: utf-8 -*-
"""
效率指标测试脚本

使用方法:
cd /home/siton02/md0/crf/dino_gan
CUDA_VISIBLE_DEVICES=0 python benchmark_efficiency.py
"""

import os
import sys
import time
import torch
import torch.nn as nn
import argparse

# 添加src路径
src_path = os.path.join(os.path.dirname(__file__), 'src')
sys.path.insert(0, src_path)

# 直接导入模块文件，避免package导入问题
import importlib.util

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

dinov2_module = load_module('dinov2', os.path.join(src_path, 'models/encoders/dinov2.py'))
hdmnet_module = load_module('hdmnet', os.path.join(src_path, 'models/decoders/hdmnet.py'))
slowfast_v3_module = load_module('slowfast_v3', os.path.join(src_path, 'models/decoders/slowfast_v3.py'))

DINOv2Encoder = dinov2_module.DINOv2Encoder
HDMNetDecoder = hdmnet_module.HDMNetDecoder
SlowFastDecoderV3 = slowfast_v3_module.SlowFastDecoderV3


def count_parameters(model):
    """计算模型参数量"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def measure_inference_time(model, input_data, num_warmup=10, num_runs=50, device='cuda'):
    """测量推理时间"""
    model.eval()

    # Warmup
    with torch.no_grad():
        for _ in range(num_warmup):
            if isinstance(input_data, (list, tuple)):
                _ = model(*input_data)
            else:
                _ = model(input_data)

    torch.cuda.synchronize()

    # Measure
    times = []
    with torch.no_grad():
        for _ in range(num_runs):
            start = time.perf_counter()
            if isinstance(input_data, (list, tuple)):
                _ = model(*input_data)
            else:
                _ = model(input_data)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)  # ms

    return sum(times) / len(times), min(times), max(times)


def measure_gpu_memory(model, input_data, device='cuda'):
    """测量GPU内存使用"""
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.empty_cache()

    model.eval()
    with torch.no_grad():
        if isinstance(input_data, (list, tuple)):
            _ = model(*input_data)
        else:
            _ = model(input_data)

    torch.cuda.synchronize()
    peak_memory = torch.cuda.max_memory_allocated(device) / (1024 ** 3)  # GB

    return peak_memory


class FullModel(nn.Module):
    """完整模型 (Encoder + Decoder)"""
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, query_img, support_img, support_mask):
        query_feat = self.encoder(query_img)[0]
        support_feat = self.encoder(support_img)[0]
        pred = self.decoder(query_feat, support_feat, support_mask)
        return pred


def main():
    parser = argparse.ArgumentParser(description='Benchmark model efficiency')
    parser.add_argument('--device', type=str, default='cuda:0', help='Device to use')
    parser.add_argument('--img_size', type=int, default=448, help='Input image size')
    args = parser.parse_args()

    device = args.device
    img_size = args.img_size

    print(f"{'='*60}")
    print("Efficiency Benchmark")
    print(f"{'='*60}")
    print(f"Device: {device}")
    print(f"Image Size: {img_size}x{img_size}")
    print(f"PyTorch Version: {torch.__version__}")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # ========== 测试 Encoder ==========
    encoder_name = 'dinov3_vits16plus'
    print(f"\n{'='*60}")
    print(f"Loading encoder: {encoder_name}...")
    print(f"{'='*60}")

    encoder = DINOv2Encoder(model_name=encoder_name, freeze=True).to(device)
    encoder.eval()

    dummy_input = torch.randn(1, 3, img_size, img_size).to(device)
    enc_total, enc_train = count_parameters(encoder)
    print(f"Encoder Params: {enc_total / 1e6:.2f}M (Trainable: {enc_train / 1e6:.2f}M)")

    avg_time, _, _ = measure_inference_time(encoder, dummy_input, device=device)
    print(f"Encoder Inference: {avg_time:.2f}ms")

    gpu_mem = measure_gpu_memory(encoder, dummy_input, device)
    print(f"Encoder GPU Mem: {gpu_mem:.2f}GB")

    in_channels = encoder.embed_dim  # 384
    feat_size = img_size // encoder.patch_size  # 28

    # ========== 测试 Decoders ==========
    query_feat = torch.randn(1, in_channels, feat_size, feat_size).to(device)
    support_feat = torch.randn(1, in_channels, feat_size, feat_size).to(device)
    support_mask = torch.randint(0, 2, (1, 1, img_size, img_size)).float().to(device)

    # HDMNet
    print(f"\n{'='*60}")
    print("Decoder: HDMNet")
    print(f"{'='*60}")

    hdmnet = HDMNetDecoder(in_channels=in_channels).to(device)
    hdmnet.eval()

    hdm_total, hdm_train = count_parameters(hdmnet)
    print(f"Params: {hdm_total / 1e6:.2f}M (Trainable: {hdm_train / 1e6:.2f}M)")

    avg_time, _, _ = measure_inference_time(hdmnet, (query_feat, support_feat, support_mask), device=device)
    print(f"Inference: {avg_time:.2f}ms")

    gpu_mem = measure_gpu_memory(hdmnet, (query_feat, support_feat, support_mask), device)
    print(f"GPU Mem: {gpu_mem:.2f}GB")

    hdmnet_results = {'params': hdm_total / 1e6, 'inference_ms': avg_time, 'gpu_mem': gpu_mem}

    del hdmnet
    torch.cuda.empty_cache()

    # DKMNet
    print(f"\n{'='*60}")
    print("Decoder: DKMNet")
    print(f"{'='*60}")

    dkmnet = SlowFastDecoderV3(in_channels=in_channels).to(device)
    dkmnet.eval()

    dkm_total, dkm_train = count_parameters(dkmnet)
    print(f"Params: {dkm_total / 1e6:.2f}M (Trainable: {dkm_train / 1e6:.2f}M)")

    avg_time, _, _ = measure_inference_time(dkmnet, (query_feat, support_feat, support_mask), device=device)
    print(f"Inference: {avg_time:.2f}ms")

    gpu_mem = measure_gpu_memory(dkmnet, (query_feat, support_feat, support_mask), device)
    print(f"GPU Mem: {gpu_mem:.2f}GB")

    dkmnet_results = {'params': dkm_total / 1e6, 'inference_ms': avg_time, 'gpu_mem': gpu_mem}

    del dkmnet
    torch.cuda.empty_cache()

    # ========== 测试完整模型 ==========
    print(f"\n{'='*60}")
    print("Full Model: DINOv3-S + HDMNet")
    print(f"{'='*60}")

    encoder1 = DINOv2Encoder(model_name=encoder_name, freeze=True).to(device)
    hdmnet1 = HDMNetDecoder(in_channels=in_channels).to(device)
    full1 = FullModel(encoder1, hdmnet1).to(device)
    full1.eval()

    query_img = torch.randn(1, 3, img_size, img_size).to(device)
    support_img = torch.randn(1, 3, img_size, img_size).to(device)
    support_mask = torch.randint(0, 2, (1, 1, img_size, img_size)).float().to(device)

    f1_total, f1_train = count_parameters(full1)
    f1_enc, _ = count_parameters(full1.encoder)
    f1_dec, _ = count_parameters(full1.decoder)
    print(f"Encoder: {f1_enc / 1e6:.2f}M, Decoder: {f1_dec / 1e6:.2f}M, Total: {f1_total / 1e6:.2f}M")

    avg_time1, _, _ = measure_inference_time(full1, (query_img, support_img, support_mask), device=device)
    print(f"Inference: {avg_time1:.2f}ms")

    gpu_mem1 = measure_gpu_memory(full1, (query_img, support_img, support_mask), device)
    print(f"GPU Mem: {gpu_mem1:.2f}GB")

    del encoder1, hdmnet1, full1
    torch.cuda.empty_cache()

    print(f"\n{'='*60}")
    print("Full Model: DINOv3-S + DKMNet")
    print(f"{'='*60}")

    encoder2 = DINOv2Encoder(model_name=encoder_name, freeze=True).to(device)
    dkmnet2 = SlowFastDecoderV3(in_channels=in_channels).to(device)
    full2 = FullModel(encoder2, dkmnet2).to(device)
    full2.eval()

    f2_total, f2_train = count_parameters(full2)
    f2_enc, _ = count_parameters(full2.encoder)
    f2_dec, _ = count_parameters(full2.decoder)
    print(f"Encoder: {f2_enc / 1e6:.2f}M, Decoder: {f2_dec / 1e6:.2f}M, Total: {f2_total / 1e6:.2f}M")

    avg_time2, _, _ = measure_inference_time(full2, (query_img, support_img, support_mask), device=device)
    print(f"Inference: {avg_time2:.2f}ms")

    gpu_mem2 = measure_gpu_memory(full2, (query_img, support_img, support_mask), device)
    print(f"GPU Mem: {gpu_mem2:.2f}GB")

    # ========== 汇总 ==========
    print(f"\n{'='*60}")
    print("Summary (Markdown)")
    print(f"{'='*60}")

    print("\n### 3.3 效率指标")
    print("")
    print("| Model | Encoder | Enc Params | Dec Params | Total Params | Inference (ms) | GPU Mem (GB) |")
    print("|-------|---------|------------|------------|--------------|----------------|--------------|")
    print(f"| EXP-003 | DINOv3-ViT-S/14+ | {f1_enc / 1e6:.2f}M | {hdmnet_results['params']:.2f}M | {f1_total / 1e6:.2f}M | {avg_time1:.2f} | {gpu_mem1:.2f} |")
    print(f"| **EXP-301** | **DINOv3-ViT-S/14+** | **{f2_enc / 1e6:.2f}M** | **{dkmnet_results['params']:.2f}M** | **{f2_total / 1e6:.2f}M** | **{avg_time2:.2f}** | **{gpu_mem2:.2f}** |")

    # 对比
    param_reduce = (hdmnet_results['params'] - dkmnet_results['params']) / hdmnet_results['params'] * 100
    speed_diff = (avg_time1 - avg_time2) / avg_time1 * 100

    print(f"\n**对比:**")
    print(f"- DKMNet Decoder 参数量减少: **{param_reduce:.1f}%** ({hdmnet_results['params']:.2f}M → {dkmnet_results['params']:.2f}M)")
    if speed_diff > 0:
        print(f"- 推理速度提升: **{speed_diff:.1f}%** ({avg_time1:.2f}ms → {avg_time2:.2f}ms)")
    else:
        print(f"- 推理时间变化: {speed_diff:.1f}% ({avg_time1:.2f}ms → {avg_time2:.2f}ms)")

    print("\n[Done]")


if __name__ == '__main__':
    main()
