# -*- coding: utf-8 -*-
"""
效率指标测试脚本

测试指标:
- 参数量 (Params)
- FLOPs
- 推理时间 (Inference Time)
- GPU内存使用 (GPU Memory)

使用方法:
cd /home/siton02/md0/crf/dino_gan
python -m src.benchmark_efficiency --device cuda:0
"""

import os
import time
import torch
import torch.nn as nn
import argparse

from .models.encoders.dinov2 import DINOv2Encoder
from .models.decoders.hdmnet import HDMNetDecoder
from .models.decoders.slowfast_v3 import SlowFastDecoderV3


def count_parameters(model):
    """计算模型参数量"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def measure_flops_manual(model, input_shape, device='cuda'):
    """手动估算FLOPs (简化版)"""
    # 注意: 这是粗略估算，实际FLOPs可能不同
    return None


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


def benchmark_encoder(encoder, encoder_name, device='cuda', img_size=448):
    """测试Encoder效率"""
    print(f"\n{'='*60}")
    print(f"Encoder: {encoder_name}")
    print(f"{'='*60}")

    encoder.eval()
    dummy_input = torch.randn(1, 3, img_size, img_size).to(device)

    # 参数量
    total_params, trainable_params = count_parameters(encoder)
    print(f"Total Params:     {total_params / 1e6:.2f}M")
    print(f"Trainable Params: {trainable_params / 1e6:.2f}M")

    # 推理时间
    avg_time, min_time, max_time = measure_inference_time(encoder, dummy_input, device=device)
    print(f"Inference Time:   {avg_time:.2f}ms (min: {min_time:.2f}, max: {max_time:.2f})")

    # GPU内存
    gpu_mem = measure_gpu_memory(encoder, dummy_input, device)
    print(f"GPU Memory:       {gpu_mem:.2f}GB")

    return {
        'params': total_params / 1e6,
        'inference_ms': avg_time,
        'gpu_mem_gb': gpu_mem
    }


def benchmark_decoder(decoder, decoder_name, in_channels, device='cuda', feat_size=28, img_size=448):
    """测试Decoder效率"""
    print(f"\n{'='*60}")
    print(f"Decoder: {decoder_name}")
    print(f"{'='*60}")

    decoder.eval()

    # 测试输入 (模拟encoder输出)
    query_feat = torch.randn(1, in_channels, feat_size, feat_size).to(device)
    support_feat = torch.randn(1, in_channels, feat_size, feat_size).to(device)
    support_mask = torch.randint(0, 2, (1, 1, img_size, img_size)).float().to(device)

    # 参数量
    total_params, trainable_params = count_parameters(decoder)
    print(f"Total Params:     {total_params / 1e6:.2f}M")
    print(f"Trainable Params: {trainable_params / 1e6:.2f}M")

    # 推理时间
    avg_time, min_time, max_time = measure_inference_time(
        decoder, (query_feat, support_feat, support_mask), device=device
    )
    print(f"Inference Time:   {avg_time:.2f}ms (min: {min_time:.2f}, max: {max_time:.2f})")

    # GPU内存
    gpu_mem = measure_gpu_memory(decoder, (query_feat, support_feat, support_mask), device)
    print(f"GPU Memory:       {gpu_mem:.2f}GB")

    return {
        'params': total_params / 1e6,
        'inference_ms': avg_time,
        'gpu_mem_gb': gpu_mem
    }


def benchmark_full_model(model, name, device='cuda', img_size=448):
    """测试完整模型效率"""
    print(f"\n{'='*60}")
    print(f"Full Model: {name}")
    print(f"{'='*60}")

    model.eval()

    # 测试输入
    query_img = torch.randn(1, 3, img_size, img_size).to(device)
    support_img = torch.randn(1, 3, img_size, img_size).to(device)
    support_mask = torch.randint(0, 2, (1, 1, img_size, img_size)).float().to(device)

    # 参数量
    total_params, trainable_params = count_parameters(model)
    enc_params, _ = count_parameters(model.encoder)
    dec_params, _ = count_parameters(model.decoder)
    print(f"Encoder Params:   {enc_params / 1e6:.2f}M")
    print(f"Decoder Params:   {dec_params / 1e6:.2f}M")
    print(f"Total Params:     {total_params / 1e6:.2f}M")
    print(f"Trainable Params: {trainable_params / 1e6:.2f}M")

    # 推理时间
    avg_time, min_time, max_time = measure_inference_time(
        model, (query_img, support_img, support_mask), device=device
    )
    print(f"Inference Time:   {avg_time:.2f}ms (min: {min_time:.2f}, max: {max_time:.2f})")

    # GPU内存
    gpu_mem = measure_gpu_memory(model, (query_img, support_img, support_mask), device)
    print(f"GPU Memory:       {gpu_mem:.2f}GB")

    return {
        'enc_params': enc_params / 1e6,
        'dec_params': dec_params / 1e6,
        'total_params': total_params / 1e6,
        'trainable_params': trainable_params / 1e6,
        'inference_ms': avg_time,
        'gpu_mem_gb': gpu_mem
    }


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

    results = {}

    # ========== 测试 Encoder ==========
    encoder_name = 'dinov3_vits16plus'
    print(f"\nLoading encoder: {encoder_name}...")
    encoder = DINOv2Encoder(model_name=encoder_name, freeze=True).to(device)

    enc_results = benchmark_encoder(encoder, encoder_name, device, img_size)
    results['encoder'] = enc_results

    in_channels = encoder.embed_dim  # 384 for ViT-S
    feat_size = img_size // encoder.patch_size  # 28 for 448/16

    # ========== 测试 Decoders ==========
    # HDMNet Decoder
    print(f"\nLoading decoder: HDMNet...")
    hdmnet = HDMNetDecoder(in_channels=in_channels).to(device)
    hdmnet_results = benchmark_decoder(hdmnet, 'HDMNet', in_channels, device, feat_size, img_size)
    results['hdmnet'] = hdmnet_results

    del hdmnet
    torch.cuda.empty_cache()

    # DKMNet (SlowFast V3) Decoder
    print(f"\nLoading decoder: DKMNet...")
    dkmnet = SlowFastDecoderV3(in_channels=in_channels).to(device)
    dkmnet_results = benchmark_decoder(dkmnet, 'DKMNet', in_channels, device, feat_size, img_size)
    results['dkmnet'] = dkmnet_results

    del dkmnet
    torch.cuda.empty_cache()

    # ========== 测试完整模型 ==========
    print("\n" + "="*60)
    print("Full Model Benchmarks")
    print("="*60)

    # DINOv3-S + HDMNet
    encoder1 = DINOv2Encoder(model_name=encoder_name, freeze=True).to(device)
    hdmnet1 = HDMNetDecoder(in_channels=in_channels).to(device)
    full_model1 = FullModel(encoder1, hdmnet1).to(device)
    full1 = benchmark_full_model(full_model1, 'DINOv3-S + HDMNet', device, img_size)
    results['full_hdmnet'] = full1

    del encoder1, hdmnet1, full_model1
    torch.cuda.empty_cache()

    # DINOv3-S + DKMNet
    encoder2 = DINOv2Encoder(model_name=encoder_name, freeze=True).to(device)
    dkmnet2 = SlowFastDecoderV3(in_channels=in_channels).to(device)
    full_model2 = FullModel(encoder2, dkmnet2).to(device)
    full2 = benchmark_full_model(full_model2, 'DINOv3-S + DKMNet', device, img_size)
    results['full_dkmnet'] = full2

    # ========== 汇总结果 (Markdown格式) ==========
    print(f"\n{'='*60}")
    print("Summary (Markdown Format)")
    print(f"{'='*60}")

    print("\n### Encoder")
    print(f"| Model | Params (M) | Inference (ms) | GPU Mem (GB) |")
    print(f"|-------|------------|----------------|--------------|")
    print(f"| DINOv3-ViT-S/14+ | {enc_results['params']:.2f} | {enc_results['inference_ms']:.2f} | {enc_results['gpu_mem_gb']:.2f} |")

    print("\n### Decoder")
    print(f"| Decoder | Params (M) | Inference (ms) | GPU Mem (GB) |")
    print(f"|---------|------------|----------------|--------------|")
    print(f"| HDMNet | {hdmnet_results['params']:.2f} | {hdmnet_results['inference_ms']:.2f} | {hdmnet_results['gpu_mem_gb']:.2f} |")
    print(f"| **DKMNet** | **{dkmnet_results['params']:.2f}** | **{dkmnet_results['inference_ms']:.2f}** | **{dkmnet_results['gpu_mem_gb']:.2f}** |")

    print("\n### Full Model (Encoder + Decoder)")
    print(f"| Model | Enc (M) | Dec (M) | Total (M) | Inference (ms) | GPU Mem (GB) |")
    print(f"|-------|---------|---------|-----------|----------------|--------------|")
    print(f"| DINOv3-S + HDMNet | {full1['enc_params']:.2f} | {full1['dec_params']:.2f} | {full1['total_params']:.2f} | {full1['inference_ms']:.2f} | {full1['gpu_mem_gb']:.2f} |")
    print(f"| **DINOv3-S + DKMNet** | **{full2['enc_params']:.2f}** | **{full2['dec_params']:.2f}** | **{full2['total_params']:.2f}** | **{full2['inference_ms']:.2f}** | **{full2['gpu_mem_gb']:.2f}** |")

    # 计算提升
    param_reduction = (full1['dec_params'] - full2['dec_params']) / full1['dec_params'] * 100
    speed_improvement = (full1['inference_ms'] - full2['inference_ms']) / full1['inference_ms'] * 100

    print(f"\n### 对比")
    print(f"- DKMNet Decoder 参数量减少: {param_reduction:.1f}%")
    print(f"- 推理速度提升: {speed_improvement:.1f}%" if speed_improvement > 0 else f"- 推理速度变化: {speed_improvement:.1f}%")

    print("\n[Done]")


if __name__ == '__main__':
    main()
