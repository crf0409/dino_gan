# -*- coding: utf-8 -*-
"""
ResNet Encoder for Few-Shot Segmentation
"""

import torch
import torch.nn as nn
import torchvision.models as models


class ResNetEncoder(nn.Module):
    """
    ResNet-50/101 Encoder

    输出多尺度特征 (layer2, layer3, layer4)
    """

    def __init__(self, backbone='resnet50', pretrained=True, freeze=True):
        super().__init__()

        # 加载预训练模型
        if backbone == 'resnet50':
            resnet = models.resnet50(weights='IMAGENET1K_V1' if pretrained else None)
            self.out_channels = [512, 1024, 2048]
        elif backbone == 'resnet101':
            resnet = models.resnet101(weights='IMAGENET1K_V1' if pretrained else None)
            self.out_channels = [512, 1024, 2048]
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        # 提取各层
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

        # 冻结参数
        if freeze:
            self._freeze()

    def _freeze(self):
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, x):
        """
        Args:
            x: (B, 3, H, W) 输入图像

        Returns:
            feats: list of features from layer2, layer3, layer4
                   shapes: [(B, 512, H/8, W/8), (B, 1024, H/16, W/16), (B, 2048, H/32, W/32)]
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        feat2 = self.layer2(x)   # 1/8
        feat3 = self.layer3(feat2)  # 1/16
        feat4 = self.layer4(feat3)  # 1/32

        return [feat2, feat3, feat4]

    def get_out_channels(self):
        """返回输出通道数"""
        return self.out_channels
