"""Lane network: ImageNet MobileNetV3-Small encoder, light FPN decoder, 5 output maps."""

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

W, H = 448, 256
CHANNELS = 32


def block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_in, 3, 1, 1, groups=c_in, bias=False), nn.BatchNorm2d(c_in), nn.ReLU(True),
        nn.Conv2d(c_in, c_out, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(True),
    )


class LaneNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = timm.create_model("mobilenetv3_small_100", features_only=True, pretrained=False)
        channels = self.encoder.feature_info.channels()
        self.reduce = nn.ModuleList(nn.Conv2d(c + 2, CHANNELS, 1) for c in channels[1:])
        self.fuse = nn.ModuleList(block(CHANNELS, CHANNELS) for _ in channels[1:])
        self.head = nn.Conv2d(CHANNELS, 5, 3, 1, 1)
        nn.init.constant_(self.head.bias, -4.0)

    @staticmethod
    def with_coords(x):
        n, _, h, w = x.shape
        xs = torch.linspace(-1, 1, w).view(1, 1, 1, w).expand(n, 1, h, w)
        ys = torch.linspace(-1, 1, h).view(1, 1, h, 1).expand(n, 1, h, w)
        return torch.cat([x, xs, ys], 1)

    def forward(self, x):
        features = self.encoder(x)[1:]  # decode down to stride 4 only
        y = None
        for level in range(len(features) - 1, -1, -1):
            z = self.reduce[level](self.with_coords(features[level]))
            if y is not None:
                z = z + F.interpolate(y, size=z.shape[-2:], mode="bilinear", align_corners=False)
            y = self.fuse[level](z)
        return F.interpolate(self.head(y), scale_factor=2, mode="bilinear", align_corners=False)


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_input(images):
    """uint8 BGR (N,H,W,3) -> normalised RGB tensor."""
    x = torch.from_numpy(np.ascontiguousarray(images[..., ::-1])).permute(0, 3, 1, 2).float() / 255
    return (x - MEAN) / STD
