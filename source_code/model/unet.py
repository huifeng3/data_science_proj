"""
U-Net Model with ResNet34 Backbone
For background removal / human segmentation in ID photo generation.

Architecture:
- Encoder: ResNet34 (pretrained on ImageNet) as feature extractor
- Decoder: Symmetric upsampling path with skip connections
- Output: Single-channel segmentation mask (person vs background)

References:
- Ronneberger et al., "U-Net: Convolutional Networks for Biomedical Image Segmentation", 2015
- He et al., "Deep Residual Learning for Image Recognition", 2016
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet34


class DoubleConv(nn.Module):
    """Two consecutive 3x3 convolutions with BatchNorm and ReLU."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNetResNet34(nn.Module):
    """
    U-Net with ResNet34 encoder for background removal.

    Input:  RGB image (3, H, W)
    Output: Segmentation mask (1, H, W) — values in [0, 1]
            1 = person/foreground, 0 = background
    """

    def __init__(self, pretrained=True):
        super().__init__()

        # Load pretrained ResNet34 as encoder
        resnet = resnet34(pretrained=pretrained)

        # Encoder stages (use first few layers of ResNet)
        self.encoder_init = nn.Sequential(
            resnet.conv1,       # (3, H, W) → (64, H/2, W/2)
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,     # (64, H/2, W/2) → (64, H/4, W/4)
        )
        self.encoder1 = resnet.layer1  # (64, H/4, W/4)
        self.encoder2 = resnet.layer2  # (128, H/8, W/8)
        self.encoder3 = resnet.layer3  # (256, H/16, W/16)
        self.encoder4 = resnet.layer4  # (512, H/32, W/32)

        # Bottleneck
        self.bottleneck = DoubleConv(512, 1024)

        # Decoder with skip connections
        self.up4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.decoder4 = DoubleConv(1024, 512)

        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.decoder3 = DoubleConv(512, 256)

        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.decoder2 = DoubleConv(256, 128)

        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.decoder1 = DoubleConv(128, 64)

        # Final output layer
        self.final_conv = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, x):
        # Encoder path
        e0 = self.encoder_init(x)    # (64, H/4, W/4)
        e1 = self.encoder1(e0)       # (64, H/4, W/4)
        e2 = self.encoder2(e1)       # (128, H/8, W/8)
        e3 = self.encoder3(e2)       # (256, H/16, W/16)
        e4 = self.encoder4(e3)       # (512, H/32, W/32)

        # Bottleneck
        b = self.bottleneck(e4)      # (1024, H/32, W/32)

        # Decoder path with skip connections
        d4 = self.up4(b)             # (512, H/16, W/16)
        d4 = torch.cat([d4, e4], dim=1)  # Skip connection
        d4 = self.decoder4(d4)       # (512, H/16, W/16)

        d3 = self.up3(d4)            # (256, H/8, W/8)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.decoder3(d3)       # (256, H/8, W/8)

        d2 = self.up2(d3)            # (128, H/4, W/4)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.decoder2(d2)       # (128, H/4, W/4)

        d1 = self.up1(d2)            # (64, H/2, W/2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.decoder1(d1)       # (64, H/2, W/2)

        # Output mask
        out = self.final_conv(d1)    # (1, H/2, W/2)
        out = F.interpolate(out, size=x.shape[2:], mode='bilinear', align_corners=False)
        out = torch.sigmoid(out)

        return out


def load_model(checkpoint_path, device='cpu'):
    """Load a trained model from checkpoint."""
    model = UNetResNet34(pretrained=False)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    return model


if __name__ == '__main__':
    # Quick model test
    model = UNetResNet34(pretrained=True)
    x = torch.randn(1, 3, 512, 512)
    out = model(x)
    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Output range: [{out.min():.4f}, {out.max():.4f}]")
    print(f"Total params: {sum(p.numel() for p in model.parameters()):,}")
