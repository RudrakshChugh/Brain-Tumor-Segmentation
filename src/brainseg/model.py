"""U-Net for single-channel FLAIR abnormality segmentation."""
from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        groups = min(8, out_channels)
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet(nn.Module):
    """Vanilla U-Net baseline. Input (B, 1, H, W), output logits (B, 1, H, W)."""

    def __init__(self, in_channels: int = 1, base_channels: int = 32) -> None:
        super().__init__()
        c = base_channels
        self.enc1 = ConvBlock(in_channels, c)
        self.enc2 = ConvBlock(c, c * 2)
        self.enc3 = ConvBlock(c * 2, c * 4)
        self.enc4 = ConvBlock(c * 4, c * 8)
        self.bottleneck = ConvBlock(c * 8, c * 16)
        self.pool = nn.MaxPool2d(2)

        self.up4 = nn.ConvTranspose2d(c * 16, c * 8, 2, stride=2)
        self.dec4 = ConvBlock(c * 16, c * 8)
        self.up3 = nn.ConvTranspose2d(c * 8, c * 4, 2, stride=2)
        self.dec3 = ConvBlock(c * 8, c * 4)
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, 2, stride=2)
        self.dec2 = ConvBlock(c * 4, c * 2)
        self.up1 = nn.ConvTranspose2d(c * 2, c, 2, stride=2)
        self.dec1 = ConvBlock(c * 2, c)
        self.head = nn.Conv2d(c, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class AttentionGate(nn.Module):
    """Attention gate for skip connections (Oktay et al., 2018)."""

    def __init__(self, skip_channels: int, gate_channels: int) -> None:
        super().__init__()
        inter = max(skip_channels // 2, 1)
        self.skip_proj = nn.Conv2d(skip_channels, inter, 1, bias=False)
        self.gate_proj = nn.Conv2d(gate_channels, inter, 1, bias=False)
        self.psi = nn.Sequential(nn.Conv2d(inter, 1, 1), nn.Sigmoid())

    def forward(self, skip: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        if gate.shape[-2:] != skip.shape[-2:]:
            gate = nn.functional.interpolate(
                gate, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
        alpha = self.psi(torch.relu(self.skip_proj(skip) + self.gate_proj(gate)))
        return skip * alpha


class AttentionUNet(UNet):
    """U-Net with attention gates on every skip connection."""

    def __init__(self, in_channels: int = 1, base_channels: int = 32) -> None:
        super().__init__(in_channels=in_channels, base_channels=base_channels)
        c = base_channels
        self.att4 = AttentionGate(c * 8, c * 16)
        self.att3 = AttentionGate(c * 4, c * 8)
        self.att2 = AttentionGate(c * 2, c * 4)
        self.att1 = AttentionGate(c, c * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(b), self.att4(e4, b)], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), self.att3(e3, d4)], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), self.att2(e2, d3)], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), self.att1(e1, d2)], dim=1))
        return self.head(d1)


def build_model(name: str = "unet", base_channels: int = 32) -> nn.Module:
    name = name.lower()
    if name in {"unet", "vanilla", "baseline"}:
        return UNet(base_channels=base_channels)
    if name in {"attention", "attention_unet", "attention-unet"}:
        return AttentionUNet(base_channels=base_channels)
    raise ValueError(f"Unknown model name: {name}")
