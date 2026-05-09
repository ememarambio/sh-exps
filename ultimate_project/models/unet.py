# src/ultimate_project/models/unet.py
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from .shvit import D4RTLikeEncoder, D4RTLikeDecoder, SHViT

def _gn_groups(ch):
    for g in (16, 8, 4 ,2, 1):
        if ch % g == 0:
            return g
    return 1

def count_trainable_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

class ConvGNAct(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, bias=False),
            nn.GroupNorm(_gn_groups(out_ch), out_ch),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)

class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = ConvGNAct(in_ch, out_ch)
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(out_ch), out_ch),
        )
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.act = nn.GELU()
    
    def forward(self, x):
        return self.act(self.conv2(self.conv1(x))) + self.skip(x)

class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.block = ResBlock(in_ch, out_ch)

    def forward(self, x):
        return self.block(self.pool(x))

class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.reduce = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.block = ResBlock(out_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F. interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = self.reduce(x)
        x = torch.cat([x, skip], dim =1)
        return self.block(x)
    
class DensePhaseUNet(nn.Module):
    """
    Dense U-Net for SHWFS -> phase regression.
    """

    def __init__(self, in_chans=1, out_chans=1, base_ch=64, nSubaps=32):
        super().__init__()
        self.in_chans = in_chans
        self.out_chans = out_chans
        self.base_ch = base_ch
        self.nSubaps = nSubaps

        c1 = base_ch
        c2 = 2 * base_ch
        c3 = 4 * base_ch
        c4 = 8 * base_ch
        c5 = 16 * base_ch

        # 64x64, 128x128, 160x160, 256x256
        self.stem = ResBlock(in_chans, c1)
        # 32x32, 64x64, 80x80, 128x128
        self.down1 = DownBlock(c1, c2)
        # 16x16, 32x32, 40x40, 64x64
        self.down2 = DownBlock(c2, c3)
        # 8x8, 16x16, 20x20, 32x32    
        self.down3 = DownBlock(c3, c4)
        # 4x4, 8x8, 10x10, 16x16
        self.down4 = DownBlock(c4, c5)

        #4x4, 8x8, 10x10, 16x16 bottleneck
        self.bottleneck = ResBlock(c5, c5)

        #decoder
        self.up4 = UpBlock(c5, c4, c4)
        self.up3 = UpBlock(c4, c3, c3)
        self.up2 = UpBlock(c3, c2, c2)
        self.up1 = UpBlock(c2, c1, c1)

        if nSubaps == 32:
            self.head = nn.Sequential(
                nn.Conv2d(c1, 16 * 5 * 5, kernel_size=3, padding=1),
                nn.PixelShuffle(5),
                nn.Conv2d(16, 16, kernel_size=4, stride=4),
                nn.GELU(),
                nn.Conv2d(16, 1, 3, padding=1)
            )
        elif nSubaps == 20:
            self.head = nn.Sequential(
                nn.Conv2d(c1, 16 * 2 * 2, kernel_size=3, padding=1),
                nn.PixelShuffle(2),
                nn.GELU(),
                nn.Conv2d(16, 1, 3, padding=1)
            )
        elif nSubaps == 16:
            self.head = nn.Sequential(
                nn.Conv2d(c1, 16 * 5 * 5, kernel_size=3, padding=1),
                nn.PixelShuffle(5),
                nn.Conv2d(16, 16, kernel_size=2, stride=2),
                nn.GELU(),
                nn.Conv2d(16, 1, 3, padding=1)
            )
        elif nSubaps == 8:
            self.head = nn.Sequential(
                nn.Conv2d(c1, 16 * 5 * 5, kernel_size=3, padding=1),
                nn.PixelShuffle(5),
                nn.GELU(),
                nn.Conv2d(16, 1, 3, padding=1)
            )
            
    def forward(self, x, pupil, fill_value=0.0):

        s1 = self.stem(x)
        s2 = self.down1(s1)
        s3 = self.down2(s2)
        s4 = self.down3(s3)
        s5 = self.down4(s4)

        z = self.bottleneck(s5)

        y = self.up4(z, s4)
        y = self.up3(y, s3)
        y = self.up2(y, s2)
        y = self.up1(y, s1)

        phase = self.head(y)

        if pupil.dim() == 2:
            pupil = pupil.unsqueeze(0)
        if pupil.dim() == 3:
            pupil = pupil.unsqueeze(1)
        
        mask = pupil > 0.1
        phase = torch.where(mask, phase, torch.full_like(phase, fill_value))
        
        return phase

def build_param_matched_unet(
    ref_model,
    in_chans=1,
    out_chans=1,
    base_candidates=(40, 48, 56, 64, 72, 80, 96, 112),
):
    target = count_trainable_params(ref_model)

    best_model = None
    best_info = None

    for base_ch in base_candidates:
        candidate = DensePhaseUNet(
            in_chans=in_chans,
            out_chans=out_chans,
            base_ch=base_ch,
        )
        n_params = count_trainable_params(candidate)
        gap = abs(n_params - target)

        if best_info is None or gap < best_info["gap"]:
            best_model = candidate
            best_info = {
                "base_ch": base_ch,
                "candidate_params": n_params,
                "target_params": target,
                "gap": gap,
                "rel_gap": gap / target,
            }

    return best_model, best_info

def build_shvit_reference(pupil,):
    encoder = D4RTLikeEncoder(
        img_size=8*8,
        nSubaps=8,
        in_chans=1,
        embed_dim=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4.0,
        num_registers=4,
        layerscale_init=1e-4,
        rope_base=1e-4,
        reg_rope_base=1e-3,
    )
    decoder = D4RTLikeDecoder(
        encoder_embed_dim=384,
        nSubaps=8,
        embed_dim=192,
        depth=4,
        num_heads=6,
        n_coords_diam=pupil.shape[-1],
        local_context_dim=64,
    )
    return SHViT(encoder, decoder)


def model_ctor():
    pupil = torch.from_numpy(np.load("pupil.npy"))

    ref_shvit = build_shvit_reference(pupil)
    model, info = build_param_matched_unet(
        ref_shvit,
        in_chans=1,
        out_chans=1,
        base_candidates=(48, 56, 64, 72, 80, 88, 96),
    )

    print("Matched U-Net:", info)
    return model, pupil    

if __name__ == "__main__":
    model, pupil = model_ctor()
    x = torch.randn(1, 1, 64, 64)
    out = model(x, pupil, out_w=320, out_h=320)
    print("Output shape:", out.shape)