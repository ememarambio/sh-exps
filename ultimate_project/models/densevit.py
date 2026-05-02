# src/ultimate_project/models/densevit.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.vision_transformer import VisionTransformer

class PlainViTMemoryAdapter(nn.Module):
    """
    A simple encoder that extracts intermediate features from a ViT backbone.
    """
    def __init__(
        self,
        img_size=128,
        patch_size=16,
        in_chans=1,
        embed_dim=144,
        depth=4,
        num_heads=6,
        mlp_ratio=4.0,
        out_indices=(0, 1, 2, 3),
        pseudo_scales=False,
    ):
        super().__init__()
        self.grid_size = img_size // patch_size
        self.out_indices = set(out_indices)
        self.pseudo_scales = pseudo_scales

        self.vit = VisionTransformer(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            num_classes=0,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=True,
            class_token=False,
            global_pool='',
        )

    def forward(self, x):
        x = self.vit.patch_embed(x)     # (B, N, C)
        x = self.vit._pos_embed(x)      # add positional embedding
        x = self.vit.patch_drop(x)
        x = self.vit.norm_pre(x)

        feats = []
        for i, blk in enumerate(self.vit.blocks):
            x = blk(x)
            if i in self.out_indices:
                B, N, C = x.shape
                f = x.reshape(B, self.grid_size, self.grid_size, C)  # (B,H,W,C)

                if self.pseudo_scales:
                    # Optional: emulate a hierarchy from same-resolution features
                    scale = 2 ** len(feats)   # 1,2,4,8 -> 8x8,4x4,2x2,1x1 if grid_size=8
                    if scale > 1:
                        f_nchw = f.permute(0, 3, 1, 2).contiguous()
                        f_nchw = F.avg_pool2d(f_nchw, kernel_size=scale, stride=scale)
                        f = f_nchw.permute(0, 2, 3, 1).contiguous()

                feats.append(f)

        return feats


def sincos_2d_pos_embed(d_model: int, h: int, w: int, device=None):
    """
    2D sine-cosine positional embedding, returned as (1, h*w, d_model).
    d_model must be divisible by 4.
    """
    assert d_model % 4 == 0
    device = device or torch.device("cpu")

    y, x = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    omega = torch.arange(d_model // 4, device=device, dtype=torch.float32)
    omega = 1.0 / (10000 ** (omega / (d_model // 4)))

    x = x.reshape(-1, 1) * omega.reshape(1, -1)
    y = y.reshape(-1, 1) * omega.reshape(1, -1)

    pe = torch.cat([torch.sin(x), torch.cos(x), torch.sin(y), torch.cos(y)], dim=1)
    return pe.unsqueeze(0)  # (1, hw, d_model)


class TransformerDecoderBlock(nn.Module):
    def __init__(self, d_model=256, nhead=8, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.dim_ff = int(d_model * mlp_ratio)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.ff = nn.Sequential(
            nn.Linear(d_model, self.dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.dim_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, tgt, memory, tgt_pos=None, mem_pos=None):
        # DETR-style: add pos embeddings before projecting Q/K.
        q = tgt if tgt_pos is None else (tgt + tgt_pos)
        k = tgt if tgt_pos is None else (tgt + tgt_pos)
        tgt2, _ = self.self_attn(q, k, value=tgt, need_weights=False)
        tgt = self.norm1(tgt + tgt2)

        q = tgt if tgt_pos is None else (tgt + tgt_pos)
        k = memory if mem_pos is None else (memory + mem_pos)
        tgt2, _ = self.cross_attn(q, k, value=memory, need_weights=False)
        tgt = self.norm2(tgt + tgt2)

        tgt2 = self.ff(tgt)
        tgt = self.norm3(tgt + tgt2)
        return tgt


class denseViT(nn.Module):
    """
    Input: (B, 1, 128, 128)
    Output: (B, out_chans, 160, 160)

    Strategy:
        - Use a ViT backbone to extract features at multiple depths
         (e.g. 4 feature maps of shape (B, 8, 8, 144))
        - Fuse the features into a memory bank (B, 64, 144) using cross-attention
         with 64 learnable queries. This is like a DETR decoder layer without the
         self-attention or FFN.
        - Use a small stack of Transformer decoder blocks to decode the memory
         into a target grid of tokens (B, 160/4 * 160/4, d_model)
        - Reshape the target tokens into a feature map (B, d_model, 40, 40)
         and use a learned upsampler (Conv2d + PixelShuffle) to get (B, out_chans, 160, 160)
    """
    def __init__(
        self,
        in_chans=1,
        out_chans=1,
        in_res=128,
        out_res=160,
        out_patch=4,  # 160/4 = 40 tokens per side
        windows_size=(8, 8, 8, 4),
        enc_hidden=144,
        dec_hidden=256,
        nhead=8,
        dec_layers=6,
        enc_layers=4,
        mlp_ratio=4.0,
        dropout=0.0,
    ):
        super().__init__()
        assert out_res % out_patch == 0, "Output resolution must be divisible by patch size"
        self.out_h = self.out_w = out_res // out_patch
        self.out_patch = out_patch
        self.enc_hidden = enc_hidden
        self.dec_hidden = dec_hidden
        self.nheads = nhead
        self.enc_layers = enc_layers
        self.dec_layers = dec_layers
        self.mlp_ratio = mlp_ratio
        
        
        # ViT backbone
        self.encoder = PlainViTMemoryAdapter(
                                    img_size=in_res,
                                    patch_size=8,
                                    in_chans=in_chans,
                                    embed_dim=enc_hidden,
                                    depth=enc_layers,
                                    num_heads=nhead,
                                    mlp_ratio=4.0,
                                )
        # projections for memories
        self.proj0 = nn.Linear(enc_hidden, dec_hidden)
        self.proj1 = nn.Linear(enc_hidden, dec_hidden)
        self.proj2 = nn.Linear(enc_hidden, dec_hidden)
        self.proj3 = nn.Linear(enc_hidden, dec_hidden)

        self.level_embed = nn.Parameter(torch.zeros(4, 1, 1, dec_hidden))

         # ---- Target (output-grid) tokens
        self.tgt_embed = nn.Parameter(torch.zeros(1, self.out_h * self.out_w, dec_hidden))

        # ---- Transformer decoder
        self.decoder = nn.ModuleList([
            TransformerDecoderBlock(dec_hidden, nhead, mlp_ratio, dropout) for _ in range(dec_layers)
        ])

        # ---- Learned upsampler: 40x40 -> 160x160 via PixelShuffle(4)
        self.pre_upsample = nn.Conv2d(dec_hidden, out_chans * (out_patch ** 2), kernel_size=3, padding=1)
        self.pixel_shuffle = nn.PixelShuffle(out_patch)
        self.out_conv = nn.Conv2d(out_chans, out_chans, kernel_size=3, padding=1)

        nn.init.trunc_normal_(self.level_embed, std=0.02)
        nn.init.trunc_normal_(self.tgt_embed, std=0.02)

    @staticmethod
    def _flatten_hw(x_ch_last):
        # (B,H,W,C) -> (B,HW,C)
        B, H, W, C = x_ch_last.shape
        return x_ch_last.reshape(B, H * W, C), H, W

    def _make_memory(self, feats, proj_layers):
        """
        feats: list of channel-last feature maps [(B,H,W,C), ...]
        returns:
          memory: (B, S, d_model)
          mem_pos: (1, S, d_model)
        """
        mem_tokens = []
        mem_pos = []
        device = feats[0].device

        for li, (f, proj) in enumerate(zip(feats, proj_layers)):
            t, H, W = self._flatten_hw(f)
            t = proj(t) + self.level_embed[li]  # broadcast (1,1,C)
            mem_tokens.append(t)
            mem_pos.append(sincos_2d_pos_embed(t.shape[-1], H, W, device=device))

        memory = torch.cat(mem_tokens, dim=1)         # (B, sum(HW), C)
        mem_pos = torch.cat(mem_pos, dim=1)           # (1, sum(HW), C)
        return memory, mem_pos

    def forward(self, x, pupil=None, fill_value=0.0):
        feats = self.encoder(x)  # list of 4 tensors, each (B,H,W,C)

        memory, mem_pos = self._make_memory(
            feats=feats,
            proj_layers=[self.proj0, self.proj1, self.proj2, self.proj3],
        )

        B = x.shape[0]
        tgt = self.tgt_embed.repeat(B, 1, 1)
        tgt_pos = sincos_2d_pos_embed(tgt.shape[-1], self.out_h, self.out_w, device=x.device)

        for blk in self.decoder:
            tgt = blk(tgt, memory, tgt_pos=tgt_pos, mem_pos=mem_pos)

        feat = tgt.transpose(1, 2).reshape(B, -1, self.out_h, self.out_w)
        y = self.pre_upsample(feat)
        y = self.pixel_shuffle(y)
        y = self.out_conv(y)

        if pupil.dim() == 2:
            pupil = pupil.unsqueeze(0)
        if pupil.dim() == 3:
            pupil = pupil.unsqueeze(1)
        
        mask = pupil > 0.1
        phase = torch.where(mask, y, torch.full_like(y, fill_value))
        
        return phase
