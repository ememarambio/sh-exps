# src/ultimate_project/models/densevit.py
import math
import torch
import numpy as np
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


def rotate_half(x):
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    out = torch.stack((-x2, x1), dim=-1)
    return out.flatten(start_dim=-2)

def make_center_coords_2d(H, W, device=None, dtype=torch.float32):
    """
    Cell center coordinates on [-1, 1].
    For W cells across x, the cell centers are:
        x_i = -1 + (i + 0.5) * (2 / W), i = 0, ..., W-1
    and similarly for H cells across y.

    This means:
    - left/right edges -1 and +1
    """
    pitch_y = 2.0 / H
    pitch_x = 2.0 / W
    ys = -1.0 + (torch.arange(H, device=device, dtype=dtype) + 0.5) * pitch_y
    xs = -1.0 + (torch.arange(W, device=device, dtype=dtype) + 0.5) * pitch_x
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    coords = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)  # (H*W, 2)
    return coords

class LayerScale(nn.Module):
    def __init__(self, dim, init_value=1e-4):
        super().__init__()
        self.gamma = nn.Parameter(init_value * torch.ones(dim))

    def forward(self, x):
        return x * self.gamma
    
class RotaryEmbedding(nn.Module):
    def __init__(self, dim, base=1e-4):
        super().__init__()
        assert dim % 2 == 0, "RoPE dimension must be even"
        self.dim = dim
        self.base = base
        inv_freq = base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x, positions):
        inv_freq = self.inv_freq.to(device=x.device, dtype=x.dtype)
        positions = positions.to(device=x.device, dtype=x.dtype)
        freqs = torch.einsum("n,d->nd", positions, inv_freq)
        emb = torch.repeat_interleave(freqs, repeats=2, dim=-1).to(dtype=torch.float32)
        cos = emb.cos().unsqueeze(0).unsqueeze(0)
        sin = emb.sin().unsqueeze(0).unsqueeze(0)
        return x * cos.to(dtype=x.dtype) + rotate_half(x) * sin.to(dtype=x.dtype)


class FourierPosEmbed(nn.Module):
    """
    Fourier positional embedding using cell-center coordinates in [-1, 1].
    """
    def __init__(self, grid_size, embed_dim):
        super().__init__()
        if isinstance(grid_size, int):
            grid_size = (grid_size, grid_size)
        assert len(grid_size) == 2, "grid_size must be int or (H, W)"
        self.grid_size = tuple(int(v) for v in grid_size)
        self.H, self.W = self.grid_size
        self.embed_dim = int(embed_dim)
        # Freq cutoff tied to grid sampling
        nyq_x = 0.5 * self.W
        nyq_y = 0.5 * self.H
        num_bands_x = int(math.floor(math.log2(nyq_x))) + 1 if nyq_x >= 1 else 1
        num_bands_y = int(math.floor(math.log2(nyq_y))) + 1 if nyq_y >= 1 else 1
        freq_bands_x = 2.0 ** torch.arange(num_bands_x, dtype=torch.float32)
        freq_bands_y = 2.0 ** torch.arange(num_bands_y, dtype=torch.float32)
        freq_bands_x = freq_bands_x[freq_bands_x <= nyq_x]
        freq_bands_y = freq_bands_y[freq_bands_y <= nyq_y]
        if len(freq_bands_x) == 0:
            freq_bands_x = torch.tensor([1.0], dtype=torch.float32)
        if len(freq_bands_y) == 0:
            freq_bands_y = torch.tensor([1.0], dtype=torch.float32)
        self.register_buffer("freq_bands_x", freq_bands_x, persistent=False)
        self.register_buffer("freq_bands_y", freq_bands_y, persistent=False)
        coords = make_center_coords_2d(self.H, self.W, dtype=torch.float32)
        self.register_buffer("coords", coords, persistent=False)
        coords_feat = self._coords_to_features(coords)
        self.register_buffer("coords_feat", coords_feat, persistent=False)
        self.raw_dim = coords_feat.shape[-1]
        self.proj = nn.Linear(self.raw_dim, self.embed_dim)
        self.pos_gain = nn.Parameter(torch.tensor(1e-2))
        nn.init.trunc_normal_(self.proj.weight, std=0.02)
        nn.init.zeros_(self.proj.bias)

    def _coords_to_features(self, coords):
        xx = coords[..., 0:1]
        yy = coords[..., 1:2]
        feats = []
        for f in self.freq_bands_x.to(device=coords.device, dtype=coords.dtype):
            feats += [
                torch.sin(2.0 * torch.pi * f * xx),
                torch.cos(2.0 * torch.pi * f * xx),
            ]
        for f in self.freq_bands_y.to(device=coords.device, dtype=coords.dtype):
            feats += [
                torch.sin(2.0 * torch.pi * f * yy),
                torch.cos(2.0 * torch.pi * f * yy),
            ]
        return torch.cat(feats, dim=-1)

    def get_coords(self, device=None, dtype=None):
        coords = self.coords
        if device is not None or dtype is not None:
            coords = coords.to(
                device=device if device is not None else coords.device,
                dtype=dtype if dtype is not None else coords.dtype,
            )
        return coords
    
    def embed_coords(self, coords):
        feats = self._coords_to_features(coords)
        feats = feats.to(device=self.proj.weight.device, dtype=self.proj.weight.dtype)
        return self.pos_gain * self.proj(feats)

    def get_pos(self, hw=None, device=None, dtype=None):
        if hw is not None:
            hw = tuple(hw)
            assert hw == self.grid_size, f"Expected grid {self.grid_size}, got {hw}"
        coords_feat = self.coords_feat.to(
            device=device if device is not None else self.proj.weight.device,
            dtype=dtype if dtype is not None else self.proj.weight.dtype,
        )
        pos = self.proj(coords_feat)
        pos = self.pos_gain * pos
        return pos.unsqueeze(0)  # (1, N, D)

    def forward(self, x, hw=None):
        return x + self.get_pos(hw=hw, device=x.device, dtype=x.dtype)


class MLP(nn.Module):
    def __init__(self, dim, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        hidden_dim = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


# class denseViT(nn.Module):
#     """
#     Input: (B, 1, 128, 128)
#     Output: (B, out_chans, 160, 160)

#     Strategy:
#         - Use a ViT backbone to extract features at multiple depths
#          (e.g. 4 feature maps of shape (B, 8, 8, 144))
#         - Fuse the features into a memory bank (B, 64, 144) using cross-attention
#          with 64 learnable queries. This is like a DETR decoder layer without the
#          self-attention or FFN.
#         - Use a small stack of Transformer decoder blocks to decode the memory
#          into a target grid of tokens (B, 160/4 * 160/4, d_model)
#         - Reshape the target tokens into a feature map (B, d_model, 40, 40)
#          and use a learned upsampler (Conv2d + PixelShuffle) to get (B, out_chans, 160, 160)
#     """
#     def __init__(
#         self,
#         in_chans=1,
#         out_chans=1,
#         in_res=128,
#         out_res=160,
#         out_patch=4,  # 160/4 = 40 tokens per side
#         windows_size=(8, 8, 8, 4),
#         enc_hidden=144,
#         dec_hidden=256,
#         nhead=8,
#         dec_layers=6,
#         enc_layers=4,
#         mlp_ratio=4.0,
#         dropout=0.0,
#     ):
#         super().__init__()
#         assert out_res % out_patch == 0, "Output resolution must be divisible by patch size"
#         self.out_h = self.out_w = out_res // out_patch
#         self.out_patch = out_patch
#         self.enc_hidden = enc_hidden
#         self.dec_hidden = dec_hidden
#         self.nheads = nhead
#         self.enc_layers = enc_layers
#         self.dec_layers = dec_layers
#         self.mlp_ratio = mlp_ratio
        
        
#         # ViT backbone
#         self.encoder = PlainViTMemoryAdapter(
#                                     img_size=in_res,
#                                     patch_size=8,
#                                     in_chans=in_chans,
#                                     embed_dim=enc_hidden,
#                                     depth=enc_layers,
#                                     num_heads=nhead,
#                                     mlp_ratio=4.0,
#                                 )
#         # projections for memories
#         self.proj0 = nn.Linear(enc_hidden, dec_hidden)
#         self.proj1 = nn.Linear(enc_hidden, dec_hidden)
#         self.proj2 = nn.Linear(enc_hidden, dec_hidden)
#         self.proj3 = nn.Linear(enc_hidden, dec_hidden)

#         self.level_embed = nn.Parameter(torch.zeros(4, 1, 1, dec_hidden))

#          # ---- Target (output-grid) tokens
#         self.tgt_embed = nn.Parameter(torch.zeros(1, self.out_h * self.out_w, dec_hidden))

#         # ---- Transformer decoder
#         self.decoder = nn.ModuleList([
#             TransformerDecoderBlock(dec_hidden, nhead, mlp_ratio, dropout) for _ in range(dec_layers)
#         ])

#         # ---- Learned upsampler: 40x40 -> 160x160 via PixelShuffle(4)
#         self.pre_upsample = nn.Conv2d(dec_hidden, out_chans * (out_patch ** 2), kernel_size=3, padding=1)
#         self.pixel_shuffle = nn.PixelShuffle(out_patch)
#         self.out_conv = nn.Conv2d(out_chans, out_chans, kernel_size=3, padding=1)

#         nn.init.trunc_normal_(self.level_embed, std=0.02)
#         nn.init.trunc_normal_(self.tgt_embed, std=0.02)

#     @staticmethod
#     def _flatten_hw(x_ch_last):
#         # (B,H,W,C) -> (B,HW,C)
#         B, H, W, C = x_ch_last.shape
#         return x_ch_last.reshape(B, H * W, C), H, W

#     def _make_memory(self, feats, proj_layers):
#         """
#         feats: list of channel-last feature maps [(B,H,W,C), ...]
#         returns:
#           memory: (B, S, d_model)
#           mem_pos: (1, S, d_model)
#         """
#         mem_tokens = []
#         mem_pos = []
#         device = feats[0].device

#         for li, (f, proj) in enumerate(zip(feats, proj_layers)):
#             t, H, W = self._flatten_hw(f)
#             t = proj(t) + self.level_embed[li]  # broadcast (1,1,C)
#             mem_tokens.append(t)
#             mem_pos.append(sincos_2d_pos_embed(t.shape[-1], H, W, device=device))

#         memory = torch.cat(mem_tokens, dim=1)         # (B, sum(HW), C)
#         mem_pos = torch.cat(mem_pos, dim=1)           # (1, sum(HW), C)
#         return memory, mem_pos

#     def forward(self, x, pupil=None, fill_value=0.0):
#         feats = self.encoder(x)  # list of 4 tensors, each (B,H,W,C)

#         memory, mem_pos = self._make_memory(
#             feats=feats,
#             proj_layers=[self.proj0, self.proj1, self.proj2, self.proj3],
#         )

#         B = x.shape[0]
#         tgt = self.tgt_embed.repeat(B, 1, 1)
#         tgt_pos = sincos_2d_pos_embed(tgt.shape[-1], self.out_h, self.out_w, device=x.device)

#         for blk in self.decoder:
#             tgt = blk(tgt, memory, tgt_pos=tgt_pos, mem_pos=mem_pos)

#         feat = tgt.transpose(1, 2).reshape(B, -1, self.out_h, self.out_w)
#         y = self.pre_upsample(feat)
#         y = self.pixel_shuffle(y)
#         y = self.out_conv(y)

#         if pupil.dim() == 2:
#             pupil = pupil.unsqueeze(0)
#         if pupil.dim() == 3:
#             pupil = pupil.unsqueeze(1)
        
#         mask = pupil > 0.1
#         phase = torch.where(mask, y, torch.full_like(y, fill_value))
        
#         return phase


class PatchEmbed(nn.Module):
    def __init__(self, img_size, nSubaps, in_chans, embed_dim):
        super().__init__()
        self.nSubaps = nSubaps
        self.patch_size = img_size // nSubaps
        self.embed_dim = embed_dim
        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=self.patch_size, stride=self.patch_size
        )

    def forward(self, x):
        x = self.proj(x)  # (B, D, nSubaps, nSubaps)
        x = x.flatten(start_dim=2).transpose(1, 2)  # (B, N, D)
        return x


class ViT5Attention(nn.Module):
    def __init__(self, dim, num_heads, attn_drop=0.0, proj_drop=0.0,
                 rope_base=1e-4, reg_rope_base=1e-3):
        super().__init__()
        assert dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert self.head_dim % 4 == 0, "head_dim must be divisible by 4 for 2D RoPE"

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)

        self.q_norm = nn.RMSNorm(normalized_shape=self.head_dim)
        self.k_norm = nn.RMSNorm(normalized_shape=self.head_dim)

        self.proj = nn.Linear(dim, dim, bias=True)
        self.attn_drop = attn_drop
        self.proj_drop = nn.Dropout(proj_drop)

        half = self.head_dim // 2
        self.patch_rope_x = RotaryEmbedding(half, base=rope_base)
        self.patch_rope_y = RotaryEmbedding(half, base=rope_base)
        self.reg_rope_x = RotaryEmbedding(half, base=reg_rope_base)
        self.reg_rope_y = RotaryEmbedding(half, base=reg_rope_base)

    def _reshape_heads(self, t):
        B, N, C = t.shape
        return t.reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)

    def _grid_coords(self, hw, device, dtype):
        if hw is None:
            raise ValueError("hw must be provided when coords is None.")
        H, W = hw
        return make_center_coords_2d(H, W, device=device, dtype=dtype)

    def _register_coords(self, num_registers, device, dtype):
        if num_registers == 0:
            return torch.empty(0, 2, device=device, dtype=dtype)

        side = math.ceil(math.sqrt(num_registers))
        coords = make_center_coords_2d(side, side, device=device, dtype=dtype)
        return coords[:num_registers]

    def _rope_1d(self, x, positions, rope):
        inv_freq = rope.inv_freq.to(device=x.device, dtype=x.dtype)
        positions = positions.to(device=x.device, dtype=x.dtype)

        if positions.ndim == 1:
            freqs = torch.einsum("n,d->nd", positions, inv_freq)
            emb = torch.repeat_interleave(freqs, repeats=2, dim=-1)
            cos = emb.cos().unsqueeze(0).unsqueeze(0)
            sin = emb.sin().unsqueeze(0).unsqueeze(0)
        elif positions.ndim == 2:
            freqs = torch.einsum("bn,d->bnd", positions, inv_freq)
            emb = torch.repeat_interleave(freqs, repeats=2, dim=-1)
            cos = emb.cos().unsqueeze(1)
            sin = emb.sin().unsqueeze(1)
        else:
            raise ValueError(f"positions must have shape (N,) or (B, N), got {tuple(positions.shape)}")

        return x * cos + rotate_half(x) * sin

    def _apply_2d_rope(self, t, coords, rope_x, rope_y):
        half = t.shape[-1] // 2
        tx, ty = t[..., :half], t[..., half:]

        x_pos = coords[..., 0]
        y_pos = coords[..., 1]

        tx = self._rope_1d(tx, x_pos, rope_x)
        ty = self._rope_1d(ty, y_pos, rope_y)
        return torch.cat([tx, ty], dim=-1)

    def _apply_rope_to_token_set(self, t, hw=None, num_registers=0, coords=None,
                                 device=None, dtype=None):
        if coords is None:
            spatial_coords = self._grid_coords(hw, device=device, dtype=dtype)
        else:
            spatial_coords = coords.to(device=device, dtype=dtype)
            if spatial_coords.ndim not in (2, 3) or spatial_coords.shape[-1] != 2:
                raise ValueError(
                    f"coords must have shape (N, 2) or (B, N, 2), got {tuple(spatial_coords.shape)}"
                )

        n_spatial = spatial_coords.shape[-2]
        expected = n_spatial + num_registers
        if t.shape[2] != expected:
            raise ValueError(
                f"Token count mismatch: got {t.shape[2]}, expected {expected} "
                f"(num_spatial={n_spatial}, num_registers={num_registers})"
            )

        parts = []

        if n_spatial > 0:
            t_spatial = self._apply_2d_rope(
                t[:, :, :n_spatial],
                spatial_coords,
                self.patch_rope_x,
                self.patch_rope_y,
            )
            parts.append(t_spatial)

        if num_registers > 0:
            reg_coords = self._register_coords(num_registers, device=device, dtype=dtype)
            t_reg = self._apply_2d_rope(
                t[:, :, n_spatial:],
                reg_coords,
                self.reg_rope_x,
                self.reg_rope_y,
            )
            parts.append(t_reg)

        if len(parts) == 1:
            return parts[0]
        return torch.cat(parts, dim=2)

    def forward(self, x, hw=None, num_registers=4, query=None, query_hw=None,
                query_num_registers=4, memory_coords=None, query_coords=None):
        memory = x
        B, N_mem, C = memory.shape

        if query is None:
            query = memory
            query_hw = hw
            query_num_registers = num_registers
            query_coords = memory_coords

        Bq, Nq, Cq = query.shape
        assert Bq == B and Cq == C, "Query batch size and embedding dim must match memory"

        q = self._reshape_heads(self.q_proj(query))
        k = self._reshape_heads(self.k_proj(memory))
        v = self._reshape_heads(self.v_proj(memory))

        q = self.q_norm(q)
        k = self.k_norm(k)

        k = self._apply_rope_to_token_set(
            k,
            hw=hw,
            num_registers=num_registers,
            coords=memory_coords,
            device=memory.device,
            dtype=memory.dtype,
        )

        q = self._apply_rope_to_token_set(
            q,
            hw=query_hw,
            num_registers=query_num_registers,
            coords=query_coords,
            device=query.device,
            dtype=query.dtype,
        )

        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.attn_drop if self.training else 0.0
        )
        out = out.transpose(1, 2).reshape(B, Nq, C)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out


class ViT5Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, drop=0.0, attn_drop=0.0,
                 layerscale_init=1e-4, rope_base=1e-4, reg_rope_base=1e-3,
                 decoder=False):
        super().__init__()
        if decoder:
            self.norm_kv = nn.RMSNorm(normalized_shape=dim)

        self.norm1 = nn.RMSNorm(normalized_shape=dim)
        self.attn = ViT5Attention(
            dim=dim,
            num_heads=num_heads,
            attn_drop=attn_drop,
            proj_drop=drop,
            rope_base=rope_base,
            reg_rope_base=reg_rope_base,
        )
        self.ls1 = LayerScale(dim, init_value=layerscale_init)

        self.norm2 = nn.RMSNorm(normalized_shape=dim)
        self.mlp = MLP(dim, mlp_ratio, drop)
        self.ls2 = LayerScale(dim, init_value=layerscale_init)

    def forward(self, x, hw=None, num_registers=4, coords=None,
                memory=None, memory_hw=None, memory_num_registers=0,
                memory_coords=None):
        if memory is None:
            attn_out = self.attn(
                x=self.norm1(x),
                hw=hw,
                num_registers=num_registers,
                memory_coords=coords,
            )
        else:
            assert memory_hw is not None or memory_coords is not None, \
                "memory_hw or memory_coords must be provided for cross-attention"

            q = self.norm1(x)
            m = self.norm_kv(memory)

            attn_out = self.attn(
                x=m,
                hw=memory_hw,
                num_registers=memory_num_registers,
                memory_coords=memory_coords,
                query=q,
                query_hw=hw,
                query_num_registers=num_registers,
                query_coords=coords,
            )

        x = x + self.ls1(attn_out)
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


class ViT5encoder(nn.Module):
    def __init__(self, img_size, nSubaps, in_chans, embed_dim, depth, num_heads,
                 mlp_ratio=4.0, drop=0.0, attn_drop=0.0, num_registers=4,
                 layerscale_init=1e-4, rope_base=1e-4, reg_rope_base=1e-3):
        super().__init__()
        self.img_size = img_size
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.nSubaps = nSubaps
        self.num_patch = nSubaps ** 2
        self.num_registers = num_registers

        self.patch_embed = PatchEmbed(img_size, nSubaps, in_chans, embed_dim)
        self.pos_embed = FourierPosEmbed((nSubaps, nSubaps), embed_dim)

        patch_coords = self.pos_embed.get_coords()
        self.register_buffer("patch_coords", patch_coords, persistent=False)

        if num_registers > 0:
            self.register_tokens = nn.Parameter(torch.zeros(1, num_registers, embed_dim))
            nn.init.trunc_normal_(self.register_tokens, std=0.02)
        else:
            self.register_tokens = None

        self.blocks = nn.ModuleList([
            ViT5Block(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                drop=drop,
                attn_drop=attn_drop,
                layerscale_init=layerscale_init,
                rope_base=rope_base,
                reg_rope_base=reg_rope_base,
            )
            for _ in range(depth)
        ])

        self.norm = nn.RMSNorm(normalized_shape=embed_dim)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x, return_registers=False):
        B = x.shape[0]

        x = self.patch_embed(x)  # (B, Npatch, D)
        pos = self.pos_embed.embed_coords(
            self.patch_coords.unsqueeze(0).expand(B, -1, -1)
        )
        x = x + pos

        if self.num_registers > 0:
            reg = self.register_tokens.expand(B, -1, -1)
            x = torch.cat([x, reg], dim=1)

        for blk in self.blocks:
            x = blk(
                x,
                hw=None,
                num_registers=self.num_registers,
                coords=self.patch_coords,
            )

        x = self.norm(x)
        patch_tokens = x[:, :self.num_patch]
        reg_tokens = x[:, self.num_patch:] if self.num_registers > 0 else None

        if return_registers:
            return patch_tokens, reg_tokens
        return patch_tokens


class PupilQueryEmbed(nn.Module):
    """
    Query token = throughput value projection + Fourier positional embedding.
    """
    def __init__(self, pupil_map, embed_dim):
        super().__init__()
        if isinstance(pupil_map, np.ndarray):
            pupil_map = torch.from_numpy(pupil_map)
        pupil_map = pupil_map.float()
        assert pupil_map.ndim == 2, f"Expected pupil_map of shape (H, W), got {tuple(pupil_map.shape)}"
        H, W = pupil_map.shape
        self.out_hw = (H, W)
        self.register_buffer("pupil_map", pupil_map.unsqueeze(0).unsqueeze(0), persistent=True)
        self.throughput_proj = nn.Linear(1, embed_dim, bias=True)
        nn.init.trunc_normal_(self.throughput_proj.weight, std=0.02)
        nn.init.zeros_(self.throughput_proj.bias)
        self.pos_embed = FourierPosEmbed((H, W), embed_dim)
        query_coords = self.pos_embed.get_coords()
        self.register_buffer("query_coords", query_coords, persistent=True)
        valid = (pupil_map.reshape(-1) > 0.0)
        self.register_buffer("valid_base", valid, persistent=True)

    def build_base_queries(self):
        throughput = self.pupil_map.flatten(2).transpose(1, 2)  # (1, N, 1)
        q = self.throughput_proj(throughput)                    # (1, N, D)
        q = q + self.pos_embed.get_pos(self.out_hw, device=q.device, dtype=q.dtype)
        return q

    def forward(self, batch_size):
        q = self.build_base_queries().expand(batch_size, -1, -1)
        coords = self.query_coords.unsqueeze(0).expand(batch_size, -1, -1)
        valid = self.valid_base.unsqueeze(0).expand(batch_size, -1)
        return q, coords, valid, self.out_hw


class ViT5decoder(nn.Module):
    def __init__(self, pupil_map, embed_dim, depth, num_heads, mlp_ratio=4.0,
                 drop=0.0, attn_drop=0.0, layerscale_init=1e-4, rope_base=1e-4):
        super().__init__()
        self.embed_dim = embed_dim
        self.depth=depth
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.query_embed = PupilQueryEmbed(
            pupil_map=pupil_map,
            embed_dim=embed_dim
        )
        self.blocks = nn.ModuleList([
            ViT5Block(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                drop=drop,
                attn_drop=attn_drop,
                layerscale_init=layerscale_init,
                rope_base=rope_base,
                reg_rope_base=rope_base,
                decoder=True,
            )
            for _ in range(depth)
        ])
        self.norm = nn.RMSNorm(embed_dim)
        self.phase_head = nn.Linear(embed_dim, 1)
        nn.init.trunc_normal_(self.phase_head.weight, std=0.02)
        nn.init.zeros_(self.phase_head.bias)
    
    def forward(self, memory, memory_coords):
        B = memory.shape[0]
        q, query_coords, _, out_hw = self.query_embed(batch_size=B)
        for blk in self.blocks:
            q = blk(
                x=q,
                hw=None,
                num_registers=0,
                coords=query_coords,
                memory=memory,
                memory_hw=None,
                memory_num_registers=0,
                memory_coords=memory_coords,
            )
        q = self.norm(q)
        phase = self.phase_head(q)
        H, W = out_hw
        phase = phase.transpose(1, 2).reshape(B, 1, H, W)
        return phase


class denseViT5(nn.Module):
    def __init__(self, encoder, pupil_map, embed_dim, num_heads,
                 decoder_depth=4, subap_mask=None):
        super().__init__()
        self.encoder = encoder
        if subap_mask is not None:
            assert subap_mask.ndim == 2
            self.register_buffer("subap_mask", subap_mask.bool(), persistent=False)
        else:
            self.subap_mask = None
        self.decoder = ViT5decoder(
            pupil_map=pupil_map,
            embed_dim=embed_dim,
            depth=decoder_depth,
            num_heads=num_heads
        )
        mem_coords = make_center_coords_2d(
            self.encoder.nSubaps,
            self.encoder.nSubaps,
            dtype=torch.float32
        )
        self.register_buffer("memory_coords_base", mem_coords, persistent=True)

    def build_memory_coords(self, batch_size, device, dtype):
        coords = self.memory_coords_base.to(device=device, dtype=dtype)
        return coords.unsqueeze(0).expand(batch_size, -1, -1)

    def forward(self, shwfs_image):
        memory = self.encoder(shwfs_image)  # (B, N_mem, D)
        memory_coords = self.build_memory_coords(
            batch_size=memory.shape[0],
            device=memory.device,
            dtype=memory.dtype
        )
        phase = self.decoder(
            memory=memory,
            memory_coords=memory_coords
        )
        return phase

if __name__ == "__main__":
    import numpy as np
    img_size = 320
    nSubaps = 32
    in_chans = 1
    embed_dim = 176
    enc_depth = 6
    num_heads = 4

    pupil = np.load("pupil.npy")  # shape (out_h, out_w), e.g. (320, 320)

    encoder = ViT5encoder(
        img_size=img_size,
        nSubaps=nSubaps,
        in_chans=in_chans,
        embed_dim=embed_dim,
        depth=enc_depth,
        num_heads=num_heads,
        num_registers=4,
    )

    model = denseViT5(
        encoder=encoder,
        pupil_map=pupil,
        embed_dim=embed_dim,
        num_heads=num_heads,
        decoder_depth=4,
    ).to(device="cuda")

    shwfs = torch.randn(1, in_chans, img_size, img_size).to(device="cuda")
    phase = model(shwfs)

    print("phase shape:", phase.shape)  # (B, 1, out_h, out_w)