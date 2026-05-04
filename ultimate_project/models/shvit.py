# # src/ultimate_project/models/shvit.py
# import math
# import torch
# import torch.nn as nn
# import torch.nn.functional as F


# def rotate_half(x):
#     x = x.reshape(*x.shape[:-1], -1, 2)
#     x1, x2 = x.unbind(dim=-1)
#     x = torch.stack((-x2, x1), dim=-1)
#     return x.flatten(-2)
    

# class LayerScale(nn.Module):
#     def __init__(self, dim, init_value=1e-4):
#         super().__init__()
#         self.gamma = nn.Parameter(init_value * torch.ones(dim))

#     def forward(self, x):
#         return x * self.gamma
    

# class PatchEmbed(nn.Module):
#     def __init__(self, img_size=64, nSubaps=8, in_chans=1, embed_dim=768):
#         super().__init__()
#         self.nSubaps = nSubaps
#         self.patch_size = img_size // nSubaps
#         self.num_patches = nSubaps ** 2
#         self.embed_dim = embed_dim

#         self.proj = nn.Conv2d(
#             in_chans, embed_dim, kernel_size=self.patch_size, stride=self.patch_size
#         )

#     def forward(self, x):
#         x = self.proj(x)  # (B, D, H/P, W/P)
#         feat_map = x
#         x = x.flatten(start_dim=2).transpose(1, 2)  # (B, N, D)
#         return x, feat_map, (self.nSubaps, self.nSubaps)


# class AbsolutePosEmbed(nn.Module):
#     def __init__(self, nSubaps, embed_dim):
#         super().__init__()
#         self.grid_size = nSubaps, nSubaps
#         self.embed_dim = embed_dim
#         self.pos = nn.Parameter(torch.zeros(1, nSubaps **2, embed_dim))
#         nn.init.trunc_normal_(self.pos, std=0.02)

#     def get_pos(self, hw, device, dtype):
#         if tuple(hw) == self.grid_size:
#             return self.pos.to(device=device, dtype=dtype)
        
#         H0, W0 = self.grid_size
#         H, W = hw
#         pos = self.pos.reshape(1, H0, W0, self.embed_dim).permute(0, 3, 1, 2)
#         pos = F.interpolate(pos, size=(H, W), mode="bicubic", align_corners=False)
#         pos = pos.permute(0, 2, 3, 1).reshape(1, H * W, self.embed_dim)
#         return pos.to(device=device, dtype=dtype)
    
#     def forward(self, x, hw):
#         return x + self.get_pos(hw, x.device, x.dtype)

        
# class RotaryEmbedding(nn.Module):
#     def __init__(self, dim, base=1e-4):
#         super().__init__()
#         assert dim % 2 == 0, "RoPE dimension must be even"
#         self.dim = dim
#         self.base = base
#         inv_freq = base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        
#         self.register_buffer("inv_freq", inv_freq, persistent=False)

#     def forward(self, x, positions):
#         inv_freq = self.inv_freq.to(device=x.device, dtype=x.dtype)
#         positions = positions.to(device=x.device, dtype=x.dtype)
#         freqs = torch.einsum("n,d->nd", positions, inv_freq)
#         emb = torch.repeat_interleave(freqs, repeats=2, dim=-1)
#         cos = emb.cos().unsqueeze(0).unsqueeze(0)
#         sin = emb.sin().unsqueeze(0).unsqueeze(0)
#         return x * cos + rotate_half(x) * sin


# class FourierPosEmbed(nn.Module):
#     """
#     Generic Fourier positional embedding on a square sampling lattice
#     defined in pupil-diameter units.

#     n_coords_diam:
#         number of sampled coordinates across the pupil diameter
#         - encoder case: number of subapertures across pupil
#         - decoder case: number of phase pixels across pupil
#     """
#     def __init__(self, grid_size, embed_dim):
#         super().__init__()
#         if isinstance(grid_size, int):
#             grid_size = (grid_size, grid_size)
#         assert grid_size[0] == grid_size[1], "FourierPosEmbed assumes a square patch grid."
#         self.grid_size = tuple(grid_size)
#         self.n_coords_diam = int(grid_size[0])
#         self.embed_dim = int(embed_dim)

#         self.nyq_freq = 0.5 * self.n_coords_diam
#         self.num_bands = int(math.floor(math.log2(self.nyq_freq))) + 1
#         freq_bands = 2.0 ** torch.arange(self.num_bands, dtype=torch.float32)

#         self.register_buffer("freq_bands", freq_bands, persistent=False)
#         self.register_buffer("coords_feat", self._build_features(), persistent=False)

#         self.raw_dim = self.coords_feat.shape[-1]
#         self.proj = nn.Linear(self.raw_dim, self.embed_dim)
#         self.pos_gain = nn.Parameter(torch.tensor(1e-2))

#         nn.init.trunc_normal_(self.proj.weight, std=0.02)
#         nn.init.zeros_(self.proj.bias)

#     def _build_features(self):
#         pitch = 1.0 / self.n_coords_diam

#         ys = (torch.arange(self.n_coords_diam, dtype=torch.float32) - (self.n_coords_diam - 1) / 2.0) * pitch
#         xs = (torch.arange(self.n_coords_diam, dtype=torch.float32) - (self.n_coords_diam - 1) / 2.0) * pitch
#         yy, xx = torch.meshgrid(ys, xs, indexing="ij")

#         feats = []
#         for f in self.freq_bands:
#             feats += [
#                 torch.sin(2.0 * torch.pi * f * xx).unsqueeze(-1),
#                 torch.cos(2.0 * torch.pi * f * xx).unsqueeze(-1),
#                 torch.sin(2.0 * torch.pi * f * yy).unsqueeze(-1),
#                 torch.cos(2.0 * torch.pi * f * yy).unsqueeze(-1),
#             ]

#         out = torch.cat(feats, dim=-1)
#         out = out.view(self.n_coords_diam * self.n_coords_diam, -1)
#         return out

#     def _coords_to_features(self, coords):
#         xx = coords[..., 0:1]
#         yy = coords[..., 1:2]
#         feats = []
#         for f in self.freq_bands.to(device=coords.device, dtype=coords.dtype):
#             feats += [
#                 torch.sin(2.0 * torch.pi * f * xx),
#                 torch.cos(2.0 * torch.pi * f * xx),
#                 torch.sin(2.0 * torch.pi * f * yy),
#                 torch.cos(2.0 * torch.pi * f * yy),
#             ]
#         return torch.cat(feats, dim=-1)
    
#     def embed_coords(self, coords):
#         feats = self._coords_to_features(coords)
#         feats = feats.to(device=self.proj.weight.device, dtype=self.proj.weight.dtype)
#         return self.pos_gain * self.proj(feats)

#     def get_pos(self, hw, device, dtype):
#         hw = tuple(hw)
#         assert hw == self.grid_size, f"Expected patch grid {self.grid_size}, got {hw}."
#         coords_feat = self.coords_feat.to(device=device, dtype=dtype)
#         pos = self.proj(coords_feat)  # (N, D)
#         pos = self.pos_gain * pos
#         return pos.unsqueeze(0)

#     def forward(self, x, hw):
#         return x + self.get_pos(hw, x.device, x.dtype)

# class MLP(nn.Module):
#     def __init__(self, dim, mlp_ratio=4.0, drop=0.0):
#         super().__init__()
#         hidden_dim = int(dim * mlp_ratio)
#         self.fc1 = nn.Linear(dim, hidden_dim)
#         self.act = nn.GELU()
#         self.fc2 = nn.Linear(hidden_dim, dim)
#         self.drop = nn.Dropout(drop)

#     def forward(self, x):
#         x = self.fc1(x)
#         x = self.act(x)
#         x = self.drop(x)
#         x = self.fc2(x)
#         x = self.drop(x)
#         return x

# # class ViT5Attention(nn.Module):
# #     def __init__(self, dim, num_heads, attn_drop=0.0, proj_drop=0.0,
# #                   ):
# #         super().__init__()
# #         assert dim % num_heads == 0, "embed_dim must be divisible by num_heads"
# #         self.dim = dim
# #         self.num_heads = num_heads
# #         self.head_dim = dim // num_heads
# #         assert self.head_dim % 4 == 0, "head_dim must be divisible by 4 for 2D RoPE"
        
# #         self.q_proj = nn.Linear(dim, dim, bias=False)
# #         self.k_proj = nn.Linear(dim, dim, bias=False)
# #         self.v_proj = nn.Linear(dim, dim, bias=False)
# #         self.q_norm = nn.RMSNorm(normalized_shape=self.head_dim)
# #         self.k_norm = nn.RMSNorm(normalized_shape=self.head_dim)
# #         self.proj = nn.Linear(dim, dim, bias=True)
# #         self.attn_drop = attn_drop
# #         self.proj_drop = nn.Dropout(proj_drop)

# #         half = self.head_dim // 2
# #         self.patch_rope_x = RotaryEmbedding(half, base=rope_base)
# #         self.patch_rope_y = RotaryEmbedding(half, base=rope_base)
# #         self.reg_rope_x = RotaryEmbedding(half, base=reg_rope_base)
# #         self.reg_rope_y = RotaryEmbedding(half, base=reg_rope_base)

# #     def _reshape_heads(self, t):
# #         B, N, C = t.shape
# #         # (B, h, N, d)
# #         return t.reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)

# #     def _patch_positions(self, hw, device, dtype):
# #         H, W = hw
# #         ys = torch.arange(H, device=device, dtype=dtype) - (H - 1) / 2
# #         xs = torch.arange(W, device=device, dtype=dtype) - (W - 1) / 2
# #         yy, xx = torch.meshgrid(ys, xs, indexing="ij")
# #         return xx.reshape(-1), yy.reshape(-1)

# #     def _register_positions(self, num_registers, device, dtype):
# #         side = math.ceil(math.sqrt(num_registers))
# #         ys = torch.arange(side, device=device, dtype=dtype) - (side - 1) / 2
# #         xs = torch.arange(side, device=device, dtype=dtype) - (side - 1) / 2
# #         yy, xx = torch.meshgrid(ys, xs, indexing="ij")
# #         return xx.reshape(-1)[:num_registers], yy.reshape(-1)[:num_registers]

# #     def _apply_2d_rope(self, t, x_pos, y_pos, rope_x, rope_y):
# #         half = t.shape[-1] // 2
# #         tx, ty = t[..., :half], t[..., half:]
# #         tx = rope_x(tx, x_pos)
# #         ty = rope_y(ty, y_pos)
# #         return torch.cat([tx, ty], dim=-1)

# #     def _apply_rope_to_token_set(self, t, hw, num_registers, device, dtype):
# #         H, W = hw
# #         num_patch = H * W
# #         expected = num_patch + num_registers
# #         assert t.shape[2] == expected, (
# #             f"Token count mismatch: got {t.shape[2]}, expected {expected} "
# #             f"(num_patch={num_patch}, num_registers={num_registers})"
# #         )
# #         parts = []
# #         if num_patch > 0:
# #             px, py = self._patch_positions(hw, device=device, dtype=dtype)
# #             t_patch = self._apply_2d_rope(t[:, :, :num_patch], px, py,
# #                                           self.patch_rope_x, self.patch_rope_y)
# #             parts.append(t_patch)
# #         if num_registers > 0:
# #             rx, ry = self._register_positions(num_registers, device=device, dtype=dtype)
# #             t_reg = self._apply_2d_rope(t[:, :, num_patch:], rx, ry,
# #                                         self.reg_rope_x, self.reg_rope_y)
# #             parts.append(t_reg)
# #         return torch.cat(parts, dim=2)

# #     def forward(self, x, hw, num_registers=4, query=None, query_hw=None,
# #                 query_num_registers=4):
# #         """
# #         x: encoder memory, shape (B, N_mem, C)
# #         hw: patch grid for encoder memory
# #         query: optional decoder/query tokens, shape (B, N_q, C)
# #         query_hw: optional patch grid for query tokens if they are spatial
# #         query_num_registers: number of query-side registers, if any

# #         If query is None -> self-attention on x
# #         If query is not None -> cross-attention, Q from query and K,V from x
# #         """
# #         memory = x
# #         B, N_mem, C = memory.shape
# #         if query is None:
# #             query = memory
# #             query_hw = hw
# #             query_num_registers = num_registers
# #         Bq, Nq, Cq = query.shape
# #         assert Bq == B and Cq == C, "Query batch size and embedding dim must match memory"

# #         q = self._reshape_heads(self.q_proj(query))  # (B, h, Nq, d)
# #         k = self._reshape_heads(self.k_proj(memory))  # (B, h, N_mem, d)
# #         v = self._reshape_heads(self.v_proj(memory))  # (B, h, N_mem, d)

# #         q = self.q_norm(q)
# #         k = self.k_norm(k)

# #         k = self._apply_rope_to_token_set(k, hw, num_registers, device=memory.device, dtype=memory.dtype)
# #         q = self._apply_rope_to_token_set(q, query_hw, query_num_registers, device=query.device, dtype=query.dtype)

# #         out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop if self.training else 0.0)
# #         out = out.transpose(1, 2).reshape(B, Nq, C)
# #         out = self.proj(out)
# #         out = self.proj_drop(out)
# #         return out

# #     # def forward(self, x, hw, query=None, num_registers=0):
# #     #     B, N, C = x.shape
# #     #     qkv = self.qkv(x).reshape(B, N, 3, self. num_heads, self.head_dim)
# #     #     qkv = qkv.permute (2, 0, 3, 1, 4)  # ({Q, K, V}, B, heads, N, head_dim)
# #     #     q, k, v = qkv[0], qkv[1], qkv[2]

# #     #     q = self.q_norm(q)
# #     #     k = self.k_norm(k)

# #     #     num_patch = hw[0] * hw [1]
# #     #     px, py = self._patch_positions(hw, device=x.device, dtype=x.dtype)

# #     #     q_patch = self._apply_2d_rope(q[:, :, :num_patch], px, py,
# #     #                                    self.patch_rope_x, self.patch_rope_y)
# #     #     k_patch = self._apply_2d_rope(k[:, :, :num_patch], px, py,
# #     #                                    self.patch_rope_x, self.patch_rope_y)
# #     #     if num_registers > 0:
# #     #         rx, ry = self._register_positions(num_registers, device=x.device, dtype=x.dtype)
# #     #         q_reg = self._apply_2d_rope(q[:, :, num_patch:], rx, ry,
# #     #                                    self.reg_rope_x, self.reg_rope_y)
# #     #         k_reg = self._apply_2d_rope(k[:, :, num_patch:], rx, ry,
# #     #                                    self.reg_rope_x, self.reg_rope_y)
# #     #         q = torch.cat([q_patch, q_reg], dim=2)
# #     #         k = torch.cat([k_patch, k_reg], dim=2)
# #     #     else:
# #     #         q, k = q_patch, k_patch
        
# #     #     x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop if self.training else 0.0)
# #     #     x = x.transpose(1, 2). reshape(B, N, C)
# #     #     x = self.proj(x)
# #     #     x = self.proj_drop(x)
# #     #     return x

# class ViT5Attention(nn.Module):
#     def __init__(self, dim, num_heads, attn_drop=0.0, proj_drop=0.0,
#                  rope_base=1e-4, reg_rope_base=1e-3):
#         super().__init__()
#         assert dim % num_heads == 0, "embed_dim must be divisible by num_heads"
#         self.dim = dim
#         self.num_heads = num_heads
#         self.head_dim = dim // num_heads
#         assert self.head_dim % 4 == 0, "head_dim must be divisible by 4 for 2D RoPE"

#         self.q_proj = nn.Linear(dim, dim, bias=False)
#         self.k_proj = nn.Linear(dim, dim, bias=False)
#         self.v_proj = nn.Linear(dim, dim, bias=False)
#         self.q_norm = nn.RMSNorm(normalized_shape=self.head_dim)
#         self.k_norm = nn.RMSNorm(normalized_shape=self.head_dim)
#         self.proj = nn.Linear(dim, dim, bias=True)
#         self.attn_drop = attn_drop
#         self.proj_drop = nn.Dropout(proj_drop)

#         half = self.head_dim // 2
#         self.patch_rope_x = RotaryEmbedding(half, base=rope_base)
#         self.patch_rope_y = RotaryEmbedding(half, base=rope_base)
#         self.reg_rope_x = RotaryEmbedding(half, base=reg_rope_base)
#         self.reg_rope_y = RotaryEmbedding(half, base=reg_rope_base)

#     def _reshape_heads(self, t):
#         B, N, C = t.shape
#         return t.reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)

#     def _grid_coords(self, hw, device, dtype):
#         if hw is None:
#             raise ValueError("hw must be provided when coords is None.")
#         H, W = hw

#         if H > 1:
#             ys = torch.linspace(-1.0, 1.0, H, device=device, dtype=dtype)
#         else:
#             ys = torch.zeros(1, device=device, dtype=dtype)

#         if W > 1:
#             xs = torch.linspace(-1.0, 1.0, W, device=device, dtype=dtype)
#         else:
#             xs = torch.zeros(1, device=device, dtype=dtype)

#         yy, xx = torch.meshgrid(ys, xs, indexing="ij")
#         return torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)  # (H*W, 2)

#     def _register_coords(self, num_registers, device, dtype):
#         if num_registers == 0:
#             return torch.empty(0, 2, device=device, dtype=dtype)

#         side = math.ceil(math.sqrt(num_registers))

#         if side > 1:
#             ys = torch.linspace(-1.0, 1.0, side, device=device, dtype=dtype)
#             xs = torch.linspace(-1.0, 1.0, side, device=device, dtype=dtype)
#         else:
#             ys = torch.zeros(1, device=device, dtype=dtype)
#             xs = torch.zeros(1, device=device, dtype=dtype)

#         yy, xx = torch.meshgrid(ys, xs, indexing="ij")
#         coords = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)
#         return coords[:num_registers]  # (R, 2)

#     def _rope_1d(self, x, positions, rope):
#         inv_freq = rope.inv_freq.to(device=x.device, dtype=x.dtype)
#         positions = positions.to(device=x.device, dtype=x.dtype)

#         if positions.ndim == 1:
#             freqs = torch.einsum("n,d->nd", positions, inv_freq)
#             emb = torch.repeat_interleave(freqs, repeats=2, dim=-1)
#             cos = emb.cos().unsqueeze(0).unsqueeze(0)   # (1, 1, N, Dh)
#             sin = emb.sin().unsqueeze(0).unsqueeze(0)
#         elif positions.ndim == 2:
#             freqs = torch.einsum("bn,d->bnd", positions, inv_freq)
#             emb = torch.repeat_interleave(freqs, repeats=2, dim=-1)
#             cos = emb.cos().unsqueeze(1)                # (B, 1, N, Dh)
#             sin = emb.sin().unsqueeze(1)
#         else:
#             raise ValueError(
#                 f"positions must have shape (N,) or (B, N), got {tuple(positions.shape)}"
#             )

#         return x * cos + rotate_half(x) * sin

#     def _apply_2d_rope(self, t, coords, rope_x, rope_y):
#         half = t.shape[-1] // 2
#         tx, ty = t[..., :half], t[..., half:]

#         x_pos = coords[..., 0]
#         y_pos = coords[..., 1]

#         tx = self._rope_1d(tx, x_pos, rope_x)
#         ty = self._rope_1d(ty, y_pos, rope_y)
#         return torch.cat([tx, ty], dim=-1)

#     def _apply_rope_to_token_set(self, t, hw=None, num_registers=0, coords=None,
#                                  device=None, dtype=None):
#         if coords is None:
#             spatial_coords = self._grid_coords(hw, device=device, dtype=dtype)   # (N, 2)
#         else:
#             spatial_coords = coords.to(device=device, dtype=dtype)
#             if spatial_coords.ndim not in (2, 3) or spatial_coords.shape[-1] != 2:
#                 raise ValueError(
#                     f"coords must have shape (N, 2) or (B, N, 2), got {tuple(spatial_coords.shape)}"
#                 )

#         n_spatial = spatial_coords.shape[-2]
#         expected = n_spatial + num_registers
#         if t.shape[2] != expected:
#             raise ValueError(
#                 f"Token count mismatch: got {t.shape[2]}, expected {expected} "
#                 f"(num_spatial={n_spatial}, num_registers={num_registers})"
#             )

#         parts = []

#         if n_spatial > 0:
#             t_spatial = self._apply_2d_rope(
#                 t[:, :, :n_spatial],
#                 spatial_coords,
#                 self.patch_rope_x,
#                 self.patch_rope_y,
#             )
#             parts.append(t_spatial)

#         if num_registers > 0:
#             reg_coords = self._register_coords(num_registers, device=device, dtype=dtype)
#             t_reg = self._apply_2d_rope(
#                 t[:, :, n_spatial:],
#                 reg_coords,
#                 self.reg_rope_x,
#                 self.reg_rope_y,
#             )
#             parts.append(t_reg)

#         if len(parts) == 1:
#             return parts[0]
#         return torch.cat(parts, dim=2)

#     def forward(self, x, hw=None, num_registers=4, query=None, query_hw=None,
#                 query_num_registers=4, memory_coords=None, query_coords=None):
#         """
#         x: encoder memory, shape (B, N_mem, C)
#         hw: memory grid if memory_coords is None
#         memory_coords: optional explicit coordinates for memory spatial tokens,
#                        shape (N_mem_spatial, 2) or (B, N_mem_spatial, 2)

#         query: optional decoder/query tokens, shape (B, N_q, C)
#         query_hw: query grid if query_coords is None
#         query_coords: optional explicit coordinates for query spatial tokens,
#                       shape (N_q_spatial, 2) or (B, N_q_spatial, 2)

#         If query is None -> self-attention on x
#         If query is not None -> cross-attention, Q from query and K,V from x
#         """
#         memory = x
#         B, N_mem, C = memory.shape

#         if query is None:
#             query = memory
#             query_hw = hw
#             query_num_registers = num_registers
#             query_coords = memory_coords

#         Bq, Nq, Cq = query.shape
#         assert Bq == B and Cq == C, "Query batch size and embedding dim must match memory"

#         q = self._reshape_heads(self.q_proj(query))
#         k = self._reshape_heads(self.k_proj(memory))
#         v = self._reshape_heads(self.v_proj(memory))

#         q = self.q_norm(q)
#         k = self.k_norm(k)

#         k = self._apply_rope_to_token_set(
#             k,
#             hw=hw,
#             num_registers=num_registers,
#             coords=memory_coords,
#             device=memory.device,
#             dtype=memory.dtype,
#         )

#         q = self._apply_rope_to_token_set(
#             q,
#             hw=query_hw,
#             num_registers=query_num_registers,
#             coords=query_coords,
#             device=query.device,
#             dtype=query.dtype,
#         )

#         out = F.scaled_dot_product_attention(
#             q, k, v,
#             dropout_p=self.attn_drop if self.training else 0.0
#         )
#         out = out.transpose(1, 2).reshape(B, Nq, C)
#         out = self.proj(out)
#         out = self.proj_drop(out)
#         return out

# # class ViT5Block(nn.Module):
# #     def __init__(self, dim, num_heads, mlp_ratio=4.0, drop=0.0, attn_drop=0.0,
# #                   layerscale_init=1e-4, rope_base=1e-4, reg_rope_base=1e-3,
# #                   decoder=False):
# #         super().__init__()
# #         if decoder:
# #             self.norm_kv = nn.RMSNorm(normalized_shape=dim)
# #         self.norm1 = nn.RMSNorm(normalized_shape=dim)
# #         self.attn = ViT5Attention(dim=dim, num_heads=num_heads,
# #                                    attn_drop=attn_drop, proj_drop=drop,
# #                                    rope_base=rope_base, reg_rope_base=reg_rope_base)
# #         self.ls1 = LayerScale(dim, init_value=layerscale_init)
# #         self.norm2 = nn.RMSNorm(normalized_shape=dim)
# #         self.mlp = MLP(dim, mlp_ratio, drop)
# #         self.ls2 = LayerScale(dim, init_value=layerscale_init)

# #     def forward(self, x, hw, num_registers=4, memory=None,
# #                  memory_hw=None, memory_num_registers=0):
# #         """
# #         Self-attention:
# #             x: (B, N, D), hw corresponds to x

# #         Cross-attention:
# #             x: query stream, shape (B, Nq, D)
# #             hw: query grid
# #             memory: encoder memory, shape (B, Nm, D)
# #             memory_hw: memory grid
# #         """

# #         if memory is None:
# #             attn_out = self.attn(x=self.norm1(x), hw=hw, query=None, 
# #                                  num_registers=num_registers)
# #         else:
# #             assert memory_hw is not None, "memory_hw must be provided for cross-attention"

# #             q = self.norm1(x)
# #             m = self.norm_kv(memory)

# #             attn_out = self.attn(x=m, hw=memory_hw, query=q, 
# #                                  num_registers=memory_num_registers, query_hw=hw,
# #                                  query_num_registers=num_registers)

# #         x = x + self.ls1(attn_out)
# #         x = x + self.ls2(self.mlp(self.norm2(x)))
# #         return x
# #     # def forward(self, x, hw, num_registers=0):
# #     #     # x: (B, N, D)
# #     #     x = x + self.ls1(self.attn(self.norm1(x), hw, num_registers))
# #     #     x = x + self.ls2(self.mlp(self.norm2(x)))
# #     #     return x

# class ViT5Block(nn.Module):
#     def __init__(self, dim, num_heads, mlp_ratio=4.0, drop=0.0, attn_drop=0.0,
#                  layerscale_init=1e-4, rope_base=1e-4, reg_rope_base=1e-3,
#                  decoder=False):
#         super().__init__()
#         if decoder:
#             self.norm_kv = nn.RMSNorm(normalized_shape=dim)
#         self.norm1 = nn.RMSNorm(normalized_shape=dim)
#         self.attn = ViT5Attention(
#             dim=dim, num_heads=num_heads,
#             attn_drop=attn_drop, proj_drop=drop,
#             rope_base=rope_base, reg_rope_base=reg_rope_base
#         )
#         self.ls1 = LayerScale(dim, init_value=layerscale_init)
#         self.norm2 = nn.RMSNorm(normalized_shape=dim)
#         self.mlp = MLP(dim, mlp_ratio, drop)
#         self.ls2 = LayerScale(dim, init_value=layerscale_init)

#     def forward(self, x, hw=None, num_registers=4, coords=None,
#                 memory=None, memory_hw=None, memory_num_registers=0,
#                 memory_coords=None):
#         if memory is None:
#             attn_out = self.attn(
#                 x=self.norm1(x),
#                 hw=hw,
#                 num_registers=num_registers,
#                 memory_coords=coords,
#             )
#         else:
#             assert memory_hw is not None or memory_coords is not None, \
#                 "memory_hw or memory_coords must be provided for cross-attention"

#             q = self.norm1(x)
#             m = self.norm_kv(memory)

#             attn_out = self.attn(
#                 x=m,
#                 hw=memory_hw,
#                 num_registers=memory_num_registers,
#                 memory_coords=memory_coords,
#                 query=q,
#                 query_hw=hw,
#                 query_num_registers=num_registers,
#                 query_coords=coords,
#             )

#         x = x + self.ls1(attn_out)
#         x = x + self.ls2(self.mlp(self.norm2(x)))
#         return x

# class D4RTLikeEncoder(nn.Module):
#     def __init__(self, img_size=64, nSubaps=8, in_chans=1, embed_dim=768,
#                  depth=12, num_heads=12, mlp_ratio=4.0, drop=0.0, attn_drop=0.0,
#                  num_registers=4, layerscale_init=1e-4, rope_base=1e-4,
#                  reg_rope_base=1e-3):
#         super().__init__()
#         self.patch_embed = PatchEmbed(img_size, nSubaps, in_chans, embed_dim)
#         self.pos_embed = FourierPosEmbed(nSubaps, embed_dim)
#         #self.pos_embed = AbsolutePosEmbed(nSubaps, embed_dim)
#         self.num_registers = num_registers
#         if num_registers > 0:
#             self.register_tokens = nn.Parameter(torch.zeros(1, num_registers, embed_dim))
#             nn.init.trunc_normal_(self.register_tokens, std=0.02)
#         else:
#             self.register_tokens = None

#         self.blocks = nn.ModuleList([
#             ViT5Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
#                          drop=drop, attn_drop=attn_drop,
#                          layerscale_init=layerscale_init, rope_base=rope_base,
#                          reg_rope_base=reg_rope_base)
#             for _ in range(depth)
#         ])
#         self.norm = nn.RMSNorm(normalized_shape=embed_dim)
#         self.apply(self._init_weights)
    
#     def _init_weights(self, m):
#         if isinstance(m, nn.Linear):
#             nn.init.trunc_normal_(m.weight, std=0.02)
#             if m.bias is not None:
#                 nn.init.zeros_(m.bias)


#     def forward(self, x, return_registers=False, return_local_featmap=False):
#         # x: (B, 1, H, W)
#         x, local_feat_map, hw = self.patch_embed(x)  # (B, N, D)
#         x = self.pos_embed(x, hw) 
#         if self.num_registers > 0:
#             reg = self.register_tokens.expand(x.shape[0], -1, -1)
#             x = torch.cat([x, reg], dim=1)  # appends registers after patches
#         for blk in self.blocks:
#             x = blk(x, hw, self.num_registers)
#         x = self.norm(x)
#         num_patch = hw[0] * hw[1]
#         patch_tokens = x[:, :num_patch]
#         reg_tokens = x[:, num_patch:] if self.num_registers > 0 else None
#         if return_registers:
#             return patch_tokens, local_feat_map, reg_tokens
#         # (B, N, D): global scene representation
#         if return_local_featmap:
#             return patch_tokens, local_feat_map
#         return patch_tokens

# class PreEncoderSubapContext(nn.Module):
#     def __init__(self, in_chans, patch_size, local_dim):
#         super().__init__()
#         self.subap_embed = nn.Conv2d(
#             in_chans, local_dim,
#             kernel_size=patch_size,
#             stride=patch_size
#         )

#     def forward(self, x):
#         return self.subap_embed(x)  # (B, C_local, H_sub, W_sub)

# class LocalSensorContext(nn.Module):
#     def __init__(self, in_dim, embed_dim):
#         super().__init__()
#         self.proj = nn.Sequential(
#             nn.Linear(in_dim, embed_dim),
#             nn.GELU(),
#             nn.Linear(embed_dim, embed_dim)
#         )
#         # self.proj = nn.Linear(in_dim, embed_dim)

#     def forward(self, feat_map, coords):
#         """
#         feat_map: (B, C, Hf, Wf)
#         coords:   (B, N, 2)
#         out:      (B, N, D)
#         """
#         B = feat_map.shape[0]
#         N = coords.shape[1]

#         grid = coords.view(B, N, 1, 2)
#         sampled = F.grid_sample(feat_map, grid, mode="bilinear",
#                                  padding_mode="zeros", align_corners=True)  # (B, C, N, 1)
#         sampled = sampled.squeeze(-1).transpose(1, 2)  # (B, N, C)
#         return self.proj(sampled)

# # class PhaseQueryBuilder(nn.Module):
# #     def __init__(self, embed_dim, local_context_dim=None, n_coords_diam=32):
# #         super().__init__()
# #         if local_context_dim is None:
# #             local_context_dim = embed_dim
# #         self.coord_embed = FourierPosEmbed(n_coords_diam, embed_dim)
# #         self.local_context = LocalSensorContext(local_context_dim, embed_dim)
# #         self.query_bias = nn.Parameter(torch.zeros(1, 1, embed_dim))

# #     @staticmethod
# #     def make_output_grid(batch_size, out_h, out_w, pupil):
# #         ys = torch.linspace(-1.0, 1.0, out_h, device=pupil.device, dtype=pupil.dtype)
# #         xs = torch.linspace(-1.0, 1.0, out_w, device=pupil.device, dtype=pupil.dtype)
# #         yy, xx = torch.meshgrid(ys, xs, indexing="ij")
# #         coords = torch.stack([xx, yy], dim=-1).view(1, out_h * out_w, 2)
# #         coords = coords.expand(batch_size, -1, -1)
# #         flattened_pupil = pupil.reshape(batch_size, out_h * out_w) > 0.5
# #         return coords, flattened_pupil

# #     def forward(self, out_h, out_w, batch_size, local_feat_map, pupil):
# #         coords, flattened_pupil = self.make_output_grid(batch_size, out_h, out_w, pupil)
# #         q = self.coord_embed.embed_coords(coords)
# #         q = q + self.local_context(local_feat_map, coords)
# #         q = q + self.query_bias
# #         return q, coords, flattened_pupil

# class PhaseQueryBuilder(nn.Module):
#     def __init__(self, embed_dim, local_context_dim=None, n_coords_diam=32):
#         super().__init__()
#         if local_context_dim is None:
#             local_context_dim = embed_dim
#         self.coord_embed = FourierPosEmbed(n_coords_diam, embed_dim)
#         self.local_context = LocalSensorContext(local_context_dim, embed_dim)
#         self.query_bias = nn.Parameter(torch.zeros(1, 1, embed_dim))

#     @staticmethod
#     def make_output_grid(batch_size, out_h, out_w, pupil):
#         ys = torch.linspace(-1.0, 1.0, out_h, device=pupil.device, dtype=pupil.dtype)
#         xs = torch.linspace(-1.0, 1.0, out_w, device=pupil.device, dtype=pupil.dtype)
#         yy, xx = torch.meshgrid(ys, xs, indexing="ij")
#         coords = torch.stack([xx, yy], dim=-1).view(1, out_h * out_w, 2)
#         coords = coords.expand(batch_size, -1, -1)
#         flattened_pupil = pupil.reshape(batch_size, out_h * out_w) > 0.5
#         return coords, flattened_pupil

#     @staticmethod
#     def sample_sparse_queries(batch_size, out_h, out_w, pupil, num_queries):
#         device = pupil.device
#         flat_pupil = pupil.reshape(batch_size, out_h * out_w) > 0.5

#         query_idx = []
#         for b in range(batch_size):
#             valid = torch.nonzero(flat_pupil[b], as_tuple=False).squeeze(-1)

#             if valid.numel() == 0:
#                 raise ValueError("Pupil mask has no valid pixels for at least one batch element.")

#             if valid.numel() >= num_queries:
#                 perm = torch.randperm(valid.numel(), device=device)[:num_queries]
#                 idx = valid[perm]
#             else:
#                 extra = valid[torch.randint(0, valid.numel(), (num_queries - valid.numel(),), device=device)]
#                 idx = torch.cat([valid, extra], dim=0)

#             query_idx.append(idx)

#         query_idx = torch.stack(query_idx, dim=0)  # (B, Nq)

#         ys = query_idx // out_w
#         xs = query_idx % out_w

#         if out_w > 1:
#             x_norm = 2.0 * xs.to(pupil.dtype) / (out_w - 1) - 1.0
#         else:
#             x_norm = torch.zeros_like(xs, dtype=pupil.dtype)

#         if out_h > 1:
#             y_norm = 2.0 * ys.to(pupil.dtype) / (out_h - 1) - 1.0
#         else:
#             y_norm = torch.zeros_like(ys, dtype=pupil.dtype)

#         coords = torch.stack([x_norm, y_norm], dim=-1)  # (B, Nq, 2)
#         return coords, query_idx, flat_pupil

#     def forward(self, out_h, out_w, batch_size, local_feat_map, pupil, num_queries=None):
#         if num_queries is None:
#             coords, flattened_pupil = self.make_output_grid(batch_size, out_h, out_w, pupil)
#             query_idx = None
#         else:
#             coords, query_idx, flattened_pupil = self.sample_sparse_queries(
#                 batch_size, out_h, out_w, pupil, num_queries
#             )

#         q = self.coord_embed.embed_coords(coords)
#         q = q + self.local_context(local_feat_map, coords)
#         q = q + self.query_bias
#         return q, coords, flattened_pupil, query_idx

# # class DecoderBlock(nn.Module):
# #     def __init__(self, dim, num_heads, mlp_ratio, drop, attn_drop):
# #         super().__init__()
# #         self.norm_q = nn.LayerNorm(dim)
# #         self.norm_mem = nn.LayerNorm(dim)
# #         self.cross_attn = nn.MultiheadAttention(dim, num_heads, attn_drop, batch_first=True)
# #         self.norm_mlp = nn.LayerNorm(dim)
# #         self.mlp = MLP(dim, mlp_ratio, drop)

# #     def forward(self, q, memory):
# #         h = q
# #         qn = self.norm_q(q)
# #         mn = self.norm_mem(memory)
# #         q_attn, _ = self.cross_attn(qn, mn, mn, need_weights=False)
# #         q = h + q_attn
# #         h = q
# #         q = h + self.mlp(self.norm_mlp(q))
# #         return q


# class D4RTLikeDecoder(nn.Module):
#     """
#     Sparse query decoder:
#     - encoder memory (B, N, D)
#     - one query per output pixel
#     - output phase map: (B, 1, H_out, W_out)
#     """
#     def __init__(self, encoder_embed_dim, nSubaps, embed_dim=768, depth=8, num_heads=12, mlp_ratio=4.0, n_coords_diam=32,
#                  local_context_dim=1, drop=0.0, attn_drop=0.0, num_registers=4, layerscale_init=1e-4, rope_base=1e-4,
#                  reg_rope_base=1e-3, head_hidden_dim=None):
#         super().__init__()
#         self.encoder_embed_dim = encoder_embed_dim
#         self.nSubaps = nSubaps
#         self.embed_dim = embed_dim

#         self.memory_proj = (
#             nn.Identity() if encoder_embed_dim == embed_dim else nn.Linear(encoder_embed_dim, embed_dim)
#         )

#         self.num_registers = num_registers
#         if num_registers > 0:
#             self.register_tokens = nn.Parameter(torch.zeros(1, num_registers, embed_dim))
#             nn.init.trunc_normal_(self.register_tokens, std=0.02)
#         else:
#             self.register_tokens = None

#         self.query_builder = PhaseQueryBuilder(embed_dim, local_context_dim, n_coords_diam)
#         self.blocks = nn.ModuleList([
#             ViT5Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
#                          drop=drop, attn_drop=attn_drop,
#                          layerscale_init=layerscale_init, rope_base=rope_base,
#                          reg_rope_base=reg_rope_base, decoder=True)
#             for _ in range(depth)])
        
#         self.norm = nn.RMSNorm(normalized_shape=embed_dim)
        
#         # self.blocks = nn.ModuleList([
#         #     DecoderBlock(embed_dim, num_heads, mlp_ratio, drop, attn_drop)
#         #     for _ in range(depth)
#         # ])
#         hidden = embed_dim if head_hidden_dim is None else head_hidden_dim
#         self.phase_head = nn.Sequential(
#             nn.Linear(embed_dim, hidden),
#             nn.GELU(),
#             nn.Linear(hidden, 1)
#         )
#         self.apply(self._init_weights)

#     def _init_weights(self, m):
#         if isinstance(m, nn.Linear):
#             nn.init.trunc_normal_(m.weight, std=0.02)
#             if m.bias is not None:
#                 nn.init.zeros_(m.bias)

#     def forward(self, memory, out_h, out_w, local_feat_map, pupil, fill_value=0.0,
#             num_queries=None, return_queries=False, return_registers=False,
#             return_sparse=True):
#         memory = self.memory_proj(memory)

#         B = memory.shape[0]
#         q, coords, flattened_pupil, query_idx = self.query_builder(
#             out_h, out_w, B, local_feat_map, pupil, num_queries)

#         if self.num_registers > 0:
#             reg = self.register_tokens.expand(q.shape[0], -1, -1)
#             q = torch.cat([q, reg], dim=1)

#         for blk in self.blocks:
#             q = blk(x=q, hw=None, coords=coords, num_registers=self.num_registers,
#                     memory=memory, memory_hw=(self.nSubaps, self.nSubaps),
#                     memory_num_registers=0)
#         q = self.norm(q)

#         num_query_tokens = coords.shape[1]
#         q_tokens = q[:, :num_query_tokens]
#         reg_tokens = q[:, num_query_tokens:] if self.num_registers > 0 else None

#         phase_sparse = self.phase_head(q_tokens).squeeze(-1)

#         if query_idx is None:
#             phase = torch.where(
#                 flattened_pupil, phase_sparse, torch.full_like(phase_sparse, fill_value)
#             )
#             phase = phase.view(B, 1, out_h, out_w)

#             if return_queries:
#                 if return_registers:
#                     return phase, q_tokens, coords, query_idx, reg_tokens
#                 return phase, q_tokens, coords, query_idx
#             return phase

#         if return_sparse:
#             return phase_sparse, query_idx

#         phase = torch.full((B, out_h * out_w), fill_value,
#                             device=phase_sparse.device, dtype=phase_sparse.dtype)
#         phase.scatter_(1, query_idx, phase_sparse)
#         phase = torch.where(flattened_pupil, phase, torch.full_like(phase, fill_value))
#         phase = phase.view(B, 1, out_h, out_w)

#         if return_queries:
#             if return_registers:
#                 return phase, q_tokens, coords, query_idx, reg_tokens
#             return phase, q_tokens, coords, query_idx
#         return phase
#     # def forward(self, memory, out_h, out_w, local_feat_map, pupil, fill_value=0.0, num_queries=512,
#     #              return_queries=False, return_registers=False, return_local_featmap=False):
#     #     """
#     #     memory: (B, N_mem, D)
#     #     local_feat_map: (B, C, Hf, Wf)
#     #     pupil: (B, 1, H_out, W_out)
#     #     num_queries:
#     #         - None -> dense decode over full grid
#     #         - int  -> sparse decode over sampled pupil-valid queries
#     #     """
#     #     memory = self.memory_proj(memory)

#     #     B = memory.shape[0]
#     #     q, coords, flattened_pupil, query_idx = self.query_builder(
#     #         out_h, out_w, B, local_feat_map, pupil, num_queries
#     #     )
#     #     if self.num_registers > 0:
#     #         reg = self.register_tokens.expand(q.shape[0], -1, -1)
#     #         q = torch.cat([q, reg], dim=1)
#     #     for blk in self.blocks:            # encoder doesnt return registers!!
#     #         q = blk(x=q, hw=(out_h, out_w), memory=memory,
#     #                 memory_hw=(self.nSubaps, self.nSubaps), memory_num_registers=0)
#     #     q = self.norm(q)
#     #     phase_sparse = self.phase_head(q).squeeze(-1)  # (B, Nq)

#     #     if query_idx is None:
#     #         phase = torch.where(
#     #             flattened_pupil, phase_sparse, torch.full_like(phase_sparse, fill_value)
#     #         )
#     #         phase = phase.view(B, 1, out_h, out_w)

#     #         if return_queries:
#     #             return phase, q, coords, query_idx
#     #         return phase

#     #     phase = torch.full((B, out_h * out_w), fill_value,
#     #                         device=phase_sparse.device, dtype=phase_sparse.dtype)
#     #     phase.scatter_(1, query_idx, phase_sparse)
#     #     phase = torch.where(flattened_pupil, phase,
#     #                         torch.full_like(phase, fill_value))
#     #     phase = phase.view(B, 1, out_h, out_w)

#     #     if return_queries:
#     #         return phase, q, coords, query_idx
#     #     return phase


#     # def forward(self, memory, out_h, out_w, local_feat_map, pupil,
#     #             fill_value=0.0, return_queries=False, num_queries=2048):
#     #     """
#     #     memory: (B, N_mem, D)
#     #     local_feat_map: (B, C, Hf, Wf)
#     #     pupil: (B, 1, H_out, W_out)
#     #     num_queries:
#     #         - None -> dense decode over full grid
#     #         - int  -> sparse decode over sampled pupil-valid queries
#     #     """
#     #     memory = self.memory_proj(memory)
#     #     B = memory.shape[0]
#     #     q, coords, flattened_pupil, query_idx = self.query_builder(
#     #         out_h, out_w, B, local_feat_map, pupil, num_queries=num_queries
#     #     )

#     #     for blk in self.blocks:
#     #         q = blk(q, memory)

#     #     q = self.norm(q)
#     #     phase_sparse = self.phase_head(q).squeeze(-1)  # (B, Nq)

#     #     if query_idx is None:
#     #         phase = torch.where(
#     #             flattened_pupil, phase_sparse, torch.full_like(phase_sparse, fill_value)
#     #         )
#     #         phase = phase.view(B, 1, out_h, out_w)

#     #         if return_queries:
#     #             return phase, q, coords, query_idx
#     #         return phase

#     #     phase = torch.full(
#     #         (B, out_h * out_w),
#     #         fill_value,
#     #         device=phase_sparse.device,
#     #         dtype=phase_sparse.dtype
#     #     )

#     #     phase.scatter_(1, query_idx, phase_sparse)

#     #     phase = torch.where(
#     #         flattened_pupil, phase, torch.full_like(phase, fill_value)
#     #     )
#     #     phase = phase.view(B, 1, out_h, out_w)

#     #     if return_queries:
#     #         return phase, q, coords, query_idx
#     #     return phase


# class SHViT(nn.Module):
#     def __init__(self, encoder, decoder):
#         super().__init__()
#         self.encoder = encoder
#         self.decoder = decoder

#         enc_dim = self.encoder.patch_embed.embed_dim
#         dec_local_dim = self.decoder.query_builder.local_context.proj[0].in_features

#         self.pre_encoder_context = PreEncoderSubapContext(in_chans=1, patch_size=self.encoder.patch_embed.patch_size, local_dim=dec_local_dim)


#         if enc_dim != self.decoder.encoder_embed_dim:
#             raise ValueError(
#                 f"Decoder encoder_embed_dim={self.decoder.encoder_embed_dim} must match "
#                 f"encoder output dim={enc_dim}"
#             )

#         # if enc_dim != dec_local_dim:
#         #     raise ValueError(
#         #         f"Decoder local_context_dim={dec_local_dim} must match "
#         #         f"encoder patch projection channels={enc_dim}"
#         #     )

#     def forward(self, x, pupil, out_h, out_w, fill_value=0.0,
#                 return_queries=False, return_memory=False, num_queries=None,
#                 return_sparse=True):
#         local_subap_grid = self.pre_encoder_context(x)
#         memory = self.encoder(x)
#         out = self.decoder(memory, out_h, out_w, local_subap_grid, pupil,
#                             fill_value=fill_value, return_queries=return_queries,
#                             num_queries=num_queries, return_sparse=return_sparse)
#         if return_sparse:
#             phase_sparse, query_idx = out
#             return phase_sparse, query_idx

#         if return_queries:
#             phase, q, coords, query_idx = out
#             if return_memory:
#                 return phase, q, coords, query_idx, memory, local_subap_grid
#             return phase, q, coords, query_idx

#         if return_memory:
#             return out, memory, local_subap_grid
#         return out


