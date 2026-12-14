"""F-branch input (c3_protocol §2): luma (BT.601) of the 224 x 224 C2 v3 frame -> 8 x 8 blocks (28 x 28 = 784) ->
orthonormal DCT-II -> log(|c| + 1e-3) of the 63 AC coefficients -> mean and std (population) over the 16 blocks of
each 32 x 32 cell -> 49 tokens x 126 (63 means, then 63 stds). A11: the block grid is moved by `shift` pixels
(circular roll), so it no longer lines up with the JPEG grid of the stored frames.
"""
from __future__ import annotations

import math

import torch

BLOCK, GRID, CELL = 8, 28, 4  # 224 / 8 = 28 blocks per side, 4 x 4 blocks per 32 px cell -> 7 x 7 cells
N_AC = BLOCK * BLOCK - 1
EPS = 1e-3
LUMA = (0.299, 0.587, 0.114)


def dct_matrix(n: int = BLOCK, dtype=torch.float64) -> torch.Tensor:
    """Orthonormal DCT-II matrix D (D @ D.T = I); coefficients of a block X are D @ X @ D.T."""
    k = torch.arange(n, dtype=dtype).view(-1, 1)
    i = torch.arange(n, dtype=dtype).view(1, -1)
    d = torch.cos(math.pi * (2 * i + 1) * k / (2 * n)) * math.sqrt(2 / n)
    d[0] /= math.sqrt(2)
    return d


def luma(frames: torch.Tensor) -> torch.Tensor:
    """uint8 / float RGB (..., 3, H, W) in 0..255 -> Y (..., H, W) float32."""
    f = frames.float()
    return LUMA[0] * f[..., 0, :, :] + LUMA[1] * f[..., 1, :, :] + LUMA[2] * f[..., 2, :, :]


def block_dct(y: torch.Tensor) -> torch.Tensor:
    """y (N, 224, 224) -> DCT coefficients (N, 28, 28, 8, 8)."""
    n, h, w = y.shape
    if h != GRID * BLOCK or w != GRID * BLOCK:
        raise ValueError(f"expected {GRID * BLOCK} x {GRID * BLOCK} frames, got {h} x {w}")
    b = y.view(n, GRID, BLOCK, GRID, BLOCK).permute(0, 1, 3, 2, 4)
    d = dct_matrix(dtype=y.dtype).to(y.device)
    return d @ b @ d.T


def inverse_block_dct(c: torch.Tensor) -> torch.Tensor:
    """(N, 28, 28, 8, 8) -> (N, 224, 224); inverse of block_dct (tests)."""
    d = dct_matrix(dtype=c.dtype).to(c.device)
    b = d.T @ c @ d
    n = c.shape[0]
    return b.permute(0, 1, 3, 2, 4).reshape(n, GRID * BLOCK, GRID * BLOCK)


@torch.no_grad()
def dct_tokens(frames: torch.Tensor, shift: int = 0) -> torch.Tensor:
    """frames (B, T, 3, 224, 224) RGB 0..255 -> (B, T, 49, 126) float32."""
    b, t = frames.shape[:2]
    y = luma(frames.flatten(0, 1))
    if shift:
        y = torch.roll(y, shifts=(shift, shift), dims=(1, 2))
    c = block_dct(y).flatten(-2)[..., 1:]  # (N, 28, 28, 63), DC dropped
    c = torch.log(c.abs() + EPS)
    c = c.view(-1, GRID // CELL, CELL, GRID // CELL, CELL, N_AC).permute(0, 1, 3, 2, 4, 5)
    c = c.reshape(-1, (GRID // CELL) ** 2, CELL * CELL, N_AC)  # (N, 49, 16 blocks, 63)
    feats = torch.cat([c.mean(2), c.std(2, unbiased=False)], dim=-1)
    return feats.view(b, t, (GRID // CELL) ** 2, 2 * N_AC)
