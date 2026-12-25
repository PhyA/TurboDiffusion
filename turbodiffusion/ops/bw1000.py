"""HIP implementation of TurboDiffusion's 128×128 block-scaled W8A8 ops."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _block_quant(
    src, quant, scales, rows, cols: tl.constexpr, col_blocks: tl.constexpr,
    block: tl.constexpr,
):
    row_block, col_block = tl.program_id(0), tl.program_id(1)
    lane = tl.arange(0, block)
    row = row_block * block + lane
    col = col_block * block + lane
    offsets = row[:, None] * cols + col[None, :]
    valid = (row[:, None] < rows) & (col[None, :] < cols)
    x = tl.load(src + offsets, valid, other=0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.max(tl.abs(x), 1), 0), 1.0e-8)
    q = libdevice.rint(x * tl.div_rn(127.0, amax)).to(tl.int8)
    tl.store(quant + offsets, q, valid)
    tl.store(scales + row_block * col_blocks + col_block, amax / 127.0)


@triton.jit
def _block_gemm(
    a, a_scales, b, b_scales, out, rows, cols: tl.constexpr, inner: tl.constexpr,
    k_blocks: tl.constexpr, tile_m: tl.constexpr, tile_n: tl.constexpr,
    tile_k: tl.constexpr, group_rows: tl.constexpr,
):
    # Traverse nearby row tiles together to reuse a weight tile in cache.
    pid = tl.program_id(0)
    m_tiles = tl.cdiv(rows, tile_m)
    n_tiles = tl.cdiv(cols, tile_n)
    group_width = group_rows * n_tiles
    first_m = (pid // group_width) * group_rows
    live_rows = tl.minimum(m_tiles - first_m, group_rows)
    tile_id = pid % group_width
    m = first_m + tile_id % live_rows
    n = tile_id // live_rows
    row = m * tile_m + tl.arange(0, tile_m)
    col = n * tile_n + tl.arange(0, tile_n)
    lane = tl.arange(0, tile_k)
    acc = tl.zeros((tile_m, tile_n), tl.float32)
    for i in range(k_blocks):
        k = i * tile_k + lane
        lhs = tl.load(a + row[:, None] * inner + k[None, :],
                      (row[:, None] < rows) & (k[None, :] < inner), other=0)
        rhs = tl.load(b + col[None, :] * inner + k[:, None],
                      (col[None, :] < cols) & (k[:, None] < inner), other=0)
        sa = tl.load(a_scales + (m * tile_m // 128) * k_blocks + i)
        sb = tl.load(b_scales + (n * tile_n // 128) * k_blocks + i)
        part = tl.dot(lhs, rhs, out_dtype=tl.int32)
        acc = tl.fma(part.to(tl.float32), sa * sb, acc)
    tl.store(out + row[:, None] * cols + col[None, :], acc,
             (row[:, None] < rows) & (col[None, :] < cols))


def quant_cuda(x, output=None, scale=None):
    if x.ndim != 2 or x.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("W8A8 quantization expects a BF16 or FP16 matrix")
    x = x.contiguous()
    m, k = x.shape
    grid = (triton.cdiv(m, 128), triton.cdiv(k, 128))
    if output is None:
        output = torch.empty_like(x, dtype=torch.int8)
    if scale is None:
        scale = torch.empty(grid, device=x.device, dtype=torch.float32)
    if m and k:
        _block_quant[grid](x, output, scale, m, k, grid[1], 128, num_warps=4)
    return output, scale


def gemm_cuda(a, a_scale, b, b_scale, output):
    m, k = a.shape
    n, _ = b.shape
    if not (m and n and k):
        output.zero_()
        return
    # The eight-wave tile sustains higher MMAC throughput on the large H3
    # projections. Smaller matrices retain the higher grid count of 64×64.
    tile, warps = (128, 8) if m >= 2048 and n >= 4096 and n % 128 == k % 128 == 0 else (64, 4)
    grid = (triton.cdiv(m, tile) * triton.cdiv(n, tile),)
    _block_gemm[grid](
        a, a_scale, b, b_scale, output, m, n, k, triton.cdiv(k, 128),
        tile, tile, 128, 8, num_warps=warps, num_stages=2,
        matrix_instr_nonkdim=16, kpack=2,
    )
