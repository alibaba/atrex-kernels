"""Native paged FP8 prefill with Direct-K layout conversion and bounded scratch."""

import os
from functools import lru_cache

import torch

from atrex.core.compile_cu import cuda_kernel


@cuda_kernel(
    sources=(
        "ppu/flash_attn/zwm890p/prefill.cu",
        "ppu/flash_attn/zwm890p/prefill_general.cu",
    ),
    include_dirs=("ppu/flash_attn/zwm890p/include",),
    module_name="atrex_ppu_flash_attn_prepared",
    function_name="attn",
)
def _launch(*args):
    """Bound to the native entry on first call."""


@lru_cache(maxsize=None)
def _extension(device):
    return _launch.build(device)


# Reusable V-prep budget for Direct-K (2 GiB default; K uses 0 B via AIU direct
# paging, so 2 GiB covers B=32x128K / B=64x64K at Hkv=2 or B=64x128K at Hkv=1
# in a single global-LPT pass while preventing multi-tens-of-GiB spikes).
_PREP_WORKSPACE_BYTES = int(os.environ.get("ATREX_PPU_PREFILL_WORKSPACE_BYTES", 2 * 1024**3))


def _default_splits(tokens, requests, max_seqlen_q, max_seqlen_k, *, query_heads=0, kv_heads=0, page_size=0):
    """Select a launch policy from graph-static shape bounds."""
    prefix = max_seqlen_k - max_seqlen_q
    if requests == 1 and (query_heads, kv_heads) == (32, 2) and page_size >= 0:
        if 32 <= max_seqlen_q <= 256:
            return 2 if prefix <= 32 * 1024 else 12
        if 256 < max_seqlen_q <= 512:
            return 3
    if (requests == 1 and (query_heads, kv_heads) == (6, 1)
            and 32 <= max_seqlen_q <= 512 and tokens == max_seqlen_q
            and prefix >= 16 * 1024):
        if max_seqlen_q == 512 and prefix <= 32 * 1024:
            return 3
        ctas = (tokens * query_heads + 127) // 128
        return min(12, (78 + ctas - 1) // ctas)
    if (requests == 8 and (query_heads, kv_heads) == (6, 1)
            and tokens == requests * max_seqlen_q):
        if max_seqlen_q == 512 and prefix >= 64 * 1024:
            return 2
        if 64 <= max_seqlen_q <= 128 and prefix >= 16 * 1024:
            return 2 if max_seqlen_q == 64 else 3
    if (query_heads > 0 and kv_heads > 0 and 32 <= max_seqlen_q <= 512
            and prefix >= 16 * 1024
            and (max_seqlen_q <= 256 or tokens == requests * max_seqlen_q)
            and (query_heads, kv_heads) != (8, 1)):
        uniform_q = tokens == requests * max_seqlen_q
        if (query_heads, kv_heads) == (6, 1):
            ctas = (tokens * 6 + 127) // 128 + (0 if uniform_q or requests <= 1 else requests)
            wave = 78
        else:
            ratio = query_heads // kv_heads
            hg = 4 if ratio % 4 == 0 else (6 if ratio % 6 == 0 else 2)
            q_blks = (tokens + 31) // 32 + (0 if uniform_q or requests <= 1 else requests)
            ctas = q_blks * (query_heads // hg)
            wave = 39 if hg > 4 else 78
        if ctas < 2 * wave:
            target = 3 * wave if (prefix > 32 * 1024 and ctas <= wave) else 2 * wave
            return min(12, max(2, (target + ctas - 1) // ctas))
    if requests == 1 or max_seqlen_q > 16:
        return 1
    query_blocks = (tokens + 31) // 32 + requests
    waves = (156 + query_blocks // 2) // query_blocks
    splits = min(waves, 8) if waves >= 4 else 1
    return max(splits, min((max_seqlen_k + 16383) // 16384, 8))


def _page_view(tensor):
    """Original zero-copy view of interleaved blocks as 64-token pages."""
    num_blocks, block_size, num_heads, head_dim = map(int, tensor.shape)
    block_elements = block_size * num_heads * head_dim
    interleave = tensor.stride(0) // block_elements
    subpages = block_size // 64
    virtual_stride = interleave * subpages
    if virtual_stride == 1 or num_blocks == 0:
        return tensor, virtual_stride, subpages
    page_elements = 64 * num_heads * head_dim
    view = torch.as_strided(
        tensor,
        (virtual_stride * (num_blocks - 1) + subpages, 64, num_heads, head_dim),
        (page_elements, num_heads * head_dim, head_dim, 1),
        tensor.storage_offset(),
    )
    return view, virtual_stride, subpages


def _remap_block_table(table, virtual_stride, subpages):
    """Adapt only an internal table; never mutate caller block_table."""
    if virtual_stride == 1:
        return table
    remapped = torch.empty(
        (table.shape[0], table.shape[1] * subpages),
        dtype=torch.int32, device=table.device,
    )
    expanded = remapped.view(*table.shape, subpages)
    expanded.copy_(table.unsqueeze(-1)).mul_(virtual_stride)
    if subpages > 1:
        expanded.add_(torch.arange(subpages, dtype=torch.int32, device=table.device))
    return remapped


def _fill_descales(descales, sources):
    if descales.numel():
        for index, scale in enumerate(sources):
            if scale is None:
                descales[index].fill_(1.0)
            else:
                descales[index].copy_(scale)


def forward(
    *, q, k, v, cu_seqlens_q, cu_seqlens_k, seqused_k,
    max_seqlen_q, max_seqlen_k, page_table, softmax_scale, causal,
    softcap, window_size_left, window_size_right, learnable_sink,
    out, return_lse, q_descale, k_descale, v_descale, num_splits,
):
    if q.dtype != torch.float8_e4m3fn or k.dtype != q.dtype or v.dtype != q.dtype:
        raise NotImplementedError("PPU native attention requires FP8 E4M3 Q/K/V")
    from .launch import _normalized_call
    from .prefill_contract import validate

    validate(_normalized_call(locals()))
    if cu_seqlens_k is not None:
        raise NotImplementedError("PPU attention requires paged KV and seqused_k")
    requests = cu_seqlens_q.numel() - 1
    if cu_seqlens_q.ndim != 1 or requests < 0:
        raise ValueError("Invalid cu_seqlens_q")
    if page_table.ndim != 2:
        raise ValueError("Sequence metadata batch dimensions must match")
    for tensor in (cu_seqlens_q, seqused_k, page_table):
        if tensor.dtype != torch.int32 or tensor.device != q.device or tensor.stride(-1) != 1:
            raise ValueError("Sequence metadata must be device int32 with contiguous rows")
    if not cu_seqlens_q.is_contiguous() or not seqused_k.is_contiguous():
        raise ValueError("Sequence lengths must be contiguous")
    if max_seqlen_k < 0:
        raise ValueError("Page table does not cover max_seqlen_k")
    if max_seqlen_q < 0:
        raise ValueError("max_seqlen_q must be nonnegative")
    if out is None:
        out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    elif out.shape != q.shape or out.dtype != torch.bfloat16 or out.device != q.device or not out.is_contiguous():
        raise ValueError("out must be contiguous BF16 with Q's shape and device")
    if q.shape[0] == 0:
        return out, None
    if requests == 0:
        raise ValueError("Nonempty Q requires sequence metadata")
    if max_seqlen_k == 0:
        out.zero_()
        return out, None

    scale_value = 0.0625 if softmax_scale is None else float(softmax_scale)
    if (num_splits == 0 and max_seqlen_q == 16 and q.shape[0] == 16 * requests
            and 1 <= requests <= 128 and q.shape[1] == 32 and k.shape[1:3] == (64, 2)
            and max_seqlen_k >= 16 * 1024 and scale_value == 0.0625
            and q.data_ptr() % 16 == 0 and out.data_ptr() % 16 == 0
            and q_descale is None and k_descale is None and v_descale is None):
        from .decode_runtime import _forward_validated

        if requests == 1:
            splits = 19
        elif requests == 8:
            splits = 2 if max_seqlen_k <= 32 * 1024 + 16 else 12
        elif requests in (64, 128):
            splits = 1 if max_seqlen_k <= 32 * 1024 + 16 else 3
        elif max_seqlen_k <= 32 * 1024 + 16:
            splits = min(19, max(1, 38 // (requests * 2)))
        else:
            splits = min(19, max(3, 192 // (requests * 2)))
        if splits == 1:
            out.zero_()
        out = _forward_validated(
            q, k, v, cu_seqlens_q, seqused_k, max_seqlen_q, max_seqlen_k,
            page_table, 0.0625, out, q_descale, k_descale, v_descale, splits,
        )
        return out, None

    automatic_splits = num_splits == 0
    if automatic_splits:
        num_splits = _default_splits(
            q.shape[0], requests, max_seqlen_q, max_seqlen_k,
            query_heads=q.shape[1], kv_heads=k.shape[2], page_size=k.shape[1],
        )
    extension = _extension(q.device)
    max_pages = (max_seqlen_k + 63) // 64
    kv_heads = k.shape[2]
    scales = (q_descale, k_descale, v_descale)
    scaled = any(scale is not None for scale in scales)
    descale_shape = (3, requests, kv_heads) if scaled else (0,)
    heads = (q.shape[1], kv_heads)
    row_blocks = (q.shape[0] * 6 + 127) // 128 if heads == (6, 1) else (q.shape[0] + 31) // 32
    query_blocks = row_blocks if requests == 1 else (row_blocks + requests)
    prefix = max_seqlen_k - max_seqlen_q
    single_auto = automatic_splits and requests == 1 and q.shape[0] == max_seqlen_q
    aligned_128 = (k.data_ptr() | v.data_ptr()) % 128 == 0
    unit_scale_fast = (
        heads in ((8, 1), (32, 2)) and not scaled and scale_value == 0.0625
    )
    direct_q128 = 32 <= max_seqlen_q <= 256 and (
        (heads == (32, 2) and (1 <= requests <= 128 or single_auto))
        or (heads == (8, 1) and (requests == 8 or (single_auto and prefix >= 64 * 1024)))
        or (heads == (8, 1) and automatic_splits and prefix >= 16 * 1024)
    )
    direct_q512 = 256 < max_seqlen_q <= 2048 and (
        (heads == (32, 2) and (requests <= 16 or single_auto))
        or (heads == (8, 1) and prefix >= 16 * 1024 and (requests <= 16 or single_auto)
            and (max_seqlen_q > 512 or prefix >= 64 * 1024))
    )
    fast_chunked = (
        (direct_q128 or direct_q512) and aligned_128
        and max_seqlen_k >= 16 * 1024 and (num_splits == 1 or single_auto or automatic_splits)
    )
    if fast_chunked and heads == (8, 1) and automatic_splits:
        if single_auto:
            num_splits = 10 if 32 <= max_seqlen_q <= 256 else (3 if max_seqlen_q <= 512 else 1)
        elif (32 <= max_seqlen_q <= 256 and requests == 8
              and q.shape[0] == max_seqlen_q * requests and prefix >= 64 * 1024):
            num_splits = 6
        elif 32 <= max_seqlen_q <= 256 and prefix >= 16 * 1024:
            uniform_q = q.shape[0] == max_seqlen_q * requests
            q_blks = (q.shape[0] + 31) // 32 + (0 if uniform_q or requests <= 1 else requests)
            ctas = q_blks * 2
            if ctas < 156:
                target = 234 if (prefix > 32 * 1024 and ctas <= 78) else 156
                num_splits = min(10, max(2, (target + ctas - 1) // ctas))
    num_splits = min(num_splits, max(1, max_pages))

    air_b16_split = (
        requests == 16 and max_seqlen_q == 128 and prefix >= 16 * 1024
        and out.data_ptr() % 16 == 0
    )
    air_short_paged = (
        automatic_splits and heads == (6, 1) and k.shape[1] == 64
        and q.shape[0] == requests * max_seqlen_q
        and (air_b16_split or (requests == 8 and 64 <= max_seqlen_q <= 128 and prefix >= 16 * 1024))
        and aligned_128
    )
    compact_air = air_short_paged and requests == 8 and 64 < max_seqlen_q <= 96
    if compact_air:
        num_splits = 2
    elif air_short_paged and air_b16_split:
        num_splits = 3

    partial = torch.empty(
        num_splits * q.shape[0] * q.shape[1] * 272 if num_splits > 1 else 0,
        dtype=torch.float32, device=q.device,
    )
    descales = torch.empty(descale_shape, dtype=torch.float32, device=q.device)
    _fill_descales(descales, scales)
    if num_splits == 1:
        out.zero_()

    if air_short_paged:
        extension.attn_air_direct_kv(
            q, k, v, page_table, cu_seqlens_q, seqused_k, out,
            partial, num_splits, descales, scale_value, compact_air,
        )
        if num_splits > 1:
            extension.combine(partial, out, num_splits, cu_seqlens_q)
        return out, None

    key_view, virtual_stride, subpages = _page_view(k)
    value_view = _page_view(v)[0]
    req_v_bytes = kv_heads * max_pages * 16384
    packed_pages = requests * kv_heads * max_pages
    packed_bytes = requests * req_v_bytes

    # Number of CTAs reusing each 64-token V page per request: when <= 8 on
    # high-batch calls, skipping V-prep (0 B Direct-KV) beats V-prep on both
    # latency and memory; when > 8 (e.g. long Q or GQA>=16 with Q>=128),
    # transposed V amortizes across 16..1600+ CTAs and reaches 44-50% MFU.
    if heads == (6, 1):
        v_cta_reuse = (max_seqlen_q * 6 + 127) // 128
    else:
        ratio = q.shape[1] // kv_heads
        hg = 4 if ratio % 4 == 0 else (6 if ratio % 6 == 0 else 2)
        v_cta_reuse = ((max_seqlen_q + 31) // 32) * (ratio // hg)

    low_reuse_high_batch = (
        automatic_splits and requests >= 16 and v_cta_reuse <= (4 if unit_scale_fast else 8)
        and max_seqlen_k >= 16 * 1024 and q.shape[0] <= requests * max_seqlen_q
    )
    single_req_exceeds_budget = req_v_bytes > _PREP_WORKSPACE_BYTES

    if aligned_128 and (low_reuse_high_batch or single_req_exceeds_budget):
        full_blocks = row_blocks + requests
        extension.attn_direct_kv(
            q, k, v, page_table, cu_seqlens_q, seqused_k, out,
            partial, full_blocks, num_splits, kv_heads, descales, scale_value,
        )
        if num_splits > 1:
            extension.combine(partial, out, num_splits, cu_seqlens_q)
        return out, None

    remapped_table = _remap_block_table(page_table, virtual_stride, subpages)

    # High-reuse batches exceeding _PREP_WORKSPACE_BYTES reuse a single bounded
    # packed_v buffer across zero-copy request slices (no host planner/DP needed).
    if aligned_128 and packed_bytes > _PREP_WORKSPACE_BYTES and requests > 1:
        step = max(1, _PREP_WORKSPACE_BYTES // req_v_bytes)
        packed_v = torch.empty(step * req_v_bytes, dtype=torch.uint8, device=q.device)
        if packed_v.data_ptr() % 128 == 0:
            for r0 in range(0, requests, step):
                r1 = min(requests, r0 + step)
                cnt = r1 - r0
                sub_v = packed_v[: cnt * req_v_bytes]
                sub_table = remapped_table[r0:r1]
                sub_cu = cu_seqlens_q[r0 : r1 + 1]
                sub_seq = seqused_k[r0:r1]
                if heads == (6, 1):
                    sub_blocks = max(1, min((q.shape[0] * 6 + 127) // 128 + cnt,
                                            cnt * ((max_seqlen_q * 6 + 127) // 128)))
                else:
                    sub_blocks = max(1, min((q.shape[0] + 31) // 32 + cnt,
                                            cnt * ((max_seqlen_q + 31) // 32)))
                extension.prep_v_direct_k(value_view, sub_table, sub_seq, sub_v, max_pages)
                if unit_scale_fast:
                    extension.attn_direct_k(
                        q, key_view, sub_v, sub_table, sub_cu, sub_seq,
                        out, partial, max_pages, sub_blocks, num_splits,
                    )
                else:
                    sub_desc = descales[:, r0:r1].contiguous() if scaled else descales
                    extension.attn_general_direct_k(
                        q, key_view, sub_v, sub_table, sub_cu, sub_seq,
                        out, partial, max_pages, sub_blocks, num_splits,
                        kv_heads, sub_desc, scale_value,
                    )
            if num_splits > 1:
                extension.combine(partial, out, num_splits, cu_seqlens_q)
            return out, None

    full_q_tiles = max_seqlen_q % 32 == 0 and q.shape[0] == max_seqlen_q * requests and (
        (fast_chunked and unit_scale_fast and k.shape[1] == 64)
        or (heads == (32, 2) and max_seqlen_q == 512 and not scaled and scale_value == 0.0625)
    )
    if full_q_tiles:
        query_blocks = q.shape[0] // 32

    packed_v = torch.empty(packed_bytes, dtype=torch.uint8, device=q.device)
    if aligned_128 and packed_v.data_ptr() % 128 == 0:
        extension.prep_v_direct_k(value_view, remapped_table, seqused_k, packed_v, max_pages)
        if unit_scale_fast:
            extension.attn_direct_k(
                q, key_view, packed_v, remapped_table, cu_seqlens_q, seqused_k,
                out, partial, max_pages, query_blocks, num_splits,
            )
        else:
            extension.attn_general_direct_k(
                q, key_view, packed_v, remapped_table, cu_seqlens_q, seqused_k,
                out, partial, max_pages, query_blocks, num_splits,
                kv_heads, descales, scale_value,
            )
    else:
        packed_k = torch.empty_like(packed_v)
        k_scale = torch.empty(packed_pages, dtype=torch.float32, device=q.device)
        v_amax = torch.empty(requests * kv_heads * 256, dtype=torch.float32, device=q.device)
        extension.prep_kv(
            key_view, value_view, remapped_table, seqused_k,
            packed_k, packed_v, k_scale, v_amax, max_pages,
        )
        extension.attn(
            q, packed_k, packed_v, k_scale, v_amax, cu_seqlens_q, seqused_k,
            out, partial, max_pages, query_blocks, num_splits,
            kv_heads, descales, scale_value,
        )

    if num_splits > 1:
        extension.combine(partial, out, num_splits, cu_seqlens_q)
    return out, None
