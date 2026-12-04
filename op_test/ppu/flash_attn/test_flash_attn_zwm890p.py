"""Shared ZW-M890P prefill and direct-paged FP8 decode contracts."""

import pytest
import torch
from functools import partial

from op_test.utils.flash_attn_contract import build_case, reference, profile_case
from op_test.utils.flash_attn_contract import check_eager_scratch_reuse


@pytest.fixture(scope="module", autouse=True)
def require_target():
    from atrex.utils.device_target import detect_device_target

    target = detect_device_target()
    assert target.family == "alibaba_ppu"
    assert target.arch == "zwm890p"


def _case(page_size, q_lens, kv_lens, *, contiguous=False):
    case = build_case(page_size, q_lens, kv_lens)
    for name in ("q_descale", "k_descale", "v_descale"):
        case[name] = None
    if contiguous:
        case["k"] = case["k"].contiguous()
        case["v"] = case["v"].contiguous()
    return case


def test_public_eligibility_and_fail_fast():
    from atrex import can_use_flash_attn_varlen_func, flash_attn_varlen_func
    from atrex.src.ppu.flash_attn.zwm890p import decode_runtime, launch

    case = _case(64, [65, 3], [257, 513])
    for version in (2, 3):
        assert can_use_flash_attn_varlen_func(**dict(case, fa_version=version))
    for update, match in (
        ({"fa_version": 4}, "fa_version"),
        ({"causal": False}, "causal"),
    ):
        kwargs = dict(case, **update)
        assert not can_use_flash_attn_varlen_func(**kwargs)
        with pytest.raises((NotImplementedError, ValueError), match=match):
            flash_attn_varlen_func(**kwargs)
    short_case = _case(64, [1, 3], [257, 513])
    null_seq = dict(short_case, seqused_k=None)
    assert not can_use_flash_attn_varlen_func(**null_seq)
    with pytest.raises(ValueError):
        flash_attn_varlen_func(**null_seq)
    norm_null = launch._normalized_call(dict(
        null_seq, causal=True, window_size=(-1, -1), softcap=0.0,
        logits_soft_cap=None, s_aux=None, return_softmax_lse=False,
        softmax_scale=None, out=None, num_splits=0, fa_version=3,
    ))
    with pytest.raises(ValueError, match="metadata"):
        decode_runtime.validate(norm_null, common_validated=True)
    for bad_out in (
        torch.empty_like(case["q"]),
        torch.empty(
            (case["q"].shape[0] + 1, *case["q"].shape[1:]),
            dtype=torch.bfloat16,
            device="cuda",
        ),
        torch.empty(case["q"].shape, dtype=torch.bfloat16),
    ):
        kwargs = dict(case, out=bad_out)
        assert not can_use_flash_attn_varlen_func(**kwargs)
        with pytest.raises(ValueError, match="out"):
            flash_attn_varlen_func(**kwargs)


@pytest.mark.parametrize("name,dtype", [("q", torch.float8_e4m3fn), ("out", torch.bfloat16)])
def test_prefill_rejects_unaligned_contiguous_views(name, dtype):
    from atrex import can_use_flash_attn_varlen_func, flash_attn_varlen_func

    case = _case(64, [65, 3], [257, 513])
    q = case["q"]
    view = torch.empty(q.numel() + 1, dtype=dtype, device=q.device)[1:].view(q.shape)
    assert view.is_contiguous()
    case[name] = view
    assert not can_use_flash_attn_varlen_func(**case)
    with pytest.raises(ValueError, match=f"(?i)aligned {name} pointer"):
        flash_attn_varlen_func(**case)


def _check(case, splits=0, graph=False):
    from atrex import flash_attn_varlen_func

    out = torch.empty_like(case["q"], dtype=torch.bfloat16)
    kwargs = dict(case, out=out, num_splits=splits)
    # Check that internal page remapping and packing never mutate framework inputs.
    saved = {name: case[name].clone() for name in
             ("k", "v", "block_table", "cu_seqlens_q", "seqused_k")}
    actual = flash_attn_varlen_func(**kwargs)
    assert actual.data_ptr() == out.data_ptr()
    expected, _ = reference(case)
    assert torch.isfinite(expected).all()
    torch.testing.assert_close(actual.float(), expected, atol=.03, rtol=.05)
    for name, tensor in saved.items():
        assert torch.equal(case[name].view(torch.uint8), tensor.view(torch.uint8)), name
    if graph:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                flash_attn_varlen_func(**kwargs)
        torch.cuda.current_stream().wait_stream(stream)
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            graph_out = flash_attn_varlen_func(**kwargs)
        qlens = case["cu_seqlens_q"][1:] - case["cu_seqlens_q"][:-1]
        case["seqused_k"].copy_(torch.maximum(case["seqused_k"] - 1, qlens))
        captured.replay()
        torch.cuda.synchronize()
        expected, _ = reference(case)
        torch.testing.assert_close(graph_out.float(), expected, atol=.03, rtol=.05)


@pytest.mark.parametrize("page_size", [64, 128, 256])
@pytest.mark.parametrize("contiguous", [False, True])
@pytest.mark.parametrize("splits", [0, 1, 2, 4])
@pytest.mark.parametrize("q_lens,kv_lens", [
    ([1, 1], [127, 513]),
    ([4, 2], [128, 511]),
    ([65, 3], [257, 513]),
])
def test_original_prep_kv_contract(page_size, contiguous, splits, q_lens, kv_lens):
    case = _case(page_size, q_lens, kv_lens, contiguous=contiguous)
    case["fa_version"] = 2
    _check(case, splits=splits)


@pytest.mark.parametrize("length", [63, 64, 65, 127, 128, 129, 255, 256, 257])
@pytest.mark.parametrize("page_size", [64, 256])
@pytest.mark.parametrize("heads", [(8, 1), (32, 2)])
@pytest.mark.parametrize("splits", [1, 4])
def test_prep_kv_masks_nan_v_padding(length, page_size, heads, splits):
    case = build_case(page_size, [17, 18], [length, length + 2],
                      hq=heads[0], hkv=heads[1])
    for request, kv_len in enumerate((length, length + 2)):
        tail = kv_len % page_size
        if tail:
            page = int(case["block_table"][request, kv_len // page_size])
            case["v"][page, tail:].view(torch.uint8).fill_(0x7f)
    _check(case, splits=splits)


def _prep_layout_indices():
    token = torch.arange(64, dtype=torch.int64)[:, None]
    channel = torch.arange(256, dtype=torch.int64)[None, :]
    group = 2 * ((token & 15) >> 2) + (token & 1)
    local_key = 72 * group + 2 * ((channel & 31) >> 3) + ((channel >> 1) & 1)
    local_key += torch.where((channel & 4) != 0,
                             torch.where((group & 1) != 0, -8, 8), 0)
    local_key += ((token >> 1) & 1) * 512
    key_index = (2 * (token >> 5) + (channel >> 7)) * 2048
    key_index += ((token >> 4) & 1) * 1024
    key_index += local_key ^ (((channel >> 5) & 3) * 16)
    key_index = key_index * 2 + (channel & 1)
    slot = 32 * (token >> 5) + 8 * ((token >> 2) & 3) + 4 * ((token >> 4) & 1) + (token & 3)
    group = 2 * ((channel & 15) >> 2) + (channel & 1)
    local_value = 32 * group + 8 * (group >> 1) + 2 * ((slot & 31) >> 3) + ((slot >> 1) & 1)
    local_value += torch.where((slot & 4) != 0,
                               torch.where(((group >> 1) & 1) != 0, -8, 8), 0)
    local_value += ((channel >> 1) & 1) * 512
    value_index = ((channel >> 4) >> 1) * 1024 + ((channel >> 4) & 1) * 256
    value_index = (value_index + (local_value ^ ((slot >> 5) * 16))) * 2 + (slot & 1)
    return key_index.flatten(), value_index.flatten()


@pytest.mark.parametrize("kv_heads", [1, 2, 3])
@pytest.mark.parametrize("page_size", [64, 128, 256])
def test_prep_kv_bit_exact_and_graph_lengths(kv_heads, page_size):
    from atrex.src.ppu.flash_attn.zwm890p import prefill_runtime as runtime

    lengths = [0, 63, 65, 129, 511]
    case = build_case(page_size, [1] * len(lengths), lengths, hq=kv_heads * 8, hkv=kv_heads)
    shape = case["k"].shape
    bits = torch.arange(case["k"].numel(), dtype=torch.int64).reshape(shape)
    key_bits = ((bits * 13 + (bits // 256) * 17) & 255).to(torch.uint8)
    value_bits = ((bits * 29 + (bits // 256) * 31) & 255).to(torch.uint8)
    table = case["block_table"].cpu()
    for request, length in enumerate(lengths):
        if length % page_size:
            physical = int(table[request, length // page_size])
            value_bits[physical, length % page_size:].fill_(0x7f)
    case["k"].view(torch.uint8).copy_(key_bits.to("cuda"))
    case["v"].view(torch.uint8).copy_(value_bits.to("cuda"))
    subpages = page_size // 64
    max_pages = 8
    packed_key = torch.full((len(lengths) * kv_heads * max_pages * 16384,), 0xa5,
                            dtype=torch.uint8, device="cuda")
    packed_value = torch.full_like(packed_key, 0xa5)
    key_scale = torch.empty(len(lengths) * kv_heads * max_pages, device="cuda")
    value_max = torch.empty(len(lengths) * kv_heads * 256, device="cuda")
    native = runtime._launch.build(case["q"].device)
    invoke = partial(native.prep_kv, case["k"], case["v"], case["block_table"], case["seqused_k"],
                     packed_key, packed_value, key_scale, value_max, max_pages)
    invoke()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        invoke()
    key_index, value_index = _prep_layout_indices()
    assert torch.equal(key_index.sort().values, torch.arange(16384))
    assert torch.equal(value_index.sort().values, torch.arange(16384))
    for current in (lengths, [0, 64, 128, 130, 512]):
        case["seqused_k"].copy_(torch.tensor(current, dtype=torch.int32, device="cuda"))
        packed_key.fill_(0xa5)
        packed_value.fill_(0xa5)
        graph.replay()
        expected_key = torch.full((len(lengths), kv_heads, max_pages, 16384), 0xa5, dtype=torch.uint8)
        expected_value = torch.full_like(expected_key, 0xa5)
        for request, length in enumerate(current):
            for page in range((length + 63) // 64):
                physical = int(table[request, page // subpages])
                start = (page % subpages) * 64
                for head in range(kv_heads):
                    key_page = key_bits[physical, start:start + 64, head]
                    value_page = value_bits[physical, start:start + 64, head].clone()
                    value_page[max(0, length - page * 64):].zero_()
                    expected_key[request, head, page].index_copy_(0, key_index, key_page.flatten())
                    expected_value[request, head, page].index_copy_(0, value_index, value_page.flatten())
        assert torch.equal(packed_key.cpu(), expected_key.flatten())
        assert torch.equal(packed_value.cpu(), expected_value.flatten())
    assert torch.equal(case["k"].view(torch.uint8).cpu(), key_bits)
    assert torch.equal(case["v"].view(torch.uint8).cpu(), value_bits)


@pytest.mark.parametrize("page_size", [64, 128])
@pytest.mark.parametrize("splits", [1, 4])
def test_graph_replay(page_size, splits):
    _check(_case(page_size, [65, 3], [257, 513]), splits=splits, graph=True)


def test_real_kernel_events():
    # No table remapping is necessary for this layout, making every custom
    # kernel directly attributable. Interleaved remapping is covered above.
    names = profile_case(_case(64, [65, 3], [257, 513], contiguous=True))
    assert any("atrex_ppu_prep_raw" in name for name in names)
    assert any("atrex_ppu_attn" in name for name in names)
    assert not any("atrex_ppu_attn_general" in name for name in names)


def test_prefill_native_translation_units():
    from atrex.core.compile_cu import _atrex_source_root
    from atrex.src.ppu.flash_attn.zwm890p import prefill_runtime as runtime

    root = _atrex_source_root() / "ppu/flash_attn/zwm890p"
    source = (root / "prefill.cu").read_text()
    assert "void atrex_ppu_attn(" in source
    assert "void atrex_ppu_attn_general(" not in source
    general = (root / "prefill_general.cu").read_text()
    assert "void atrex_ppu_attn_general(" in general
    assert "void atrex_ppu_attn(" not in general
    assert "bool GENERAL" not in source
    assert runtime._launch.jit_spec.sources == (
        "ppu/flash_attn/zwm890p/prefill.cu",
        "ppu/flash_attn/zwm890p/prefill_general.cu",
    )
    assert runtime._launch.jit_spec.include_dirs == ("ppu/flash_attn/zwm890p/include",)


@pytest.mark.parametrize("heads,scaled,splits", [
    ((6, 1), False, 1), ((6, 1), True, 4),
    ((8, 1), False, 1), ((8, 1), False, 4),
    ((24, 2), True, 1), ((32, 2), True, 4),
    ((12, 2), True, 2), ((10, 1), True, 1),
])
def test_prefill_above_workspace_budget_uses_zero_workspace_direct_kv(heads, scaled, splits, monkeypatch):
    from types import SimpleNamespace
    from atrex import flash_attn_varlen_func
    from atrex.src.ppu.flash_attn.zwm890p import prefill_runtime as runtime

    # Force zero-workspace Direct-KV: empty requests, global Q offsets, descales,
    # multi-subpage blocks and split outputs must stay exact across graph replay.
    case = build_case(256, [17, 0, 65, 2, 129], [257, 0, 513, 65, 513],
                      hq=heads[0], hkv=heads[1])
    for request, kv_len in enumerate(case["seqused_k"].tolist()):
        valid_limit = max(kv_len, 129 if request == 3 else kv_len)
        if valid_limit % 256:
            page = int(case["block_table"][request, valid_limit // 256])
            case["v"][page, valid_limit % 256:].view(torch.uint8).fill_(0x7f)
    if not scaled:
        for name in ("q_descale", "k_descale", "v_descale"):
            case[name] = None
    monkeypatch.setattr(runtime, "_PREP_WORKSPACE_BYTES", 1024)
    extension = runtime._extension(case["q"].device)
    calls = []

    def unexpected(*_args):
        raise AssertionError("Zero-workspace Direct-KV must not invoke prep kernels")

    def attn_direct_kv(*args):
        calls.append(args[9])
        return extension.attn_direct_kv(*args)

    monkeypatch.setattr(runtime, "_extension", lambda _device: SimpleNamespace(
        prep_kv=unexpected,
        prep_v_direct_k=unexpected,
        attn_direct_kv=attn_direct_kv,
        combine=extension.combine,
        combine_accum=extension.combine_accum,
    ))
    _check(case, splits=splits)
    assert calls == [splits]

    monkeypatch.setattr(runtime, "_extension", lambda _device, ext=extension: ext)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_out = flash_attn_varlen_func(**case, num_splits=splits)
    # Keep total Q fixed while moving tokens across requests on device.
    case["cu_seqlens_q"].copy_(torch.tensor([0, 0, 0, 100, 213, 213],
                                            dtype=torch.int32, device="cuda"))
    case["seqused_k"][3] = 129
    case["block_table"][2, :2].copy_(case["block_table"][2, :2].flip(0))
    if scaled:
        case["v_descale"].mul_(.5)
    graph.replay()
    expected, _ = reference(case)
    torch.testing.assert_close(graph_out.float(), expected, atol=.03, rtol=.05)
    if heads == (6, 1) and not scaled and splits == 1:
        names = profile_case(case)
        assert any("atrex_ppu_attn_general" in name for name in names)
        assert not any("atrex_ppu_prep_raw" in name for name in names)


@pytest.mark.parametrize("heads,page_size,scaled", [
    ((6, 1), 64, False), ((6, 1), 256, True),
    ((24, 2), 64, True), ((24, 2), 256, False),
    ((8, 1), 256, False), ((8, 1), 256, True),
    ((32, 2), 256, False), ((32, 2), 128, True),
])
def test_prefill_universal_direct_key_all_heads_pages_and_descales(heads, page_size, scaled, monkeypatch):
    from types import SimpleNamespace
    from atrex.src.ppu.flash_attn.zwm890p import prefill_runtime as runtime

    case = build_case(page_size, [65, 17], [513, 259], hq=heads[0], hkv=heads[1])
    if not scaled:
        for name in ("q_descale", "k_descale", "v_descale"):
            case[name] = None
    extension = runtime._extension(case["q"].device)
    calls = []

    def unexpected(*_args):
        raise AssertionError("Aligned inputs within budget must use Direct-K without packed K")

    def prep_v_direct_k(*args):
        calls.append("prep_v")
        return extension.prep_v_direct_k(*args)

    def attn_direct_k(*args):
        calls.append("direct_k")
        return extension.attn_direct_k(*args)

    def attn_general_direct_k(*args):
        calls.append("general_direct_k")
        return extension.attn_general_direct_k(*args)

    monkeypatch.setattr(runtime, "_extension", lambda _device: SimpleNamespace(
        prep_kv=unexpected,
        attn=unexpected,
        prep_v_direct_k=prep_v_direct_k,
        attn_direct_k=attn_direct_k,
        attn_general_direct_k=attn_general_direct_k,
        combine=extension.combine,
    ))
    _check(case, splits=2, graph=True)
    expected_attn = "direct_k" if heads in ((8, 1), (32, 2)) and not scaled else "general_direct_k"
    assert "prep_v" in calls and expected_attn in calls


def test_prefill_unaligned_cache_falls_back_to_prep_kv(monkeypatch):
    from types import SimpleNamespace
    from atrex.src.ppu.flash_attn.zwm890p import prefill_runtime as runtime

    case = _case(64, [65, 17], [257, 513], contiguous=True)
    raw_k = torch.empty(case["k"].numel() + 16, dtype=case["k"].dtype, device="cuda")
    raw_v = torch.empty(case["v"].numel() + 16, dtype=case["v"].dtype, device="cuda")
    case["k"] = raw_k[16:].view(case["k"].shape).copy_(case["k"])
    case["v"] = raw_v[16:].view(case["v"].shape).copy_(case["v"])
    assert case["k"].data_ptr() % 128 == 16
    extension = runtime._extension(case["q"].device)
    calls = []

    def prep_kv(*args):
        calls.append("prep_kv")
        return extension.prep_kv(*args)

    monkeypatch.setattr(runtime, "_extension", lambda _device: SimpleNamespace(
        prep_kv=prep_kv,
        attn=extension.attn,
        combine=extension.combine,
    ))
    _check(case, splits=1)
    assert calls == ["prep_kv"]


def test_eager_scratch_not_retained_per_layer_or_shape():
    from atrex import flash_attn_varlen_func

    # Four live layer KV addresses, alternating two shapes and split modes.
    # No historical outputs are retained beyond these preallocated buffers.
    calls = []
    for _ in range(4):
        layer = []
        for q_lens, kv_lens, splits in (
            ([65, 3], [1025, 513], 1),
            ([4, 2], [513, 257], 4),
        ):
            case = _case(64, q_lens, kv_lens)
            out = torch.empty_like(case["q"], dtype=torch.bfloat16)
            layer.append(partial(flash_attn_varlen_func, **case,
                                 out=out, num_splits=splits))
        calls.append(layer)
    check_eager_scratch_reuse(calls)


@pytest.mark.parametrize("name", ["q_descale", "k_descale", "v_descale"])
def test_nonunit_descale_not_silently_ignored(name):
    from atrex import flash_attn_varlen_func

    case = _case(64, [65, 3], [257, 513])
    case[name] = torch.full((2, 1), .75, dtype=torch.float32, device="cuda")
    actual = flash_attn_varlen_func(**case)
    expected, _ = reference(case)
    torch.testing.assert_close(actual.float(), expected, atol=.03, rtol=.05)


@pytest.mark.parametrize("splits", [1, 4])
def test_unit_descales_and_graph(splits):
    case = _case(64, [65, 3], [257, 513])
    for name in ("q_descale", "k_descale", "v_descale"):
        case[name] = torch.ones((1, 1), dtype=torch.float32, device="cuda").expand(2, 1)
    _check(case, splits=splits, graph=True)


def test_prefill_scale_mutation_read_on_each_call():
    from atrex import flash_attn_varlen_func

    case = _case(64, [65, 3], [257, 513])
    case["q_descale"] = torch.ones((1, 1), dtype=torch.float32, device="cuda").expand(2, 1)
    flash_attn_varlen_func(**case)
    case["q_descale"]._base.fill_(.5)
    actual = flash_attn_varlen_func(**case)
    expected, _ = reference(case)
    torch.testing.assert_close(actual.float(), expected, atol=.03, rtol=.05)


def test_unversioned_inference_scale_is_not_cached():
    from atrex import flash_attn_varlen_func

    with torch.inference_mode():
        case = _case(64, [65, 3], [257, 513])
        case["q_descale"] = torch.ones((2, 1), dtype=torch.float32, device="cuda")
        flash_attn_varlen_func(**case)
        case["q_descale"].fill_(.5)
        actual = flash_attn_varlen_func(**case)
        expected, _ = reference(case)
        torch.testing.assert_close(actual.float(), expected, atol=.03, rtol=.05)


def test_lse_not_fabricated():
    from atrex import flash_attn_varlen_func

    with pytest.raises(NotImplementedError, match="LSE"):
        flash_attn_varlen_func(**_case(64, [4, 2], [257, 513]), return_softmax_lse=True)


@pytest.mark.parametrize("page_size", [16, 32, 48])
def test_unsupported_page_size(page_size):
    from atrex import flash_attn_varlen_func

    with pytest.raises(NotImplementedError, match="multiple of 64"):
        flash_attn_varlen_func(**_case(page_size, [4, 2], [257, 513]))


def test_unsupported_row_stride():
    from atrex import flash_attn_varlen_func

    # 16B-aligned strided KV layouts (e.g. RFC #42082 / padded rows) are supported.
    case = build_case(64, [4, 2], [257, 513], layout="strided")
    case["fa_version"] = 2
    _check(case)

    # Non-16B-aligned KV strides must still fail fast.
    num_blocks, block_size, hkv, head_dim = case["k"].shape
    bad_k = torch.empty((num_blocks, block_size, hkv, head_dim + 8),
                        dtype=case["k"].dtype, device=case["k"].device)
    case["k"] = bad_k[:, :, :, :head_dim]
    with pytest.raises(NotImplementedError, match="16-byte aligned"):
        flash_attn_varlen_func(**case)


@pytest.mark.parametrize("query,hq,hkv,path", [
    (1, 32, 2, "decode"), (4, 32, 2, "decode"),
    (1, 16, 1, "decode"), (4, 64, 4, "decode"),
    (1, 8, 1, "decode"), (2, 8, 1, "decode"), (5, 8, 1, "decode"),
    (2, 32, 2, "decode"), (3, 32, 2, "decode"), (5, 32, 2, "decode"),
    (4, 8, 1, "decode"), (65, 8, 1, "prefill"),
    (6, 32, 2, "prefill"), (256, 32, 2, "prefill"),
    (1, 6, 1, "decode"), (4, 24, 2, "decode"),
    (65, 6, 1, "prefill"), (256, 24, 2, "prefill"),
])
def test_prefill_decode_dispatch(query, hq, hkv, path, monkeypatch):
    from atrex import flash_attn_varlen_func
    from atrex.src.ppu.flash_attn.zwm890p import decode_runtime, prefill_runtime as runtime

    case = build_case(64, [query, query], [1025, 2049], hq=hq, hkv=hkv)
    if path == "prefill":
        for name in ("q_descale", "k_descale", "v_descale"):
            case[name] = None
    calls = []
    out = torch.empty_like(case["q"], dtype=torch.bfloat16)

    def decode(*_args):
        calls.append("decode")
        return out

    def prefill(**kwargs):
        calls.append("prefill")
        return kwargs["out"], None

    monkeypatch.setattr(decode_runtime, "_forward_validated", decode)
    monkeypatch.setattr(runtime, "forward", prefill)
    assert flash_attn_varlen_func(**case, out=out).data_ptr() == out.data_ptr()
    assert calls == [path]


@pytest.mark.parametrize("error", [ValueError("invalid metadata"), RuntimeError("launch failed"),
                                  NotImplementedError("selected kernel failure")])
def test_decode_runtime_errors_do_not_fall_back(error, monkeypatch):
    from atrex import flash_attn_varlen_func
    from atrex.src.ppu.flash_attn.zwm890p import decode_runtime, prefill_runtime as runtime

    case = _case(64, [4, 4], [1025, 2049])
    calls = []

    def decode(*_args):
        raise error

    def prefill(**kwargs):
        calls.append("prefill")
        raise AssertionError("Runtime failures must not use fallback")

    monkeypatch.setattr(decode_runtime, "_forward_validated", decode)
    monkeypatch.setattr(runtime, "forward", prefill)
    with pytest.raises(type(error), match=str(error)):
        flash_attn_varlen_func(**case)
    assert not calls


@pytest.mark.parametrize("query", range(1, 6))
@pytest.mark.parametrize("version", [None, 2, 3])
def test_fa_version_preserves_dispatch(query, version, monkeypatch):
    from atrex import can_use_flash_attn_varlen_func, flash_attn_varlen_func
    from atrex.src.ppu.flash_attn.zwm890p import decode_runtime, prefill_runtime as runtime

    case = _case(64, [query, query], [1025, 2049])
    case["fa_version"] = version
    calls = []
    out = torch.empty_like(case["q"], dtype=torch.bfloat16)

    def decode(*_args):
        calls.append("decode")
        return out

    def prefill(**kwargs):
        assert "fa_version" not in kwargs
        calls.append("prefill")
        return kwargs["out"], None

    monkeypatch.setattr(decode_runtime, "_forward_validated", decode)
    monkeypatch.setattr(runtime, "forward", prefill)
    assert can_use_flash_attn_varlen_func(**case)
    assert flash_attn_varlen_func(**case, out=out).data_ptr() == out.data_ptr()
    assert calls == ["prefill" if version == 2 else "decode"]


@pytest.mark.parametrize("query", range(1, 6))
def test_fa2_uses_original_prefill(query):
    case = _case(64, [query, query], [1025, 2049], contiguous=True)
    case["fa_version"] = 2
    _check(case, graph=True)
    names = profile_case(case)
    assert any("atrex_ppu_prep_raw" in name for name in names)
    assert not any("atrex_ppu_decode_kernel" in name or "atrex_ppu_native_decode_kernel" in name for name in names)


@pytest.mark.parametrize("query", range(1, 6))
@pytest.mark.parametrize("heads,page_size", [
    (heads, page_size)
    for heads in [(6, 1), (8, 1), (16, 1), (24, 2), (24, 3), (32, 2), (48, 3), (64, 4)]
    for page_size in [64, 128, 256]
] + [((12, 2), 256), ((36, 3), 256)])
def test_decode_runtime_heads_and_pages(query, heads, page_size):
    from atrex import can_use_flash_attn_varlen_func, flash_attn_varlen_func

    query_heads, kv_heads = heads
    q_lens = [query, 1, max(1, query - 1)]
    lengths = [127, 1025, 2049]
    case = build_case(page_size, q_lens, lengths, hq=query_heads, hkv=kv_heads)
    for request, length in enumerate(lengths):
        if length % page_size:
            page = int(case["block_table"][request, length // page_size])
            case["v"][page, length % page_size:].view(torch.uint8).fill_(0x7f)
    assert can_use_flash_attn_varlen_func(**case)
    expected, _ = reference(case)
    for splits in (0, 1, 4):
        actual = flash_attn_varlen_func(**case, num_splits=splits)
        torch.testing.assert_close(actual.float(), expected, atol=.03, rtol=.05)


@pytest.mark.parametrize("heads", [(6, 1), (24, 2)])
@pytest.mark.parametrize("query", [1, 4, 65])
def test_gqa6_and_gqa12_graph_reads_updated_inputs(heads, query, monkeypatch):
    from atrex import flash_attn_varlen_func
    from atrex.src.ppu.flash_attn.zwm890p import prefill_runtime as runtime

    case = build_case(256, [query, max(1, query - 1)], [511, 1023],
                      hq=heads[0], hkv=heads[1])
    flash_attn_varlen_func(**case)

    def unexpected(device):
        raise AssertionError("Prewarmed prefill must not rehash the extension sources")

    monkeypatch.setattr(runtime._launch, "build", unexpected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = flash_attn_varlen_func(**case)
    case["seqused_k"].add_(1)
    case["k"].copy_((case["k"].float() * .5).to(case["k"].dtype))
    case["v"].copy_((case["v"].float() * .75).to(case["v"].dtype))
    for scale in ((0., -.5, .75) if query > 5 else (.875,)):
        case["q_descale"].fill_(scale)
        eager = flash_attn_varlen_func(**case)
        graph.replay()
        torch.cuda.synchronize()
        expected, _ = reference(case)
        torch.testing.assert_close(actual.float(), expected, atol=.03, rtol=.05)
        torch.testing.assert_close(eager.float(), expected, atol=.03, rtol=.05)


@pytest.mark.parametrize("heads", [(6, 1), (24, 2)])
def test_gqa6_and_gqa12_mixed_prefill_and_decode(heads):
    case = build_case(256, [1, 0, 256, 4], [513, 0, 1025, 255],
                      hq=heads[0], hkv=heads[1])
    _check(case, graph=True)


@pytest.mark.parametrize("query", [6, 17, 63, 64, 65, 127, 128, 129])
@pytest.mark.parametrize("scale", [None, -.5])
@pytest.mark.parametrize("splits", [1, 4])
def test_prefill_heads6_kv1_packed_query_head_boundaries(query, scale, splits):
    case = build_case(256, [query, 1, query - 1], [257, 127, 513], hq=6, hkv=1)
    if scale is None:
        for name in ("q_descale", "k_descale", "v_descale"):
            case[name] = None
    else:
        case["q_descale"].fill_(scale)
    _check(case, splits=splits)


def test_prefill_heads6_kv1_zero_descale_preserves_nan_q():
    from atrex import flash_attn_varlen_func

    case = build_case(256, [65, 17], [513, 257], hq=6, hkv=1)
    case["q_descale"].zero_()
    case["q"].view(torch.uint8)[0, 0, 0] = 0x7f
    actual = flash_attn_varlen_func(**case)
    padded = torch.zeros((case["q"].shape[0], 8, 256), device="cuda",
                         dtype=torch.uint8).view(torch.float8_e4m3fn)
    padded[:, :6].view(torch.uint8).copy_(case["q"].view(torch.uint8))
    expected = flash_attn_varlen_func(**dict(case, q=padded))[:, :6]
    assert torch.equal(torch.isnan(actual), torch.isnan(expected))
    finite = torch.isfinite(expected)
    torch.testing.assert_close(actual[finite].float(), expected[finite].float(), atol=.03, rtol=.05)


@pytest.mark.parametrize("query", range(2, 6))
@pytest.mark.parametrize("heads", [(6, 1), (8, 1), (24, 2), (32, 2)])
@pytest.mark.parametrize("batch", [1, 3])
def test_short_q_auto_never_uses_prefill(query, heads, batch, monkeypatch):
    from atrex import can_use_flash_attn_varlen_func, flash_attn_varlen_func
    from atrex.src.ppu.flash_attn.zwm890p import prefill_runtime as runtime

    def unexpected(**kwargs):
        raise AssertionError("Supported short-Q attention must use decode")

    monkeypatch.setattr(runtime, "forward", unexpected)
    for length in (5, 31, 32, 33, 511, 1023, 1024):
        case = build_case(64, [query] * batch, [length] * batch, hq=heads[0], hkv=heads[1])
        assert can_use_flash_attn_varlen_func(**case)
        expected, _ = reference(case)
        actual = flash_attn_varlen_func(**case)
        torch.testing.assert_close(actual.float(), expected, atol=.03, rtol=.05)


@pytest.mark.parametrize("query", range(1, 6))
@pytest.mark.parametrize("heads", [(6, 1), (8, 1), (24, 2), (32, 2)])
@pytest.mark.parametrize("amplitude", [1., 2., 4.])
def test_decode_softmax_dynamic_range(query, heads, amplitude):
    from atrex import flash_attn_varlen_func

    query_heads, kv_heads = heads
    case = build_case(64, [query] * 3, [127, 1025, 2049], hq=query_heads, hkv=kv_heads)
    for name in ("q", "k"):
        case[name] = (case[name].float() * amplitude).to(torch.float8_e4m3fn)
    for name in ("q_descale", "k_descale", "v_descale"):
        case[name].fill_(1)
    expected, _ = reference(case)
    for splits in (0, 1):
        actual = flash_attn_varlen_func(**case, num_splits=splits)
        torch.testing.assert_close(actual.float(), expected, atol=.03, rtol=.05)


@pytest.mark.parametrize("amplitude", [1., 2., 4.])
@pytest.mark.parametrize("scale", [-.75, .75])
@pytest.mark.parametrize("seed", [17, 37])
def test_prefill_heads6_kv1_softmax_dynamic_range(amplitude, scale, seed):
    case = build_case(256, [65, 17], [1025, 513], hq=6, hkv=1)
    torch.manual_seed(seed)
    for name in ("q", "k"):
        values = torch.randn(case[name].shape, device="cuda") * (.4 * amplitude)
        case[name].copy_(values.to(case[name].dtype))
    case["q_descale"].fill_(scale)
    _check(case)


@pytest.mark.parametrize("query,heads,kv_heads", [(1, 24, 2), (4, 24, 2), (1, 32, 2), (4, 32, 4)])
def test_decode_large_work_queue(query, heads, kv_heads):
    from atrex import flash_attn_varlen_func

    case = build_case(64, [query] * 128, [31] * 128, hq=heads, hkv=kv_heads)
    table = torch.full((128, 512), -1, dtype=torch.int32, device="cuda")
    table[:, 0] = case["block_table"][:, 0]
    case["block_table"] = table
    case["max_seqlen_k"] = 32768
    for name in ("q_descale", "k_descale", "v_descale"):
        case[name].fill_(1)
    out = torch.full_like(case["q"], float("nan"), dtype=torch.bfloat16)
    expected, _ = reference(case)
    actual = flash_attn_varlen_func(**case, out=out)
    torch.testing.assert_close(actual.float(), expected, atol=.03, rtol=.05)


def test_decode_build_specializations():
    from atrex.src.ppu.flash_attn.zwm890p import decode_build

    source = (decode_build.ROOT / "native_decode.cu").read_text()
    assert "#include <cute/" not in source
    assert "#include <cutlass/" not in source
    assert set(decode_build.VARIANTS) == {"q1", "q4", "q4_wide", "q4_air_columns", "q16_dual", "q16_history"}


@pytest.mark.parametrize("heads", [(6, 1), (8, 1), (24, 2), (32, 2)])
@pytest.mark.parametrize("query,capacity,splits", [
    (1, 512, 0), (2, 512, 1), (3, 512, 0), (5, 8192, 1),
    (4, 512, 0), (4, 512, 1), (4, 8192, 0), (4, 8192, 1),
])
def test_decode_selects_compiled_query_variant(query, heads, capacity, splits, monkeypatch):
    from atrex import flash_attn_varlen_func
    from atrex.src.ppu.flash_attn.zwm890p import decode_build

    original_load = decode_build.load_library
    loaded = []

    def load(variant, device):
        loaded.append(variant)
        library = original_load(variant, device)
        assert len(library.atrex_ppu_decode.argtypes) == 5
        original_launch = library.atrex_ppu_decode

        def invoke(pointers, *args):
            assert len(pointers) == 13
            return original_launch(pointers, *args)

        monkeypatch.setattr(library, "atrex_ppu_decode", invoke)
        return library

    monkeypatch.setattr(decode_build, "load_library", load)
    case = build_case(64, [query, query], [127, 257], hq=heads[0], hkv=heads[1])
    table = torch.full((2, capacity // 64), -1, dtype=torch.int32, device="cuda")
    table[:, :case["block_table"].shape[1]] = case["block_table"]
    case["block_table"] = table
    case["max_seqlen_k"] = capacity
    actual = flash_attn_varlen_func(**case, num_splits=splits)
    expected, _ = reference(case)
    torch.testing.assert_close(actual.float(), expected, atol=.03, rtol=.05)
    group = heads[0] // heads[1]
    assert loaded == ["q1" if query == 1 else "q4_wide" if query == 4 and group == 16 else "q4"]


@pytest.mark.parametrize("heads", [24, 32])
@pytest.mark.parametrize("batch", [3, 64, 128])
@pytest.mark.parametrize("maximum", [2048, 4096, 32768])
def test_decode_graph_switches_single_and_multiple_splits(heads, batch, maximum):
    from atrex import flash_attn_varlen_func
    from op_test.utils.flash_attn_contract import error_metrics

    case = build_case(256, [4] * batch, [maximum] * batch, hq=heads, hkv=2)
    for name, scale in (("q_descale", .875), ("k_descale", 1.125), ("v_descale", .75)):
        case[name] = torch.full((1, 2), scale, device="cuda").expand(batch, 2)
    case["seqused_k"].fill_(4)
    out = torch.empty_like(case["q"], dtype=torch.bfloat16)
    flash_attn_varlen_func(**case, out=out, num_splits=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flash_attn_varlen_func(**case, out=out, num_splits=0)
    updates = [[maximum] * batch, [4] * batch,
               [4 if request % 2 else maximum for request in range(batch)],
               [maximum // (8, 4, 2, 1)[request % 4] for request in range(batch)],
               [33] * batch, [maximum] * batch, [4] * batch]
    for lengths in updates:
        case["seqused_k"].copy_(torch.tensor(lengths, device="cuda", dtype=torch.int32))
        graph.replay()
        eager = flash_attn_varlen_func(**case, num_splits=0)
        torch.testing.assert_close(out, eager, atol=0., rtol=0.)
        expected, _ = reference(case)
        torch.testing.assert_close(out.float(), expected, atol=.03, rtol=.05)
        assert error_metrics(out, expected)["relative_l2"] < .05


def test_decode_vector_output_rejects_unaligned_out():
    from atrex import flash_attn_varlen_func

    case = build_case(256, [4, 2], [257, 4097], hq=32, hkv=2)
    aligned = torch.empty_like(case["q"], dtype=torch.bfloat16)
    storage = torch.empty(case["q"].numel() + 2, device="cuda", dtype=torch.bfloat16)
    shifted = storage[2:].view(case["q"].shape)
    assert shifted.data_ptr() % 16 == 4
    flash_attn_varlen_func(**case, out=aligned, num_splits=1)
    with pytest.raises(ValueError, match="aligned BF16 out"):
        flash_attn_varlen_func(**case, out=shifted, num_splits=1)
    expected, _ = reference(case)
    torch.testing.assert_close(aligned.float(), expected, atol=.03, rtol=.05)


@pytest.mark.parametrize("batch", [8, 64])
def test_decode_historical_page_order_replays_current_metadata(batch):
    from atrex import flash_attn_varlen_func

    long_length = 128 * 1024 + 2
    case = build_case(64, [4, 4] + [1] * (batch - 2), [long_length] * 2 + [193] * (batch - 2), hq=32, hkv=2)
    for name, scale in (("q_descale", .875), ("k_descale", 1.125), ("v_descale", .75)):
        case[name].fill_(scale)
    out = torch.empty_like(case["q"], dtype=torch.bfloat16)
    flash_attn_varlen_func(**case, out=out)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flash_attn_varlen_func(**case, out=out)

    lengths = case["seqused_k"]
    table = case["block_table"]
    for first, second in ((long_length, long_length), (long_length - 1, 4097), (33, long_length)):
        lengths[:2].copy_(torch.tensor([first, second], dtype=lengths.dtype, device=lengths.device))
        table[:2, 0].copy_(table[:2, 0].flip(0))
        expected_table = table.clone()
        out.fill_(float("nan"))
        graph.replay()
        eager = flash_attn_varlen_func(**case)
        torch.testing.assert_close(out, eager, atol=0., rtol=0.)
        expected, _ = reference(case)
        torch.testing.assert_close(out.float(), expected, atol=.03, rtol=.05)
        assert torch.equal(table, expected_table)


def test_eligibility_does_not_compile_or_launch(monkeypatch):
    from atrex import can_use_flash_attn_varlen_func
    from atrex.src.ppu.flash_attn.zwm890p import launch
    from atrex.src.ppu.flash_attn.zwm890p import decode_build
    from atrex.src.ppu.flash_attn.zwm890p import prefill_runtime as runtime
    import atrex.api.flash_attn as api

    def unexpected(*args, **kwargs):
        raise AssertionError("Eligibility must not compile or execute kernels")

    monkeypatch.setattr(decode_build, "load_library", unexpected)
    monkeypatch.setattr(runtime._launch, "build", unexpected)
    monkeypatch.setattr(launch, "forward", unexpected)
    original_validate = api._validate_flash_attn_call

    def validate(call):
        assert "_eligibility_only" not in call
        return original_validate(call)

    monkeypatch.setattr(api, "_validate_flash_attn_call", validate)
    assert can_use_flash_attn_varlen_func(**build_case(128, [4, 4], [1025, 2049], hq=64, hkv=4))
    assert can_use_flash_attn_varlen_func(**_case(64, [4, 4], [1025, 2049]))
    assert can_use_flash_attn_varlen_func(**build_case(64, [256, 1], [257, 127], hq=32, hkv=2))


@pytest.mark.parametrize("heads,page_size", [
    (heads, page_size)
    for heads in [(4, 1), (6, 1), (8, 1), (16, 1), (24, 2), (32, 2), (48, 3), (64, 4)]
    for page_size in [64, 128, 256]
] + [((2, 1), 256), ((10, 1), 256), ((12, 2), 256), ((40, 4), 256)])
def test_prefill_parameterized_heads_and_descales(heads, page_size):
    from atrex import can_use_flash_attn_varlen_func, flash_attn_varlen_func

    case = build_case(page_size, [65, 1, 17], [129, 33, 95], hq=heads[0], hkv=heads[1])
    case["softmax_scale"] *= .75
    assert can_use_flash_attn_varlen_func(**case)
    expected, _ = reference(case)
    for splits in (0, 1, 2, 4):
        actual = flash_attn_varlen_func(**case, num_splits=splits)
        torch.testing.assert_close(actual.float(), expected, atol=.03, rtol=.05)


@pytest.mark.parametrize("query", [6, 7, 15, 16, 17, 31, 32, 33, 255, 256, 257])
@pytest.mark.parametrize("heads", [(8, 1), (32, 2)])
def test_prefill_decode_boundary_queries(query, heads):
    from atrex import can_use_flash_attn_varlen_func, flash_attn_varlen_func

    case = build_case(64, [query, 1], [query + 63, 33], hq=heads[0], hkv=heads[1])
    assert can_use_flash_attn_varlen_func(**case)
    expected, _ = reference(case)
    for splits in (0, 4):
        actual = flash_attn_varlen_func(**case, num_splits=splits)
        torch.testing.assert_close(actual.float(), expected, atol=.03, rtol=.05)


@pytest.mark.parametrize("q_lens,kv_lens", [
    ([4] * 128, [4] * 128),
    ([1] * 256 + [256], [1] * 256 + [256]),
])
def test_deployment_warmup_shapes(q_lens, kv_lens):
    from atrex import can_use_flash_attn_varlen_func, flash_attn_varlen_func

    case = build_case(64, q_lens, kv_lens, hq=32, hkv=2)
    for name in ("q_descale", "k_descale", "v_descale"):
        case[name].fill_(1.)
    assert can_use_flash_attn_varlen_func(**case)
    out = torch.empty_like(case["q"], dtype=torch.bfloat16)
    expected, _ = reference(case)
    flash_attn_varlen_func(**case, out=out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flash_attn_varlen_func(**case, out=out)
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out.float(), expected, atol=.03, rtol=.05)


@pytest.mark.parametrize("heads", [(8, 1), (32, 2)])
@pytest.mark.parametrize("splits", [1, 4])
def test_general_prefill_graph_mutable_metadata(heads, splits):
    from atrex import flash_attn_varlen_func

    case = build_case(128, [256, 1, 4], [513, 257, 129], hq=heads[0], hkv=heads[1])
    out = torch.empty_like(case["q"], dtype=torch.bfloat16)
    flash_attn_varlen_func(**case, out=out, num_splits=splits)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flash_attn_varlen_func(**case, out=out, num_splits=splits)
    for _ in range(3):
        case["q_descale"].mul_(.75)
        case["k_descale"].mul_(.875)
        case["v_descale"].mul_(.5)
        case["seqused_k"].sub_(1)
        case["block_table"][:, :2].copy_(case["block_table"][:, :2].flip(1))
        expected, _ = reference(case)
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out.float(), expected, atol=.03, rtol=.05)


def test_general_prefill_real_kernel_events():
    case = build_case(64, [256, 1, 4], [257, 33, 65], hq=32, hkv=2)
    case["k"] = case["k"].contiguous()
    case["v"] = case["v"].contiguous()
    names = profile_case(case)
    assert any("atrex_ppu_prep_raw" in name for name in names)
    assert any("atrex_ppu_attn_general" in name for name in names)
    assert not any("atrex_ppu_native_decode_kernel" in name for name in names)


@pytest.mark.parametrize("batch,heads,page_size", [
    (1, (32, 2), 64),
    (8, (32, 2), 64),
    (16, (32, 2), 64),
    (4, (16, 1), 128),
    (2, (64, 4), 256),
])
def test_direct_paged_q16_prefill_graph(batch, heads, page_size, monkeypatch):
    from atrex.src.ppu.flash_attn.zwm890p import prefill_runtime

    lengths = [16401] + [129 + 17 * (i % 5) for i in range(batch - 1)]
    case = build_case(page_size, [16] * batch, lengths, hq=heads[0], hkv=heads[1])
    for name in ("q_descale", "k_descale", "v_descale"):
        case[name] = None

    def unpacked_only(_device):
        pytest.fail("Q16 direct paging unexpectedly launches the prepared path")

    monkeypatch.setattr(prefill_runtime, "_extension", unpacked_only)
    _check(case, graph=True)


def test_q16_high_batch_prefill_history_and_graph_tail(monkeypatch):
    from atrex.src.ppu.flash_attn.zwm890p import decode_build

    load_library = decode_build.load_library

    def load_history(variant, device):
        assert variant == "q16_history"
        return load_library(variant, device)

    monkeypatch.setattr(decode_build, "load_library", load_history)
    lengths = [64 * 1024 + 17] + [131, 64, 17, 257] * 31 + [129, 67, 511]
    case = build_case(64, [16] * len(lengths), lengths, hq=32, hkv=2)
    for name in ("q_descale", "k_descale", "v_descale"):
        case[name] = None
    _check(case, graph=True)


@pytest.mark.parametrize("heads", [(8, 1), (32, 2)])
def test_q128_prefill_paged_keys_and_value_tail(heads):
    longest = 64 * 1024 + 129 if heads == (8, 1) else 16385
    lengths = [longest, 129, 511, 513, 135, 257, 1025, 2049]
    case = build_case(64, [128] * len(lengths), lengths, hq=heads[0], hkv=heads[1])
    for name in ("q_descale", "k_descale", "v_descale"):
        case[name] = None
    for request, length in enumerate(lengths):
        page, tail = divmod(length, 64)
        physical_page = int(case["block_table"][request, page])
        case["v"][physical_page, tail:].view(torch.uint8).fill_(0x7f)
    _check(case, graph=True)


def test_q512_short_prefix_prefill_paged_keys():
    lengths = [16 * 1024 + 513, 1025, 1537, 2177, 1026, 641, 769, 5119]
    case = build_case(64, [512] * len(lengths), lengths, hq=32, hkv=2)
    for name in ("q_descale", "k_descale", "v_descale"):
        case[name] = None
    page, tail = divmod(lengths[0], 64)
    physical_page = int(case["block_table"][0, page])
    case["v"][physical_page, tail:].view(torch.uint8).fill_(0x7f)
    _check(case, graph=True)


@pytest.mark.parametrize("q_lens,heads", [
    ([128], (8, 1)),
    ([256], (8, 1)),
    ([508], (8, 1)),
    ([512], (8, 1)),
    ([1024], (8, 1)),
    ([128], (32, 2)),
    ([256], (32, 2)),
    ([128] * 8, (8, 1)),
    ([512, 73, 73, 73, 73, 73, 73, 74], (8, 1)),
    ([256], (16, 1)),
    ([128], (12, 2)),
])
def test_short_prefill_direct_key_split_policy(q_lens, heads, monkeypatch):
    from types import SimpleNamespace

    from atrex.src.ppu.flash_attn.zwm890p import prefill_runtime

    case = build_case(64, q_lens, [length + 1 for length in q_lens],
                      hq=heads[0], hkv=heads[1])
    for name in ("q_descale", "k_descale", "v_descale"):
        case[name] = None
    # Use a long static bound and short actual KV lengths to exercise graph dispatch.
    case["max_seqlen_k"] = 64 * 1024 + max(q_lens)
    table = case["block_table"]
    pages = (case["max_seqlen_k"] + 63) // 64
    case["block_table"] = torch.nn.functional.pad(table, (0, pages - table.shape[1]))
    expected_splits = prefill_runtime._default_splits(
        case["q"].shape[0], len(q_lens), max(q_lens), case["max_seqlen_k"],
        query_heads=heads[0], kv_heads=heads[1],
        compute_units=prefill_runtime._compute_units(case["q"].device),
    )
    extension = prefill_runtime._extension(case["q"].device)
    dispatched = []

    def attn_direct_k(*args):
        dispatched.append(args[10])
        return extension.attn_direct_k(*args)

    def attn_general_direct_k(*args):
        dispatched.append(args[10])
        return extension.attn_general_direct_k(*args)

    monkeypatch.setattr(prefill_runtime, "_extension", lambda _device: SimpleNamespace(
        attn_direct_k=attn_direct_k,
        attn_general_direct_k=attn_general_direct_k,
        prep_v_direct_k=extension.prep_v_direct_k,
        combine=extension.combine,
        combine_accum=extension.combine_accum,
    ))
    _check(case, graph=True)
    assert dispatched and set(dispatched) == {expected_splits}
    if prefill_runtime._MAX_CHAIN_PAGES > 0:
        assert expected_splits >= (pages + prefill_runtime._MAX_CHAIN_PAGES - 1) // prefill_runtime._MAX_CHAIN_PAGES


@pytest.mark.parametrize("query", [1, 4])
def test_single_request_long_decode_graph(query):
    case = build_case(64, [query], [16401], hq=32, hkv=2)
    _check(case, graph=True)


@pytest.mark.parametrize("batch,query,length,capacity", [
    (1, 1, 1024, 1048576), (1, 4, 16385, 1048576), (8, 1, 2049, 1048576),
    (64, 4, 2049, 8192), (128, 4, 1025, 4096), (128, 4, 2049, 8192),
])
def test_air_decode_auto_split_with_padded_graph_table(batch, query, length, capacity):
    page_size = 256
    case = build_case(page_size, [query] * batch, [length - request for request in range(batch)], hq=24, hkv=2)
    table = case["block_table"].new_full((batch, capacity // page_size), -1)
    table[:, :case["block_table"].shape[1]] = case["block_table"]
    case["block_table"] = table
    case["max_seqlen_k"] = capacity
    if batch >= 64:
        # Keep the per-request and per-head descales bounded in the high-batch fixture.
        for name in ("q_descale", "k_descale", "v_descale"):
            case[name] = case[name][:4].repeat(batch // 4, 1)
    _check(case, graph=True)


def test_air_q1_graph_moves_long_kv_request():
    from atrex import flash_attn_varlen_func

    batch, page_size = 64, 256
    case = build_case(page_size, [1] * batch, [65537] + [257] * (batch - 1), hq=24, hkv=2)
    table = case["block_table"]
    case["max_seqlen_k"] = 1024 * 1024
    case["block_table"] = torch.nn.functional.pad(
        table, (0, case["max_seqlen_k"] // page_size - table.shape[1]), value=-1,
    )
    for name in ("q_descale", "k_descale", "v_descale"):
        case[name].fill_(1.)

    out = torch.empty_like(case["q"], dtype=torch.bfloat16)
    flash_attn_varlen_func(**case, out=out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flash_attn_varlen_func(**case, out=out)

    case["seqused_k"][0].sub_(page_size + 3)
    case["seqused_k"].copy_(case["seqused_k"].roll(19))
    case["block_table"].copy_(case["block_table"].roll(19, dims=0))
    expected, _ = reference(case)
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out.float(), expected, atol=.03, rtol=.05)


@pytest.mark.parametrize("batch,query", [
    (1, 32), (1, 88), (1, 128), (1, 512),
    (8, 64), (8, 88), (8, 96), (8, 128), (16, 128),
])
def test_air_short_prefill_auto_split(batch, query, monkeypatch):
    from types import SimpleNamespace

    from atrex.src.ppu.flash_attn.zwm890p import prefill_runtime

    length = 16 * 1024 + query
    case = build_case(64, [query] * batch, [length] * batch, hq=6, hkv=1)
    expected_splits = prefill_runtime._default_splits(
        case["q"].shape[0], batch, query, length,
        query_heads=6, kv_heads=1,
        compute_units=prefill_runtime._compute_units(case["q"].device),
    )
    extension = prefill_runtime._extension(case["q"].device)
    dispatched = []

    def attn_general_direct_k(*args):
        dispatched.append(args[10])
        return extension.attn_general_direct_k(*args)

    def attn_direct_kv(*args):
        dispatched.append(args[9])
        return extension.attn_direct_kv(*args)

    monkeypatch.setattr(prefill_runtime, "_extension", lambda _device: SimpleNamespace(
        attn_general_direct_k=attn_general_direct_k,
        attn_direct_kv=attn_direct_kv,
        prep_v_direct_k=extension.prep_v_direct_k,
        combine=extension.combine,
        combine_accum=extension.combine_accum,
    ))
    _check(case, graph=True)
    assert dispatched and set(dispatched) == {expected_splits}
    if prefill_runtime._MAX_CHAIN_PAGES > 0:
        pages = (length + 63) // 64
        assert expected_splits >= (pages + prefill_runtime._MAX_CHAIN_PAGES - 1) // prefill_runtime._MAX_CHAIN_PAGES


@pytest.mark.parametrize("batch,query,heads,bounded,prefix_k", [
    (16, 128, (6, 1), False, 64),
    (8, 128, (8, 1), "zero", 64),
    (8, 256, (8, 1), "sliced", 64),
    (8, 128, (32, 2), False, 64),
    (2, 512, (32, 2), False, 64),
    (1, 16, (32, 2), False, 64),
    (64, 16, (32, 2), False, 16),
])
def test_prefill_graph_leaves_query_padding_zero(batch, query, heads, bounded, prefix_k, monkeypatch):
    from atrex import flash_attn_varlen_func
    from atrex.src.ppu.flash_attn.zwm890p import prefill_runtime

    page_size = 64
    hq, hkv = heads
    case = build_case(page_size, [query] * batch, [query + 129 + r for r in range(batch)],
                      hq=hq, hkv=hkv)
    case["max_seqlen_k"] = prefix_k * 1024 + query
    pages = (case["max_seqlen_k"] + page_size - 1) // page_size
    table = case["block_table"]
    case["block_table"] = torch.nn.functional.pad(table, (0, pages - table.shape[1]), value=-1)
    for name in ("q_descale", "k_descale", "v_descale"):
        case[name] = None
    if bounded == "zero":
        monkeypatch.setattr(prefill_runtime, "_PREP_WORKSPACE_BYTES", 1024)
    elif bounded == "sliced":
        req_v_bytes = hkv * ((case["max_seqlen_k"] + 63) // 64) * 16384
        monkeypatch.setattr(prefill_runtime, "_PREP_WORKSPACE_BYTES", 2 * req_v_bytes)

    out = torch.empty_like(case["q"], dtype=torch.bfloat16)
    flash_attn_varlen_func(**case, out=out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flash_attn_varlen_func(**case, out=out)

    case["cu_seqlens_q"].add_(1)
    case["cu_seqlens_q"][-1].sub_(2)
    expected, _ = reference(case)
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert out[[0, -1]].count_nonzero().item() == 0
    torch.testing.assert_close(out[1:-1].float(), expected[1:-1], atol=.03, rtol=.05)


def test_air_short_prefill_paged_uneven_prefix_and_value_tail(monkeypatch):
    from atrex.src.ppu.flash_attn.zwm890p import prefill_runtime

    case = build_case(64, [88] * 8, [16472, 16393, 8193, 245, 128, 111, 88, 4209], hq=6, hkv=1)
    for request, length in enumerate(case["seqused_k"].tolist()):
        tail = length % 64
        if tail:
            page = case["block_table"][request, length // 64].item()
            case["v"][page, tail:].view(torch.uint8).fill_(0x7f)
    case["q_descale"].copy_(torch.linspace(-.5, .5, 8, device="cuda")[:, None])
    case["k_descale"].fill_(1.25)
    case["v_descale"].fill_(.5)
    _check(case, graph=True)
    assert prefill_runtime._default_splits(
        8 * 512, 8, 512, 64 * 1024 + 512, query_heads=6, kv_heads=1, page_size=64
    ) >= 1
    monkeypatch.setattr(prefill_runtime, "_MAX_CHAIN_PAGES", 64)
    assert prefill_runtime._default_splits(
        8 * 512, 8, 512, 64 * 1024 + 512, query_heads=6, kv_heads=1, page_size=64
    ) >= 17


def test_q16_prefill_preserves_eight_byte_aligned_query():
    case = build_case(64, [16], [16401], hq=32, hkv=2)
    for name in ("q_descale", "k_descale", "v_descale"):
        case[name] = None
    q = case["q"]
    storage = torch.empty(q.numel() + 8, dtype=q.dtype, device=q.device)
    case["q"] = storage[8:].view(q.shape).copy_(q)
    assert case["q"].data_ptr() % 16 == 8
    _check(case)


@pytest.mark.parametrize("scale", [0., -.5, .75])
@pytest.mark.parametrize("heads", [(6, 1), (32, 2)])
def test_prefill_scaled_logits_before_masking(scale, heads):
    from atrex import flash_attn_varlen_func

    case = build_case(64, [65, 1], [129, 33], hq=heads[0], hkv=heads[1])
    case["q_descale"].fill_(scale)
    expected, _ = reference(case)
    for splits in (1, 4):
        actual = flash_attn_varlen_func(**case, num_splits=splits)
        torch.testing.assert_close(actual.float(), expected, atol=.03, rtol=.05)


def test_large_decode_batch_uses_parameterized_prefill():
    from atrex import can_use_flash_attn_varlen_func, flash_attn_varlen_func

    case = build_case(64, [1] * 993, [4] * 993, hq=32, hkv=2)
    for name in ("q_descale", "k_descale", "v_descale"):
        case[name].fill_(1.)
    assert can_use_flash_attn_varlen_func(**case)
    actual = flash_attn_varlen_func(**case)
    expected, _ = reference(case)
    torch.testing.assert_close(actual.float(), expected, atol=.03, rtol=.05)


@pytest.mark.parametrize("query", range(1, 6))
@pytest.mark.parametrize("splits", [0, 1, 4, 32])
@pytest.mark.parametrize("layout", ["interleaved", "contiguous", "strided"])
def test_direct_decode_contract_and_mutation(query, splits, layout):
    from atrex import can_use_flash_attn_varlen_func, flash_attn_varlen_func

    q_lens = [query, 1, max(1, query - 1)]
    case = build_case(64, q_lens, [127, 1025, 2049], hq=32, hkv=2,
                      layout="strided" if layout == "strided" else "interleaved")
    if layout == "contiguous":
        case["k"], case["v"] = case["k"].contiguous(), case["v"].contiguous()
    assert can_use_flash_attn_varlen_func(**case, num_splits=splits)
    out = torch.empty_like(case["q"], dtype=torch.bfloat16)
    saved = {name: case[name].clone() for name in
             ("q", "k", "v", "block_table", "cu_seqlens_q", "seqused_k")}
    for phase in range(4):
        if phase == 1:
            case["q"].copy_((case["q"].float() * .5).to(case["q"].dtype))
            case["v_descale"].mul_(.75)
        elif phase == 2:
            case["seqused_k"].sub_(1)
        elif phase == 3:
            case["block_table"][0, :2] = case["block_table"][0, :2].flip(0)
        expected, _ = reference(case)
        actual = flash_attn_varlen_func(**case, out=out, num_splits=splits)
        assert actual.data_ptr() == out.data_ptr()
        torch.testing.assert_close(actual.float(), expected, atol=.03, rtol=.05)
        if phase == 0:
            for name, tensor in saved.items():
                assert torch.equal(case[name].view(torch.uint8), tensor.view(torch.uint8)), name


@pytest.mark.parametrize("query", range(1, 6))
@pytest.mark.parametrize("heads", [(6, 1), (8, 1), (24, 2), (32, 2)])
def test_decode_implicit_descales(query, heads):
    from atrex import flash_attn_varlen_func

    case = build_case(64, [query, query], [1025, 2049], hq=heads[0], hkv=heads[1])
    for name in ("q_descale", "k_descale", "v_descale"):
        case[name].fill_(1)
    expected, _ = reference(case)
    for name in ("q_descale", "k_descale", "v_descale"):
        case[name] = None
    actual = flash_attn_varlen_func(**case, num_splits=1)
    torch.testing.assert_close(actual.float(), expected, atol=.03, rtol=.05)


@pytest.mark.parametrize("update", [
    {"fa_version": 4}, {"num_splits": -1},
    {"return_softmax_lse": True}, {"causal": False},
])
def test_decode_unsupported_options_fail_fast(update):
    from atrex import can_use_flash_attn_varlen_func, flash_attn_varlen_func

    case = build_case(64, [4, 4], [1025, 2049], hq=32, hkv=2)
    case.update(update)
    assert not can_use_flash_attn_varlen_func(**case)
    with pytest.raises((NotImplementedError, ValueError)):
        flash_attn_varlen_func(**case)


@pytest.mark.parametrize("query", range(1, 6))
@pytest.mark.parametrize("heads", [(8, 1), (32, 2)])
def test_decode_graph_replay(query, heads):
    from atrex import flash_attn_varlen_func

    case = build_case(64, [query, query], [4097, 6145], hq=heads[0], hkv=heads[1])
    case["seqused_k"].fill_(query)
    out = torch.empty_like(case["q"], dtype=torch.bfloat16)
    flash_attn_varlen_func(**case, out=out)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flash_attn_varlen_func(**case, out=out)
    for length in (query, 31, 32, 33, 511, 1023, 1024, 1025, 4097):
        case["seqused_k"].copy_(torch.tensor([length, length + 1], dtype=torch.int32, device="cuda"))
        case["q_descale"].mul_(.5)
        case["block_table"][:, :2].copy_(case["block_table"][:, :2].flip(1))
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        expected, _ = reference(case)
        torch.testing.assert_close(out.float(), expected, atol=.03, rtol=.05)


@pytest.mark.parametrize("query", [1, 4, 5])
@pytest.mark.parametrize("heads", [(8, 1), (32, 2), (24, 2)])
def test_decode_real_kernel_events(query, heads):
    case = build_case(64, [query, query], [1025, 2049], hq=heads[0], hkv=heads[1])
    names = profile_case(case)
    assert any("atrex_ppu_native_decode_kernel" in name for name in names)
    if query == 4 and heads[0] // heads[1] == 16:
        assert not any("atrex_ppu_native_decode_prepare" in name for name in names)
        assert not any("atrex_ppu_native_decode_combine" in name for name in names)
    else:
        assert any("atrex_ppu_native_decode_prepare" in name for name in names)
    assert not any("atrex_ppu_prep_raw" in name for name in names)


@pytest.mark.parametrize("query", range(1, 6))
def test_decode_gqa8_expanded_unit_descales(query):
    from atrex import flash_attn_varlen_func

    q_lens = [query, 1, max(1, query - 1)]
    case = build_case(64, q_lens, [127, 1025, 2049], hq=8, hkv=1)
    for name in ("q_descale", "k_descale", "v_descale"):
        case[name] = torch.ones((1, 1), device="cuda", dtype=torch.float32).expand(3, 1)
    expected, _ = reference(case)
    actual = flash_attn_varlen_func(**case)
    torch.testing.assert_close(actual.float(), expected, atol=.03, rtol=.05)


def test_long_prefill_direct_key_and_zero_workspace_transition(monkeypatch):
    from types import SimpleNamespace
    from atrex import flash_attn_varlen_func
    from atrex.src.ppu.flash_attn.zwm890p import prefill_runtime

    case = build_case(64, [2112, 2112], [16513, 16449], hq=8, hkv=1)
    for name in ("q_descale", "k_descale", "v_descale"):
        case[name] = None
    expected = flash_attn_varlen_func(**case)
    extension = prefill_runtime._extension(case["q"].device)
    calls = []

    def attn_direct_k(*args):
        calls.append("direct_k")
        return extension.attn_direct_k(*args)

    def attn_direct_kv(*args):
        calls.append("direct_kv")
        return extension.attn_direct_kv(*args)

    monkeypatch.setattr(prefill_runtime, "_extension", lambda _device: SimpleNamespace(
        attn_direct_k=attn_direct_k,
        attn_direct_kv=attn_direct_kv,
        prep_v_direct_k=extension.prep_v_direct_k,
        combine=extension.combine,
        combine_accum=extension.combine_accum,
    ))
    monkeypatch.setattr(prefill_runtime, "_PREP_WORKSPACE_BYTES", 12 * 1024 * 1024)
    actual_dk = flash_attn_varlen_func(**case)
    monkeypatch.setattr(prefill_runtime, "_PREP_WORKSPACE_BYTES", 6 * 1024 * 1024)
    actual_sliced = flash_attn_varlen_func(**case)
    monkeypatch.setattr(prefill_runtime, "_PREP_WORKSPACE_BYTES", 2 * 1024 * 1024)
    actual_dkv = flash_attn_varlen_func(**case)
    assert calls == ["direct_k", "direct_k", "direct_k", "direct_kv"]
    torch.testing.assert_close(actual_dk.float(), expected.float(), atol=.01, rtol=.02)
    torch.testing.assert_close(actual_sliced.float(), expected.float(), atol=0., rtol=0.)
    torch.testing.assert_close(actual_dkv.float(), expected.float(), atol=.02, rtol=.03)


@pytest.mark.parametrize("batch,max_kv", [(7, 16401), (12, 32801), (16, 65537)])
def test_decode_q1_generalized_batch_and_long_kv_schedule(batch, max_kv):
    lengths = [max_kv] + [257 + 13 * i for i in range(batch - 1)]
    case = build_case(64, [1] * batch, lengths, hq=32, hkv=2)
    _check(case, graph=True)


@pytest.mark.parametrize("heads,page_size", [((8, 1), 64), ((24, 2), 64), ((24, 2), 256)])
def test_prefill_imbalanced_lpt_order_and_ragged_splits(heads, page_size):
    case = build_case(
        page_size,
        [43, 0, 189, 256, 61, 211],
        [513, 0, 4097, 16513, 1025, 8193],
        hq=heads[0], hkv=heads[1],
    )
    if page_size == 64:
        case["k"] = case["k"].contiguous()
        case["v"] = case["v"].contiguous()
        names = profile_case(case)
        assert any("atrex_ppu_order_lpt" in name for name in names)
    _check(case, graph=True)


@pytest.mark.parametrize("heads,page_size,q_lens", [
    ((1, 1), 64, [1, 1]),
    ((4, 4), 128, [4, 2]),
    ((3, 1), 64, [1, 4]),
    ((5, 1), 256, [4, 5]),
    ((7, 1), 64, [5, 2]),
    ((10, 1), 128, [1, 4]),
    ((14, 2), 256, [4, 3]),
    ((1, 1), 64, [65, 17]),
    ((3, 1), 128, [65, 0, 33]),
    ((5, 1), 256, [129, 19]),
    ((7, 1), 64, [97, 33]),
    ((24, 1), 64, [4, 1]),
    ((24, 1), 128, [65, 17]),
    ((8, 1), 512, [1, 4]),
    ((16, 1), 512, [65, 17]),
    ((8, 1), 192, [4, 2]),
    ((5, 1), 192, [65, 17]),
])
def test_generalized_model_gqa_and_page_configs(heads, page_size, q_lens):
    from atrex import can_use_flash_attn_varlen_func

    kv_lens = [515 if q > 0 else 0 for q in q_lens]
    if len(kv_lens) > 1 and kv_lens[-1] > 0:
        kv_lens[-1] = 1029
    case = build_case(page_size, q_lens, kv_lens, hq=heads[0], hkv=heads[1])
    assert can_use_flash_attn_varlen_func(**case)
    _check(case, graph=True)


@pytest.mark.parametrize("layout", ["rfc42082_row512", "hnd", "padded_row272"])
@pytest.mark.parametrize("heads,page_size", [((8, 1), 64), ((32, 2), 128), ((12, 2), 64)])
def test_prefill_generalized_kv_layouts_rfc42082_hnd_and_padded_strides(layout, heads, page_size):
    from atrex import can_use_flash_attn_varlen_func

    case = build_case(page_size, [65, 33], [513, 1029], hq=heads[0], hkv=heads[1])
    num_blocks, block_size, hkv, head_dim = case["k"].shape
    k_src, v_src = case["k"].contiguous(), case["v"].contiguous()
    if layout == "rfc42082_row512":
        buf = torch.empty((num_blocks, hkv, block_size, 2 * head_dim),
                          dtype=k_src.dtype, device=k_src.device)
        buf[:, :, :, :head_dim].copy_(k_src.permute(0, 2, 1, 3))
        buf[:, :, :, head_dim:].copy_(v_src.permute(0, 2, 1, 3))
        case["k"] = buf[:, :, :, :head_dim].permute(0, 2, 1, 3)
        case["v"] = buf[:, :, :, head_dim:].permute(0, 2, 1, 3)
    elif layout == "hnd":
        k_buf = k_src.permute(0, 2, 1, 3).contiguous()
        v_buf = v_src.permute(0, 2, 1, 3).contiguous()
        case["k"] = k_buf.permute(0, 2, 1, 3)
        case["v"] = v_buf.permute(0, 2, 1, 3)
    else:
        k_buf = torch.empty((num_blocks, hkv, block_size, head_dim + 16),
                            dtype=k_src.dtype, device=k_src.device)
        v_buf = torch.empty_like(k_buf)
        k_buf[:, :, :, :head_dim].copy_(k_src.permute(0, 2, 1, 3))
        v_buf[:, :, :, :head_dim].copy_(v_src.permute(0, 2, 1, 3))
        case["k"] = k_buf[:, :, :, :head_dim].permute(0, 2, 1, 3)
        case["v"] = v_buf[:, :, :, :head_dim].permute(0, 2, 1, 3)
    assert can_use_flash_attn_varlen_func(**case)
    _check(case, graph=True)


@pytest.mark.parametrize("mode", ["direct_k", "direct_kv", "sliced_direct_k", "prep_kv_pad272"])
def test_prefill_bounded_partial_multi_wave_and_graph_padding(mode, monkeypatch):
    from atrex import flash_attn_varlen_func
    from atrex.src.ppu.flash_attn.zwm890p import prefill_runtime

    case = build_case(64, [64, 64, 64, 64], [1024, 1024, 1024, 1024], hq=8, hkv=1)
    if mode == "prep_kv_pad272":
        num_blocks, block_size, hkv, head_dim = case["k"].shape
        k_buf = torch.empty((num_blocks, hkv, block_size, head_dim + 16),
                            dtype=case["k"].dtype, device=case["k"].device)
        v_buf = torch.empty_like(k_buf)
        k_buf[:, :, :, :head_dim].copy_(case["k"].permute(0, 2, 1, 3))
        v_buf[:, :, :, :head_dim].copy_(case["v"].permute(0, 2, 1, 3))
        case["k"] = k_buf[:, :, :, :head_dim].permute(0, 2, 1, 3)
        case["v"] = v_buf[:, :, :, :head_dim].permute(0, 2, 1, 3)

    single_wave = flash_attn_varlen_func(**case, num_splits=8)
    single_split_bytes = case["q"].shape[0] * case["q"].shape[1] * 272 * 4
    monkeypatch.setattr(prefill_runtime, "_PARTIAL_WORKSPACE_BYTES", 3 * single_split_bytes)
    if mode == "direct_kv":
        monkeypatch.setattr(prefill_runtime, "_PREP_WORKSPACE_BYTES", 1024)
    elif mode == "sliced_direct_k":
        req_v_bytes = 1 * ((case["max_seqlen_k"] + 63) // 64) * 16384
        monkeypatch.setattr(prefill_runtime, "_PREP_WORKSPACE_BYTES", 2 * req_v_bytes)

    multi_wave = flash_attn_varlen_func(**case, num_splits=8)
    torch.testing.assert_close(multi_wave.float(), single_wave.float(), atol=1e-3, rtol=1e-3)

    out = torch.empty_like(multi_wave)
    flash_attn_varlen_func(**case, out=out, num_splits=8)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flash_attn_varlen_func(**case, out=out, num_splits=8)
    case["cu_seqlens_q"].add_(1)
    case["cu_seqlens_q"][-1].sub_(2)
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert out[[0, -1]].count_nonzero().item() == 0
    assert torch.isfinite(out[1:-1]).all()
