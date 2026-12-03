# ATREX

ATREX is a lightweight package for hardware-specific GPU operators. Operators
are integrated through one consistent review and validation workflow.

## Repository layout

```text
python/atrex/                              Public APIs and dispatch
src/<vendor>/<operator>/<arch>/            Target-specific implementations
src/<vendor>/<operator>/common_utils/      Proven cross-architecture helpers
op_test/<vendor>/<operator>/test_<operator>_<arch>.py
                                           Target-specific functional tests
.agents/skills/atrex-kernel-integration/   Integration workflow
```

Directory placement follows the implementation target, not its language.
Public APIs belong in `python/atrex/api/` and are lazily exported from
`python/atrex/__init__.py`. When implementations share an API, dispatch uses
the detected runtime, architecture, version, and call-specific eligibility.

## Test gate

An operator change is incomplete unless its matching target test is added or
updated in the same change. The current files are:

```text
op_test/nvidia/qsa/test_qsa_sm100.py
op_test/nvidia/qsa/test_qsa_sm103.py
op_test/nvidia/chunk_gdn/test_chunk_gdn_sm103.py
op_test/nvidia/chunk_gdn/test_chunk_gdn_sm120.py
op_test/nvidia/flash_attn/test_flash_attn_sm103.py
op_test/nvidia/flash_attn/test_flash_attn_sm120.py
op_test/ppu/flash_attn/test_flash_attn_zwm890p.py
```

The SM103 Chunk-GDN path integrates the AKA M64 implementation behind the
existing public API. Its adapter performs the caller-requested Q/K L2
normalization and supplies a zero initial state for first-chunk prefill without
changing the AKA kernel ABI. Strict eligibility checks guard the verified
shape and metadata domain. Its private launch interface and profiler-visible
kernels start with `atrex_aka_`. This SM103 prefill path does not support CUDA
Graph capture and rejects it before metadata synchronization or kernel launch.

FlashAttention exposes the lazy public APIs `atrex.flash_attn_varlen_func` and
`atrex.can_use_flash_attn_varlen_func` with the vLLM-compatible varlen/paged
contract. Dispatch follows the input tensor's device: NVIDIA SM103 uses the
FA4 implementation, NVIDIA SM120 uses FA3, and ZW-M890P uses its FP8 FA2/FA3
implementation. On SM103, eligible BF16 q4 decode calls use the AKA fast path;
other supported short-Q/decode and prefill calls use the corresponding Atrex
kernels. Callers can check eligibility with `can_use_flash_attn_varlen_func`;
unsupported options are rejected rather than silently ignored.

SM120 also supports HD128 BF16 and FP8 E4M3 noncausal paged attention. HD128
FP8 accepts page sizes 64/128/1664/3328 and BF16 output. Eligible HD256 E4M3
causal paged prefill uses TMA when the maximum query length exceeds four,
the page size is 64/128, and no LSE, window, sink, or softcap is requested.
The specialization accepts contiguous NHD and vLLM HND K/V views with FP32
`[batch,num_kv_heads]` descales, including broadcast views. Q1–4 decode keeps
the native packed-GQA/SplitKV implementation; other supported calls retain
the native compatibility path. Compilation remains lazy: prewarm each
specialization before CUDA Graph capture.

This is a breaking change for callers of the former lower-level SM103 FA4
signature: use the varlen/paged arguments (`block_table`, `window_size`,
`s_aux`, `return_softmax_lse`) and its conditional return shape instead of
`page_table`, separate window bounds, `learnable_sink`, and `return_lse`.
Existing callers should migrate with the vLLM integration; retaining the
previous ATREX revision is the rollback path. The NVIDIA package requires
`flash-attn-4==4.0.0b19`; target environments should not install the classic
`flash-attn` distribution alongside it because both provide `flash_attn`.

ZW-M890P and ZW-M890L prefill support contiguous D256 FP8 E4M3 Q, FP8 E4M3
paged K/V with page sizes divisible by 64, and positive integer GQA ratios
(`num_q_heads % num_kv_heads == 0`, including MHA 1:1 and odd/even GQA).
They consume optional FP32 `[batch,num_kv_heads]` descales on every call and
replay. Q, K/V, and a caller-provided BF16 output require 8-, 16-, and 16-byte
alignment, respectively.

When paged K/V pointers are 128-byte aligned, prefill stages K directly from
the page table across all supported head layouts, page sizes, and descale modes:
low-reuse high-concurrency batches (and single requests exceeding the V-packing
budget) read both K and V directly with zero preparation scratch, while
higher-reuse batches transpose only V within a reusable 2 GiB invocation-local
budget (`ATREX_PPU_PREFILL_WORKSPACE_BYTES`) via zero-copy request slicing and
device-side longest-processing-time (LPT) request ordering. Paged K/V buffers
that are 16-byte aligned but not 128-byte aligned retain the `prep_kv` fallback.
Serving KV capacity, output, and Split-KV partials are separate allocations.

ZW-M890P and ZW-M890L direct-paged decode use the same API with FA3, FP8 E4M3 inputs,
BF16 output, causal full-window attention, head dimension 256, integer GQA ratios
1 through 16, power-of-two page sizes >= 64, and maximum query lengths 1 through 5
(with short-Q calls outside those GQA or page-size bounds falling back to native
prefill when its contract matches). FP32 descales have
shape `[batch,num_kv_heads]` (omitted means one); LSE is not supported.
All decode paths accept `num_splits=0..32`, without a minimum KV length for
automatic splitting. Ineligible short-Q calls use the native
prefill path only when its contract also matches; otherwise they fail explicitly.
Decode reads `block_table` directly with invocation-local scratch, without KV
packing or persistent input caches. HGCC lazily compiles `native_decode.cu`
using PPU SDK headers, without PPU CuTe/ACTLASS. Prewarm each required path
before CUDA Graph capture. The captured launch policy and workspace use the
capture-time inputs. Kernels read the live sequence lengths and page table
on replay, within the captured capacity.
Target tests cover standalone FP32 correctness,
dispatch and fail-fast behavior, graph replay, scratch reuse, KV tail
sanitization, and real kernel events.

All applicable tests must pass on their target hardware before the operator is
accepted. See the
[`atrex-kernel-integration`](.agents/skills/atrex-kernel-integration/SKILL.md)
skill for the full placement, API, dispatch, compilation, kernel-name, and
validation requirements.

## QSA compact attention

`atrex.qsa_compact` provides gated, paged sparse attention on NVIDIA SM100/SM103.
It consumes native four-token block IDs with BF16 or FP8 E4M3FN Q/K/V and BF16
output. It supports D256, GQA ratios 8/12, one or two KV heads, page sizes that
are positive multiples of 16, ragged prefill, and Q1/Q4 decode. Warmed Q1/Q4 calls
support CUDA Graph replay with a preallocated output. Dispatch is static and
compilation is lazy. The validated environment uses CUDA 13+, CuTeDSL 4.6.2
and TVM-FFI 0.1.12, matching the declared package dependencies.

See the [QSA guide](src/nvidia/qsa/sm103/DESIGN.md) for tensor layouts, FP8 scales,
capacity and numerical limits, and the
[SM100](op_test/nvidia/qsa/test_qsa_sm100.py) and
[SM103](op_test/nvidia/qsa/test_qsa_sm103.py) tests for validation.

## Build

```bash
python3 -m pip install -r requirements-dev.txt
./build.sh
```

`build.sh` writes the wheel to `dist/`, resolves and installs its declared
runtime dependencies, then force-reinstalls only the freshly built ATREX wheel.
Set `PYTHON=/path/to/python` to select a different environment.

## License

ATREX is licensed under the Apache License 2.0. See [LICENSE](LICENSE) and
[NOTICE](NOTICE).
