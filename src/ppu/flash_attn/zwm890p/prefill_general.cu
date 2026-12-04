#include "prefill_common.cuh"

__device__ __forceinline__ u32 scaled_query_bits(u32 bits, bool zero, u32 sign) {
  const u32 nan_high = ((bits & 0x7f7f7f7fu) + 0x01010101u) & 0x80808080u;
  const u32 nan_mask = nan_high | (nan_high - (nan_high >> 7));
  return (zero ? bits & nan_mask : bits) ^ sign;
}

__global__ void atrex_ppu_order_lpt(
    const int* __restrict__ cu_q, const int* __restrict__ seq_lens,
    int* __restrict__ order, int n_req) {
  __shared__ int s_key[512];
  const int tid = threadIdx.x;
  for (int i = tid; i < n_req; i += 256) {
    const int q_len = cu_q[i + 1] - cu_q[i];
    s_key[i] = q_len > 0 ? seq_lens[i] : -1;
  }
  __syncthreads();
  for (int i = tid; i < n_req; i += 256) {
    const int key = s_key[i];
    int rank = 0;
    for (int j = 0; j < n_req; ++j) {
      const int other = s_key[j];
      rank += (other > key) || (other == key && j < i);
    }
    order[rank] = i;
  }
}

torch::Tensor build_lpt_request_order(torch::Tensor cu_q, torch::Tensor seq_lens, int64_t max_pages) {
  const int n_req = static_cast<int>(seq_lens.numel());
  if (n_req < 2 || n_req > 512 || (max_pages > 0 && max_pages < 64)) {
    return torch::Tensor();
  }
  auto order = torch::empty({n_req}, seq_lens.options());
  atrex_ppu_order_lpt<<<1, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      cu_q.data_ptr<int>(), seq_lens.data_ptr<int>(), order.data_ptr<int>(), n_req);
  return order;
}

template <int SPLIT, bool GROUPED = false, int QK_BUNDLE = 4, int HEAD_GROUP = 4,
          int FIXED_HEADS = 0, bool SCALED = false, bool LINEAR_AIU = false,
          bool RAW_KV = false, bool DIRECT_K = false>
__global__ __launch_bounds__(HEAD_GROUP * 64, HEAD_GROUP > 4 ? 1 : 2) void atrex_ppu_attn_general(
    const unsigned char* __restrict__ q, const unsigned char* __restrict__ k_fp8,
    const unsigned char* __restrict__ v_fp8, const float* __restrict__ kscale,
    const float* __restrict__ vamax, const int* __restrict__ cu_q,
    const int* __restrict__ seq_lens, __nv_bfloat16* __restrict__ out,
    float* __restrict__ o_part, int n_req, int max_pages, int n_tok, int nsplit,
    int query_heads, int kv_heads, const float* __restrict__ descales, float softmax_scale,
    RawPrefillCache raw, int split_offset = 0) {
  static_assert(!(RAW_KV && LINEAR_AIU));
  static_assert(!DIRECT_K || (LINEAR_AIU && !RAW_KV));
  constexpr bool NATIVE_K = RAW_KV || DIRECT_K;
  constexpr bool GENERAL = FIXED_HEADS == 0 || SCALED;
  constexpr bool PACKED = FIXED_HEADS != 0;
  constexpr bool compact_raw = RAW_KV && PACKED && HEAD_GROUP == 2;
  constexpr int buffers = compact_raw ? 2 : NBUF;
  extern __shared__ __align__(128) unsigned char sm[];
  unsigned char* Ks = sm;
  unsigned char* Vs = sm + buffers * KPAGE_BYTES;

  const int n_heads = PACKED ? FIXED_HEADS : query_heads;
  const int n_kv_heads = PACKED ? 1 : kv_heads;
  constexpr int threads = HEAD_GROUP * 64;
  const int head_groups = PACKED ? 1 : n_heads / HEAD_GROUP;
  constexpr int query_tile = PACKED ? MQ * HEAD_GROUP : MQ;
  int bx = GROUPED ? blockIdx.x / head_groups : blockIdx.x;
  int req = -1, qbi = 0, nb_req = 0;
  for (int idx = 0; idx < n_req; ++idx) {
    const int r = raw.request_order ? raw.request_order[idx] : idx;
    const int nb = ((cu_q[r + 1] - cu_q[r]) * (PACKED ? FIXED_HEADS : 1) + query_tile - 1) / query_tile;
    if (bx < nb) { req = r; qbi = bx; nb_req = nb; break; }
    bx -= nb;
  }
  if (req < 0) return;

  const int q_start = cu_q[req], q_len = cu_q[req + 1] - q_start;
  const int kv_len = seq_lens[req];

  const int qb = nb_req - 1 - qbi;
  const int q_rows = q_len * (PACKED ? FIXED_HEADS : 1);
  const int q0 = qb * query_tile;
  const int base_pos = q0 / (PACKED ? FIXED_HEADS : 1) + kv_len - q_len;
  const int hi_cta = min((q0 + query_tile - 1) / (PACKED ? FIXED_HEADS : 1) + kv_len - q_len, kv_len - 1);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int unit = warp >> 1, wq = warp & 1;
  const int head = PACKED ? 0 : (GROUPED ? blockIdx.x % head_groups : blockIdx.y) * HEAD_GROUP + unit;
  const int kv_head = PACKED ? 0 : head / (query_heads / kv_heads);
  const int packed_request = req * n_kv_heads + kv_head;
  const int scale_count = n_req * n_kv_heads;
  const float query_scale = GENERAL && descales ? descales[packed_request] : 1.f;
  const float key_scale = GENERAL && descales ? descales[scale_count + packed_request] : 1.f;
  const float value_scale = GENERAL && !PACKED && descales ? descales[2 * scale_count + packed_request] : 1.f;
  const float logit_scale = GENERAL ? softmax_scale * query_scale * key_scale * 1.4426950408889634f : 1.f;
  const bool zero_query = PACKED && SCALED && logit_scale == 0.f;
  const u32 query_sign = PACKED && SCALED && logit_scale < 0.f ? 0x80808080u : 0u;
  const int lq = lane >> 2, la = lane & 3;
  const int lp = lane >> 3, lb = (lane >> 2) & 1;

  const int warp_row = PACKED ? warp * MW : wq * MW;
  const bool skip_warp = compact_raw && __shfl_sync(0xffffffffu, q0 + warp_row, 0) >= q_rows;
  const int bp_abs = PACKED ? (q0 + warp_row) / (PACKED ? FIXED_HEADS : 1) + kv_len - q_len : base_pos + wq * MW;
  const int hi_abs = min(PACKED ? (q0 + warp_row + MW - 1) / (PACKED ? FIXED_HEADS : 1) + kv_len - q_len : bp_abs + MW - 1, kv_len - 1);

  const int mlim_abs = bp_abs + 2 * lq - 4 * la;
  const int n_pages = (kv_len + PAGE - 1) / PAGE;
  const int last_page = min(n_pages - 1, hi_cta / PAGE);

  const int sl = SPLIT ? (int)blockIdx.z : 0;
  int p_lo = 0, p_hi = last_page;
  if (SPLIT) {
    const int pps = (n_pages + nsplit - 1) / nsplit;
    p_lo = (split_offset + sl) * pps;
    p_hi = min(p_lo + pps - 1, last_page);
  }

  const int kv_lo = p_lo * PAGE;
  const int npg = p_hi - p_lo;
  const int bp = bp_abs - kv_lo;
  const int hi_w = hi_abs - kv_lo;
  const int mlim_base = mlim_abs - kv_lo;
  const int first_mask_page = bp >= 0 ? min(bp / PAGE, (kv_len - kv_lo) / PAGE) : -1;

  const unsigned char* qbase = q + (size_t)q_start * n_heads * HEAD_DIM + head * HEAD_DIM;
  const int rowa = min(q0 + warp_row + 2 * lq, q_rows - 1);
  const int rowb = min(q0 + warp_row + 2 * lq + 1, q_rows - 1);
  const int row_stride = PACKED ? 1 : n_heads;

  u32 qf[KSTEPS][4];
#pragma unroll
  for (int ks = 0; ks < KSTEPS; ++ks) {
    if constexpr (NATIVE_K) {
      // Native AIU K pairs with Q groups from the two 16-channel slabs.
      const int channel = ks * 32 + 4 * la;
      const auto* a = reinterpret_cast<const u32*>(
          qbase + (size_t)rowa * row_stride * HEAD_DIM + channel);
      const auto* b = reinterpret_cast<const u32*>(
          qbase + (size_t)rowb * row_stride * HEAD_DIM + channel);
      qf[ks][0] = scaled_query_bits(a[0], zero_query, query_sign);
      qf[ks][1] = scaled_query_bits(b[0], zero_query, query_sign);
      qf[ks][2] = scaled_query_bits(a[4], zero_query, query_sign);
      qf[ks][3] = scaled_query_bits(b[4], zero_query, query_sign);
    } else {
      const int d0 = ks * 32 + la * 8;
      const uint2 a = *reinterpret_cast<const uint2*>(
          qbase + (size_t)rowa * row_stride * HEAD_DIM + d0);
      const uint2 b = *reinterpret_cast<const uint2*>(
          qbase + (size_t)rowb * row_stride * HEAD_DIM + d0);
      qf[ks][0] = scaled_query_bits(a.x, zero_query, query_sign);
      qf[ks][1] = scaled_query_bits(b.x, zero_query, query_sign);
      qf[ks][2] = scaled_query_bits(a.y, zero_query, query_sign);
      qf[ks][3] = scaled_query_bits(b.y, zero_query, query_sign);
    }
  }

  float acc[NDT][8];
#pragma unroll
  for (int dt = 0; dt < NDT; ++dt)
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[dt][i] = 0.f;

  float mq[2] = {-INFINITY, -INFINITY};
  float ll[2] = {0.f, 0.f};
#if LAGA
  u32 Aprev[4] = {0u, 0u, 0u, 0u};
#endif

  const unsigned char* kg = NATIVE_K ? k_fp8 + (size_t)kv_head * raw.k_head_stride :
      k_fp8 + ((size_t)packed_request * max_pages + p_lo) * KPAGE_BYTES;
  const unsigned char* vg = RAW_KV ? v_fp8 + (size_t)kv_head * raw.v_head_stride :
      v_fp8 + ((size_t)packed_request * max_pages + p_lo) * VPAGE_BYTES;
  const int* pages = NATIVE_K ? raw.table + (size_t)req * raw.table_stride : nullptr;
  const int copy_warp = (LINEAR_AIU || RAW_KV) ? __shfl_sync(0xffffffffu, warp, 0) : -1;
#define STAGE_NC(buf, page)                                                                            \
  do {                                                                                                 \
    const int _page = npg - (page);                                                                    \
    unsigned char* _kd = Ks + (buf) * KPAGE_BYTES;                                                     \
    unsigned char* _vd = Vs + (buf) * VPAGE_BYTES;                                                     \
    if constexpr (RAW_KV) {                                                                            \
      if (copy_warp == 0) {                                                                            \
        const int _logical = p_lo + _page;                                                             \
        const int _pid = raw.subpages == 1 ? __ldg(pages + _logical) :                                 \
            __ldg(pages + _logical / raw.subpages);                                                    \
        if (static_cast<unsigned int>(_pid) < raw.block_count) {                                       \
          const int _sub = raw.subpages == 1 ? 0 : (_logical % raw.subpages);                          \
          const size_t _k_off = (size_t)_pid * raw.k_block_stride                                      \
                                + (size_t)(_sub * PAGE) * raw.k_row_stride;                            \
          const size_t _v_off = (size_t)_pid * raw.v_block_stride                                      \
                                + (size_t)(_sub * PAGE) * raw.v_row_stride;                            \
          const int _valid = min(PAGE, kv_len - _logical * PAGE);                                      \
          direct_stage_key_dyn(_kd, kg + _k_off, _valid,                                               \
                               static_cast<unsigned long long>(raw.k_row_stride));                     \
          direct_stage_key_dyn(_vd, vg + _v_off, _valid,                                               \
                               static_cast<unsigned long long>(raw.v_row_stride));                     \
        } else {                                                                                       \
          _Pragma("unroll") for (int c = 0; c < KPAGE_BYTES / (32 * 16); ++c) {                        \
            const int _offset = (32 * c + lane) * 16;                                                  \
            *reinterpret_cast<uint4*>(_kd + _offset) = make_uint4(0, 0, 0, 0);                         \
            *reinterpret_cast<uint4*>(_vd + _offset) = make_uint4(0, 0, 0, 0);                         \
          }                                                                                            \
        }                                                                                              \
      }                                                                                                \
    } else if constexpr (DIRECT_K) {                                                                   \
      if (copy_warp == 0) {                                                                            \
        const int _logical = p_lo + _page;                                                             \
        const int _pid = raw.subpages == 1 ? __ldg(pages + _logical) :                                 \
            __ldg(pages + _logical / raw.subpages);                                                    \
        if (static_cast<unsigned int>(_pid) < raw.block_count) {                                       \
          const int _sub = raw.subpages == 1 ? 0 : (_logical % raw.subpages);                          \
          const size_t _k_off = (size_t)_pid * raw.k_block_stride                                      \
                                + (size_t)(_sub * PAGE) * raw.k_row_stride;                            \
          const int _valid = min(PAGE, kv_len - _logical * PAGE);                                      \
          direct_stage_key_dyn(_kd, kg + _k_off, _valid,                                               \
                               static_cast<unsigned long long>(raw.k_row_stride));                     \
        } else {                                                                                       \
          _Pragma("unroll") for (int c = 0; c < KPAGE_BYTES / (32 * 16); ++c) {                        \
            const int _offset = (32 * c + lane) * 16;                                                  \
            *reinterpret_cast<uint4*>(_kd + _offset) = make_uint4(0, 0, 0, 0);                         \
          }                                                                                            \
        }                                                                                              \
        aiu_stage_packed_page(_vd, vg + (size_t)_page * VPAGE_BYTES);                                  \
      }                                                                                                \
    } else if constexpr (LINEAR_AIU) {                                                                 \
      if (copy_warp == 0) {                                                                            \
        aiu_stage_packed_page(_kd, kg + (size_t)_page * KPAGE_BYTES);                                  \
        aiu_stage_packed_page(_vd, vg + (size_t)_page * VPAGE_BYTES);                                  \
      }                                                                                                \
    } else {                                                                                           \
      const unsigned char* _ks = kg + (size_t)_page * KPAGE_BYTES;                                     \
      const unsigned char* _vs = vg + (size_t)_page * VPAGE_BYTES;                                     \
      _Pragma("unroll") for (int c = 0; c < (KPAGE_BYTES + threads * 16 - 1) / (threads * 16); ++c) {  \
        const int _o = (c * threads + tid) * 16;                                                       \
        if (_o < KPAGE_BYTES) cp_async16(_kd + _o, _ks + _o);                                          \
      }                                                                                                \
      _Pragma("unroll") for (int c = 0; c < (VPAGE_BYTES + threads * 16 - 1) / (threads * 16); ++c) {  \
        const int _o = (c * threads + tid) * 16;                                                       \
        if (_o < VPAGE_BYTES) cp_async16(_vd + _o, _vs + _o);                                          \
      }                                                                                                \
    }                                                                                                  \
  } while (0)

#define STAGE(buf, page)                                                               \
  do {                                                                                 \
    STAGE_NC(buf, page);                                                               \
    cp_commit();                                                                       \
  } while (0)

#define RESCALE(f0, f1)                                                                \
  do {                                                                                 \
    _Pragma("unroll") for (int _dt = 0; _dt < NDT; ++_dt) {                             \
      _Pragma("unroll") for (int _i = 0; _i < 8; ++_i) {                                \
        const float _v = ACCF(acc[_dt][_i]) * (((_i >> 1) & 1) ? (f1) : (f0));    \
        ACC_STORE(acc[_dt][_i], _v);                                         \
      }                                                                                \
    }                                                                                  \
    ll[0] *= (f0);                                                                      \
    ll[1] *= (f1);                                                                      \
  } while (0)

  if constexpr (compact_raw) {
    if (npg >= 0) STAGE(0, 0);
  } else {
#if SP2E

  if (npg >= 0) {
    STAGE_NC(0, 0);
    if (npg >= 1) STAGE_NC(1, 1);
    cp_commit();
  }
#elif SP2C

  if (npg >= 0) STAGE(0, 0);
  if (npg >= 1) STAGE(1, 1);
#elif SP2 || SP2B

  if (npg >= 0) {
    STAGE_NC(0, 0);
    if (npg >= 1) STAGE_NC(1, 1);
    cp_commit();
  }
#else
  if (npg >= 0) STAGE(0, 0);
#endif
  }
  constexpr int page_step = PGSTEP2 && !compact_raw ? 2 : 1;
  constexpr int split_step = PGU2 && !compact_raw ? 2 : 1;
  for (int pp = 0; pp <= npg; pp += page_step) {
    if constexpr (compact_raw) {
      cp_wait<0>();
      __syncthreads();
      if (pp < npg) STAGE((pp + 1) & 1, pp + 1);
    } else {
#if SP2E
    if ((pp & 1) == 0) {
      cp_wait<0>();
      __syncthreads();
    } else if (pp + 1 <= npg) {

      STAGE_NC((pp + 1) & 3, pp + 1);
      if (pp + 2 <= npg) STAGE_NC((pp + 2) & 3, pp + 2);
      cp_commit();
    }
#elif SP2C
    cp_wait<1>();
    __syncthreads();
    if (pp + 2 <= npg) STAGE((pp + 2) & 3, pp + 2);
#elif SP2 || SP2B

#if SP2B
    constexpr bool _lead = true;
#else
    const bool _lead = (page_step == 2) || ((pp & 1) == 0);
#endif
    if (_lead) {
      cp_wait<0>();
      __syncthreads();
      if (pp + 2 <= npg) {
        STAGE_NC((pp + 2) & 3, pp + 2);
        if (pp + 3 <= npg) STAGE_NC((pp + 3) & 3, pp + 3);
        cp_commit();
      }
    }
#elif ONEB

    cp_wait<0>();
    __syncthreads();
    if (pp < npg) STAGE((pp + 1) & 1, pp + 1);
#else
    if (pp < npg) {
      STAGE((pp + 1) & 1, pp + 1);
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();
#endif
    }

#pragma unroll
    for (int _sp = 0; _sp < split_step; ++_sp) {
      const int pg = pp + _sp;
      if (pg > npg || skip_warp) continue;
    const unsigned char* Kb = Ks + (pg & (buffers - 1)) * KPAGE_BYTES;
    const unsigned char* Vb = Vs + (pg & (buffers - 1)) * VPAGE_BYTES;
    const u32 key_block = NATIVE_K ? static_cast<u32>(__cvta_generic_to_shared(Kb) >> 4) :
        static_cast<u32>(reinterpret_cast<uintptr_t>(Kb) / 16);
    const u32 value_block = static_cast<u32>(reinterpret_cast<uintptr_t>(Vb) / 16);
#if !SPG4
    const float aa = PACKED && SCALED ? (zero_query ? 1.f : fabsf(logit_scale)) :
        (GENERAL ? 1.f : 0.0625f * 1.4426950408889634f);
#endif
    float page_scores[4][8];
#pragma unroll
    for (int tile = 0; tile < 4; ++tile) {
#pragma unroll
      for (int element = 0; element < 8; ++element) page_scores[tile][element] = 0.f;
    }
#pragma unroll
    for (int step = 0; step < KSTEPS; ++step) {
      u32 first_key[4];
      u32 second_key[4];
      load_prefill_key<NATIVE_K>(first_key, key_block, step, 2);
      load_prefill_key<NATIVE_K>(second_key, key_block, step, 3);
      MMA_E4M3(page_scores[2], qf[step], first_key);
      MMA_E4M3(page_scores[3], qf[step], second_key);
    }
    if constexpr (GENERAL && !PACKED) {
#pragma unroll
      for (int tile = 2; tile < 4; ++tile) {
#pragma unroll
        for (int element = 0; element < 8; ++element) page_scores[tile][element] *= logit_scale;
      }
    }
    const int physical_page = npg - pg;
    if (physical_page >= first_mask_page) {
      const int page_mask_limit = mlim_base - physical_page * PAGE;
#pragma unroll
      for (int tile = 2; tile < 4; ++tile) {
        const int mask_limit = page_mask_limit - tile * 16;
#pragma unroll
        for (int element = 0; element < 8; ++element) {
          const int logical = 4 * la + 2 * (element >> 2) + (element & 1);
          const int key = NATIVE_K ? direct_key_token(logical) : logical;
          if ((PACKED ?
                physical_page * PAGE + tile * 16 + key >
                    (q0 + warp_row + 2 * lq + ((element >> 1) & 1)) / (PACKED ? FIXED_HEADS : 1) + kv_len - q_len - kv_lo :
                key - 4 * la - ((element >> 1) & 1) > mask_limit) ||
              key >= kv_len - kv_lo - physical_page * PAGE - tile * 16)
            page_scores[tile][element] = -INFINITY;
        }
      }
    }

    u32 future_first_key[4];
    u32 future_second_key[4];
    load_prefill_key<NATIVE_K>(future_first_key, key_block, 0, 0);
    load_prefill_key<NATIVE_K>(future_second_key, key_block, 0, 1);
    u32 first_probability[4];
    {
      constexpr int group = 1;
    float maximum[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int row_half = 0; row_half < 2; ++row_half) {
#pragma unroll
      for (int tile = 2 * group; tile < 2 * group + 2; ++tile) {
        const int offset = 2 * row_half;
        const float lower = fmaxf(page_scores[tile][offset], page_scores[tile][offset + 1]);
        const float upper = fmaxf(page_scores[tile][offset + 4], page_scores[tile][offset + 5]);
        maximum[row_half] = fmaxf(maximum[row_half], fmaxf(lower, upper));
      }
      maximum[row_half] = fmaxf(maximum[row_half], __shfl_xor_sync(0xffffffffu, maximum[row_half], 1));
      maximum[row_half] = fmaxf(maximum[row_half], __shfl_xor_sync(0xffffffffu, maximum[row_half], 2));
    }
    float next_reference[2] = {
        fmaxf(mq[0], maximum[0] * aa),
        fmaxf(mq[1], maximum[1] * aa)
    };
    if (next_reference[0] > mq[0] || next_reference[1] > mq[1]) {
      const float first_scale = next_reference[0] > mq[0] ? ex2(mq[0] - next_reference[0]) : 1.f;
      const float second_scale = next_reference[1] > mq[1] ? ex2(mq[1] - next_reference[1]) : 1.f;
      RESCALE(first_scale, second_scale);
      mq[0] = next_reference[0];
      mq[1] = next_reference[1];
    }

#pragma unroll
      for (int tile_half = 0; tile_half < 2; ++tile_half) {
#pragma unroll
        for (int row_half = 0; row_half < 2; ++row_half) {
          const int tile = 2 * group + tile_half;
          const int lower = 2 * row_half;
          const int upper = lower + 4;
          const float shift = L255 - (next_reference[row_half] == -INFINITY ? 0.f : next_reference[row_half]);
          const float first = ex2(fmaf(page_scores[tile][lower], aa, shift));
          const float second = ex2(fmaf(page_scores[tile][lower + 1], aa, shift));
          const float third = ex2(fmaf(page_scores[tile][upper], aa, shift));
          const float fourth = ex2(fmaf(page_scores[tile][upper + 1], aa, shift));
          ll[row_half] += (first + second) + (third + fourth);
          first_probability[2 * tile_half + row_half] =
              (u32)cvt_e4m3x2(second, first) | ((u32)cvt_e4m3x2(fourth, third) << 16);
          if (true) {
#pragma unroll
            for (int substep = 0; substep < 2; ++substep) {
              const int step = 2 * (2 * tile_half + row_half) + substep;
              u32 first_key[4];
              u32 second_key[4];
              if (step == 0) {
#pragma unroll
                for (int word = 0; word < 4; ++word) {
                  first_key[word] = future_first_key[word];
                  second_key[word] = future_second_key[word];
                }
              } else {
                load_prefill_key<NATIVE_K>(first_key, key_block, step, 0);
                load_prefill_key<NATIVE_K>(second_key, key_block, step, 1);
              }
              MMA_E4M3(page_scores[0], qf[step], first_key);
              MMA_E4M3(page_scores[1], qf[step], second_key);
            }
          }
        }
      }
    }
    if constexpr (GENERAL && !PACKED) {
#pragma unroll
      for (int tile = 0; tile < 2; ++tile) {
#pragma unroll
        for (int element = 0; element < 8; ++element) page_scores[tile][element] *= logit_scale;
      }
    }
    if (physical_page >= first_mask_page) {
      const int page_mask_limit = mlim_base - physical_page * PAGE;
#pragma unroll
      for (int tile = 0; tile < 2; ++tile) {
        const int mask_limit = page_mask_limit - tile * 16;
#pragma unroll
        for (int element = 0; element < 8; ++element) {
          const int logical = 4 * la + 2 * (element >> 2) + (element & 1);
          const int key = NATIVE_K ? direct_key_token(logical) : logical;
          if ((PACKED ?
                physical_page * PAGE + tile * 16 + key >
                    (q0 + warp_row + 2 * lq + ((element >> 1) & 1)) / (PACKED ? FIXED_HEADS : 1) + kv_len - q_len - kv_lo :
                key - 4 * la - ((element >> 1) & 1) > mask_limit) ||
              key >= kv_len - kv_lo - physical_page * PAGE - tile * 16)
            page_scores[tile][element] = -INFINITY;
        }
      }
    }
    u32 raw_v_lo[4], raw_v_hi[4];
    if constexpr (RAW_KV) {
      issue_raw_prefill_value_loads<1>(raw_v_lo, raw_v_hi, Vb, 0);
    }
    float future_scale[2] = {1.f, 1.f};
    bool future_rescale = false;
    u32 second_probability[4];
    {
      constexpr int group = 0;
    float maximum[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int row_half = 0; row_half < 2; ++row_half) {
#pragma unroll
      for (int tile = 2 * group; tile < 2 * group + 2; ++tile) {
        const int offset = 2 * row_half;
        const float lower = fmaxf(page_scores[tile][offset], page_scores[tile][offset + 1]);
        const float upper = fmaxf(page_scores[tile][offset + 4], page_scores[tile][offset + 5]);
        maximum[row_half] = fmaxf(maximum[row_half], fmaxf(lower, upper));
      }
      maximum[row_half] = fmaxf(maximum[row_half], __shfl_xor_sync(0xffffffffu, maximum[row_half], 1));
      maximum[row_half] = fmaxf(maximum[row_half], __shfl_xor_sync(0xffffffffu, maximum[row_half], 2));
    }
    float next_reference[2] = {
        fmaxf(mq[0], maximum[0] * aa),
        fmaxf(mq[1], maximum[1] * aa)
    };
    future_rescale = next_reference[0] > mq[0] || next_reference[1] > mq[1];
    if (future_rescale) {
      future_scale[0] = next_reference[0] > mq[0] ? ex2(mq[0] - next_reference[0]) : 1.f;
      future_scale[1] = next_reference[1] > mq[1] ? ex2(mq[1] - next_reference[1]) : 1.f;
      ll[0] *= future_scale[0];
      ll[1] *= future_scale[1];
      mq[0] = next_reference[0];
      mq[1] = next_reference[1];
    }
#pragma unroll
      for (int dimension_tile = 0; dimension_tile < NDT; ++dimension_tile) {
        if constexpr (RAW_KV) {
          if ((dimension_tile & 1) == 0) {
            const int pair = dimension_tile >> 1;
            u32 next_v_lo[4], next_v_hi[4];
            if (pair + 1 < NDT / 2)
              issue_raw_prefill_value_loads<1>(next_v_lo, next_v_hi, Vb, pair + 1);
            else
              issue_raw_prefill_value_loads<0>(next_v_lo, next_v_hi, Vb, 0);
            u32 first[4], second[4];
            perm_raw_prefill_value_pair(first, second, raw_v_lo, raw_v_hi);
            MMA_PV(acc[dimension_tile], first_probability, first);
            MMA_PV(acc[dimension_tile + 1], first_probability, second);
#pragma unroll
            for (int w = 0; w < 4; ++w) {
              raw_v_lo[w] = next_v_lo[w];
              raw_v_hi[w] = next_v_hi[w];
            }
          }
        } else {
          u32 value_fragment[4];
          load_v_ldmatrix(value_fragment, value_block + 128 * (dimension_tile >> 1) + 32 * (dimension_tile & 1) + 2);
          MMA_PV(acc[dimension_tile], first_probability, value_fragment);
        }
        if ((dimension_tile & 3) == 3) {
          const int tile_half = dimension_tile >> 3;
          const int row_half = (dimension_tile >> 2) & 1;
          const int tile = 2 * group + tile_half;
          const int lower = 2 * row_half;
          const int upper = lower + 4;
          const float shift = L255 - (next_reference[row_half] == -INFINITY ? 0.f : next_reference[row_half]);
          const float first = ex2(fmaf(page_scores[tile][lower], aa, shift));
          const float second = ex2(fmaf(page_scores[tile][lower + 1], aa, shift));
          const float third = ex2(fmaf(page_scores[tile][upper], aa, shift));
          const float fourth = ex2(fmaf(page_scores[tile][upper + 1], aa, shift));
          ll[row_half] += (first + second) + (third + fourth);
          second_probability[2 * tile_half + row_half] =
              (u32)cvt_e4m3x2(second, first) | ((u32)cvt_e4m3x2(fourth, third) << 16);
          first_probability[0] |= (__float_as_uint(first) | __float_as_uint(second) |
                                   __float_as_uint(third) | __float_as_uint(fourth)) & 0x80000000u;
        }
      }
    }
    if (future_rescale) {
#pragma unroll
      for (int dimension_tile = 0; dimension_tile < NDT; ++dimension_tile) {
#pragma unroll
        for (int element = 0; element < 8; ++element) {
          const float scaled = ACCF(acc[dimension_tile][element]) * future_scale[(element >> 1) & 1];
          ACC_STORE(acc[dimension_tile][element], scaled);
        }
      }
    }
#pragma unroll
    for (int dimension_tile = 0; dimension_tile < NDT; ++dimension_tile) {
      if constexpr (RAW_KV) {
        if ((dimension_tile & 1) == 0) {
          const int pair = dimension_tile >> 1;
          u32 next_v_lo[4], next_v_hi[4];
          if (pair + 1 < NDT / 2)
            issue_raw_prefill_value_loads<0>(next_v_lo, next_v_hi, Vb, pair + 1);
          u32 first[4], second[4];
          perm_raw_prefill_value_pair(first, second, raw_v_lo, raw_v_hi);
          MMA_PV(acc[dimension_tile], second_probability, first);
          MMA_PV(acc[dimension_tile + 1], second_probability, second);
          if (pair + 1 < NDT / 2) {
#pragma unroll
            for (int w = 0; w < 4; ++w) {
              raw_v_lo[w] = next_v_lo[w];
              raw_v_hi[w] = next_v_hi[w];
            }
          }
        }
      } else {
        u32 value_fragment[4];
        load_v_ldmatrix(value_fragment, value_block + 128 * (dimension_tile >> 1) + 32 * (dimension_tile & 1));
        MMA_PV(acc[dimension_tile], second_probability, value_fragment);
      }
    }
    }
#if !ONEB
    if constexpr (!compact_raw) __syncthreads();
#endif
  }
#undef STAGE
#undef STAGE_NC
#undef RESCALE

  float ls[2];
#pragma unroll
  for (int pr = 0; pr < 2; ++pr) {
    float s = ll[pr];
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
    ls[pr] = s;
  }
  if constexpr (RAW_KV) {
    // Direct V fragments interleave adjacent output channel pairs. Restore the
    // prepared layout used by the output and split-KV partial epilogues.
#pragma unroll
    for (int dt = 0; dt < NDT; ++dt) {
      const float first = acc[dt][1];
      const float second = acc[dt][3];
      acc[dt][1] = acc[dt][4];
      acc[dt][3] = acc[dt][6];
      acc[dt][4] = first;
      acc[dt][6] = second;
    }
  }
  const float output_scale = PACKED && SCALED && descales ? descales[2 * scale_count + packed_request] : value_scale;
  if (SPLIT) {

#if CF

    float inv[2];
#pragma unroll
    for (int pr = 0; pr < 2; ++pr) inv[pr] = (ls[pr] > 0.f) ? (output_scale / ls[pr]) : 0.f;
    unsigned char* row0 =
        reinterpret_cast<unsigned char*>(o_part) +
        ((size_t)sl * n_tok * n_heads + (size_t)q_start * n_heads + (size_t)q0 * row_stride + head) * PRECB;
#pragma unroll
    for (int pr = 0; pr < 2; ++pr) {
      const int rr = warp_row + 2 * lq + pr;
      if (q0 + rr >= q_rows) continue;
      unsigned char* row = row0 + (size_t)rr * row_stride * PRECB;
      const bool nul = !(ls[pr] > 0.f);
      const float sc = inv[pr];
#pragma unroll
      for (int dt = 0; dt <= NDT; ++dt) {
        const int d = (dt < NDT) ? dt : 0;
        uint2 v;
        v.x = (dt < NDT) ? cvt_f16x2(ACCF(acc[d][2 * pr + 1]) * sc,
                                     ACCF(acc[d][2 * pr]) * sc)
                         : __float_as_uint(nul ? -INFINITY : mq[pr]);
        v.y = (dt < NDT) ? cvt_f16x2(ACCF(acc[d][5 + 2 * pr]) * sc,
                                     ACCF(acc[d][4 + 2 * pr]) * sc)
                         : __float_as_uint(nul ? 0.f : ls[pr]);
        *reinterpret_cast<uint2*>(row + dt * 32 + la * 8) = v;
      }
    }
#else

    float* row0 = o_part +
                  ((size_t)sl * n_tok * n_heads + (size_t)q_start * n_heads + (size_t)q0 * row_stride + head) * PREC;
#pragma unroll
    for (int pr = 0; pr < 2; ++pr) {
      const int rr = warp_row + 2 * lq + pr;
      if (q0 + rr >= q_rows) continue;
      float* row = row0 + (size_t)rr * row_stride * PREC;
      const bool nul = !(ls[pr] > 0.f);
#pragma unroll
      for (int dt = 0; dt <= NDT; ++dt) {
        const int d = (dt < NDT) ? dt : 0;
        float4 v;
        v.x = (dt < NDT) ? ACCF(acc[d][2 * pr]) * output_scale : (nul ? -INFINITY : mq[pr]);
        v.y = (dt < NDT) ? ACCF(acc[d][2 * pr + 1]) * output_scale : (nul ? 0.f : ls[pr]);
        v.z = (dt < NDT) ? ACCF(acc[d][4 + 2 * pr]) * output_scale : 0.f;
        v.w = (dt < NDT) ? ACCF(acc[d][5 + 2 * pr]) * output_scale : 0.f;
        *reinterpret_cast<float4*>(row + dt * 16 + 4 * la) = v;
      }
    }
#endif
  } else {

    float inv[2];
#pragma unroll
    for (int pr = 0; pr < 2; ++pr) inv[pr] = (ls[pr] > 0.f) ? (output_scale / ls[pr]) : 0.f;
    __nv_bfloat16* obase = out + (size_t)q_start * n_heads * HEAD_DIM + head * HEAD_DIM;
#pragma unroll
    for (int pr = 0; pr < 2; ++pr) {
      const int rr = warp_row + 2 * lq + pr;
      if (q0 + rr >= q_rows) continue;
      __nv_bfloat16* row = obase + (size_t)(q0 + rr) * row_stride * HEAD_DIM;
      const float sc = inv[pr];
      const bool vector_output = FIXED_HEADS == 6 && !RAW_KV
          && (reinterpret_cast<uintptr_t>(row) & 7) == 0;
#pragma unroll
      for (int dt = 0; dt < NDT; ++dt) {
        const int dbase = dt * 16 + 4 * la;
        const u32 low = cvt_bf16x2(ACCF(acc[dt][2 * pr + 1]) * sc,
                                   ACCF(acc[dt][2 * pr]) * sc);
        const u32 high = cvt_bf16x2(ACCF(acc[dt][5 + 2 * pr]) * sc,
                                    ACCF(acc[dt][4 + 2 * pr]) * sc);
        if (vector_output) {
          *reinterpret_cast<uint2*>(row + dbase) = make_uint2(low, high);
        } else {
          *reinterpret_cast<u32*>(row + dbase) = low;
          *reinterpret_cast<u32*>(row + dbase + 2) = high;
        }
      }
    }
  }
}

template <int HEAD_GROUP, int FIXED_HEADS = 0, bool SCALED = false, bool LINEAR_AIU = false,
          bool RAW_KV = false, bool DIRECT_K = false>
void launch_attn_head_group(torch::Tensor q, torch::Tensor k_fp8, torch::Tensor v_fp8, torch::Tensor kscale,
          torch::Tensor vamax, torch::Tensor cu_q, torch::Tensor seq_lens, torch::Tensor out,
          torch::Tensor o_part, int64_t max_pages, int64_t nblk, int64_t nsplit,
          int64_t kv_heads, torch::Tensor descales, double softmax_scale, RawPrefillCache raw = {},
          int64_t split_offset = 0, int64_t grid_splits = 0) {
  constexpr bool GROUPED = true;
  constexpr int threads = HEAD_GROUP * 64;
  const int n_req = (int)cu_q.size(0) - 1;
  const int n_tok = (int)out.size(0);
  const int query_heads = (int)q.size(1);
  const float* scales = descales.numel() ? descales.data_ptr<float>() : nullptr;
  const int packed_nblk = (n_tok * FIXED_HEADS + MQ * HEAD_GROUP - 1) / (MQ * HEAD_GROUP) + (n_req > 1 ? n_req : 0);
  const int launch_nblk = FIXED_HEADS ? (nblk > 0 ? std::min((int)nblk, packed_nblk) : packed_nblk) :
      (nblk > 0 ? (int)nblk : (n_tok + MQ - 1) / MQ);
  const int head_groups = FIXED_HEADS ? 1 : query_heads / HEAD_GROUP;
  constexpr int buffers = (RAW_KV && (FIXED_HEADS != 0) && HEAD_GROUP == 2) ? 2 : NBUF;
  constexpr int smem = buffers * (KPAGE_BYTES + VPAGE_BYTES);
  static bool once = false;
  if (!once) {
    cudaFuncSetAttribute(atrex_ppu_attn_general<0, GROUPED, 4, HEAD_GROUP, FIXED_HEADS, SCALED, LINEAR_AIU, RAW_KV, DIRECT_K>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaFuncSetAttribute(atrex_ppu_attn_general<1, GROUPED, 4, HEAD_GROUP, FIXED_HEADS, SCALED, LINEAR_AIU, RAW_KV, DIRECT_K>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if constexpr (!RAW_KV && !DIRECT_K)
      cudaFuncSetAttribute(atrex_ppu_attn_general<1, GROUPED, 2, HEAD_GROUP, FIXED_HEADS, SCALED, LINEAR_AIU, RAW_KV, DIRECT_K>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    once = true;
  }
  const auto qp = reinterpret_cast<const unsigned char*>(q.data_ptr());
  const auto kp = reinterpret_cast<const unsigned char*>(k_fp8.data_ptr());
  const auto vp = reinterpret_cast<const unsigned char*>(v_fp8.data_ptr());
  const auto op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  auto stream = at::cuda::getCurrentCUDAStream();
  if (nsplit <= 1) {
    dim3 grid = GROUPED ? dim3((unsigned)launch_nblk * head_groups) : dim3((unsigned)launch_nblk, head_groups);
    atrex_ppu_attn_general<0, GROUPED, 4, HEAD_GROUP, FIXED_HEADS, SCALED, LINEAR_AIU, RAW_KV, DIRECT_K><<<grid, threads, smem, stream>>>(
        qp, kp, vp, kscale.data_ptr<float>(), vamax.data_ptr<float>(), cu_q.data_ptr<int>(),
        seq_lens.data_ptr<int>(), op, nullptr, n_req, (int)max_pages, n_tok, 1,
        query_heads, (int)kv_heads, scales, (float)softmax_scale, raw, 0);
  } else {
    const int gz = grid_splits > 0 ? (int)grid_splits : (int)nsplit;
    dim3 grid = GROUPED ? dim3((unsigned)launch_nblk * head_groups, 1, (unsigned)gz)
                        : dim3((unsigned)launch_nblk, head_groups, (unsigned)gz);
    if constexpr (!RAW_KV && !DIRECT_K) {
      if (nsplit == 2 && split_offset == 0 && gz == 2) {
        atrex_ppu_attn_general<1, GROUPED, 2, HEAD_GROUP, FIXED_HEADS, SCALED, LINEAR_AIU, RAW_KV, DIRECT_K><<<grid, threads, smem, stream>>>(
            qp, kp, vp, kscale.data_ptr<float>(), vamax.data_ptr<float>(), cu_q.data_ptr<int>(),
            seq_lens.data_ptr<int>(), op, o_part.data_ptr<float>(), n_req, (int)max_pages, n_tok,
            (int)nsplit, query_heads, (int)kv_heads, scales, (float)softmax_scale, raw, (int)split_offset);
        return;
      }
    }
    atrex_ppu_attn_general<1, GROUPED, 4, HEAD_GROUP, FIXED_HEADS, SCALED, LINEAR_AIU, RAW_KV, DIRECT_K><<<grid, threads, smem, stream>>>(
        qp, kp, vp, kscale.data_ptr<float>(), vamax.data_ptr<float>(), cu_q.data_ptr<int>(),
        seq_lens.data_ptr<int>(), op, o_part.data_ptr<float>(), n_req, (int)max_pages, n_tok,
        (int)nsplit, query_heads, (int)kv_heads, scales, (float)softmax_scale, raw, (int)split_offset);
  }
}

void launch_attn_general(torch::Tensor q, torch::Tensor k_fp8, torch::Tensor v_fp8, torch::Tensor kscale,
          torch::Tensor vamax, torch::Tensor cu_q, torch::Tensor seq_lens, torch::Tensor out,
          torch::Tensor o_part, int64_t max_pages, int64_t nblk, int64_t nsplit,
          int64_t kv_heads, torch::Tensor descales, double softmax_scale,
          int64_t split_offset = 0, int64_t grid_splits = 0) {
  const int group = q.size(1) / kv_heads;
  const bool aligned = ((reinterpret_cast<uintptr_t>(k_fp8.data_ptr()) |
                         reinterpret_cast<uintptr_t>(v_fp8.data_ptr())) & 127) == 0;
  if (q.size(1) == 6 && kv_heads == 1 && descales.numel() == 0 && softmax_scale == 0.0625)
    launch_attn_head_group<4, 6>(q, k_fp8, v_fp8, kscale, vamax, cu_q, seq_lens, out,
        o_part, max_pages, nblk, nsplit, kv_heads, descales, softmax_scale, {}, split_offset, grid_splits);
  else if (q.size(1) == 6 && kv_heads == 1)
    launch_attn_head_group<4, 6, true>(q, k_fp8, v_fp8, kscale, vamax, cu_q, seq_lens, out,
        o_part, max_pages, nblk, nsplit, kv_heads, descales, softmax_scale, {}, split_offset, grid_splits);
  else if (group % 4 == 0 && aligned)
    launch_attn_head_group<4, 0, false, true>(q, k_fp8, v_fp8, kscale, vamax, cu_q, seq_lens,
        out, o_part, max_pages, nblk, nsplit, kv_heads, descales, softmax_scale, {}, split_offset, grid_splits);
  else if (group % 4 == 0)
    launch_attn_head_group<4>(q, k_fp8, v_fp8, kscale, vamax, cu_q, seq_lens, out,
        o_part, max_pages, nblk, nsplit, kv_heads, descales, softmax_scale, {}, split_offset, grid_splits);
  else if (group % 6 == 0)
    launch_attn_head_group<6>(q, k_fp8, v_fp8, kscale, vamax, cu_q, seq_lens, out,
        o_part, max_pages, nblk, nsplit, kv_heads, descales, softmax_scale, {}, split_offset, grid_splits);
  else if (group % 2 == 0)
    launch_attn_head_group<2>(q, k_fp8, v_fp8, kscale, vamax, cu_q, seq_lens, out,
        o_part, max_pages, nblk, nsplit, kv_heads, descales, softmax_scale, {}, split_offset, grid_splits);
  else
    launch_attn_head_group<1>(q, k_fp8, v_fp8, kscale, vamax, cu_q, seq_lens, out,
        o_part, max_pages, nblk, nsplit, kv_heads, descales, softmax_scale, {}, split_offset, grid_splits);
}

void attn_general_direct_k(torch::Tensor q, torch::Tensor raw_k, torch::Tensor v_fp8,
                           torch::Tensor table, torch::Tensor cu_q, torch::Tensor seq_lens,
                           torch::Tensor out, torch::Tensor partial, int64_t max_pages,
                           int64_t nblk, int64_t nsplit, int64_t kv_heads,
                           torch::Tensor descales, double softmax_scale,
                           int64_t split_offset = 0, int64_t grid_splits = 0) {
  TORCH_CHECK(((reinterpret_cast<uintptr_t>(raw_k.data_ptr()) |
                static_cast<uintptr_t>(raw_k.stride(0)) |
                static_cast<uintptr_t>(raw_k.stride(1)) |
                static_cast<uintptr_t>(raw_k.stride(2)) |
                reinterpret_cast<uintptr_t>(v_fp8.data_ptr())) & 127) == 0,
              "general direct-K requires 128-byte-aligned key and value pages and strides");
  torch::Tensor order = build_lpt_request_order(cu_q, seq_lens, max_pages);
  const RawPrefillCache raw{
      table.data_ptr<int>(),
      raw_k.stride(0), raw_k.stride(1), raw_k.stride(2),
      0, 0, 0,
      static_cast<int>(table.stride(0)),
      static_cast<unsigned int>(raw_k.size(0)),
      static_cast<int>(raw_k.size(1) / PAGE),
      order.defined() ? order.data_ptr<int>() : nullptr,
  };
  const int group = q.size(1) / kv_heads;
  if (q.size(1) == 6 && kv_heads == 1 && descales.numel() == 0 && softmax_scale == 0.0625)
    launch_attn_head_group<4, 6, false, true, false, true>(q, raw_k, v_fp8, descales,
        descales, cu_q, seq_lens, out, partial, max_pages, nblk, nsplit, kv_heads, descales,
        softmax_scale, raw, split_offset, grid_splits);
  else if (q.size(1) == 6 && kv_heads == 1)
    launch_attn_head_group<4, 6, true, true, false, true>(q, raw_k, v_fp8, descales,
        descales, cu_q, seq_lens, out, partial, max_pages, nblk, nsplit, kv_heads, descales,
        softmax_scale, raw, split_offset, grid_splits);
  else if (group % 4 == 0)
    launch_attn_head_group<4, 0, false, true, false, true>(q, raw_k, v_fp8, descales,
        descales, cu_q, seq_lens, out, partial, max_pages, nblk, nsplit, kv_heads, descales,
        softmax_scale, raw, split_offset, grid_splits);
  else if (group % 6 == 0)
    launch_attn_head_group<6, 0, false, true, false, true>(q, raw_k, v_fp8, descales,
        descales, cu_q, seq_lens, out, partial, max_pages, nblk, nsplit, kv_heads, descales,
        softmax_scale, raw, split_offset, grid_splits);
  else if (group % 2 == 0)
    launch_attn_head_group<2, 0, false, true, false, true>(q, raw_k, v_fp8, descales,
        descales, cu_q, seq_lens, out, partial, max_pages, nblk, nsplit, kv_heads, descales,
        softmax_scale, raw, split_offset, grid_splits);
  else
    launch_attn_head_group<1, 0, false, true, false, true>(q, raw_k, v_fp8, descales,
        descales, cu_q, seq_lens, out, partial, max_pages, nblk, nsplit, kv_heads, descales,
        softmax_scale, raw, split_offset, grid_splits);
}

void attn_direct_kv(torch::Tensor q, torch::Tensor k, torch::Tensor v,
                    torch::Tensor block_table, torch::Tensor cu_q, torch::Tensor seq_lens,
                    torch::Tensor out, torch::Tensor partial, int64_t nblk, int64_t nsplit,
                    int64_t kv_heads, torch::Tensor descales, double softmax_scale,
                    bool compact, int64_t split_offset = 0, int64_t grid_splits = 0) {
  TORCH_CHECK(((reinterpret_cast<uintptr_t>(k.data_ptr()) |
                static_cast<uintptr_t>(k.stride(0)) |
                static_cast<uintptr_t>(k.stride(1)) |
                static_cast<uintptr_t>(k.stride(2)) |
                reinterpret_cast<uintptr_t>(v.data_ptr()) |
                static_cast<uintptr_t>(v.stride(0)) |
                static_cast<uintptr_t>(v.stride(1)) |
                static_cast<uintptr_t>(v.stride(2))) & 127) == 0,
              "direct-KV requires 128-byte-aligned key and value pages and strides");
  torch::Tensor order = compact ? torch::Tensor() : build_lpt_request_order(cu_q, seq_lens, 0);
  const RawPrefillCache raw{
      block_table.data_ptr<int>(),
      k.stride(0), k.stride(1), k.stride(2),
      v.stride(0), v.stride(1), v.stride(2),
      static_cast<int>(block_table.stride(0)),
      static_cast<unsigned int>(k.size(0)),
      static_cast<int>(k.size(1) / PAGE),
      order.defined() ? order.data_ptr<int>() : nullptr,
  };
  const int group = q.size(1) / kv_heads;
  if (q.size(1) == 6 && kv_heads == 1) {
    const auto launch = compact ? launch_attn_head_group<2, 6, true, false, true> :
                                  launch_attn_head_group<4, 6, true, false, true>;
    launch(q, k, v, descales, descales, cu_q, seq_lens,
           out, partial, 0, compact ? 0 : nblk, nsplit, kv_heads, descales, softmax_scale, raw, split_offset, grid_splits);
  } else if (group % 4 == 0)
    launch_attn_head_group<4, 0, false, false, true>(q, k, v, descales, descales, cu_q, seq_lens,
        out, partial, 0, nblk, nsplit, kv_heads, descales, softmax_scale, raw, split_offset, grid_splits);
  else if (group % 6 == 0)
    launch_attn_head_group<6, 0, false, false, true>(q, k, v, descales, descales, cu_q, seq_lens,
        out, partial, 0, nblk, nsplit, kv_heads, descales, softmax_scale, raw, split_offset, grid_splits);
  else if (group % 2 == 0)
    launch_attn_head_group<2, 0, false, false, true>(q, k, v, descales, descales, cu_q, seq_lens,
        out, partial, 0, nblk, nsplit, kv_heads, descales, softmax_scale, raw, split_offset, grid_splits);
  else
    launch_attn_head_group<1, 0, false, false, true>(q, k, v, descales, descales, cu_q, seq_lens,
        out, partial, 0, nblk, nsplit, kv_heads, descales, softmax_scale, raw, split_offset, grid_splits);
}
