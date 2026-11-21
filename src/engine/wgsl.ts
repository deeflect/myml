/**
 * Pure core WGSL compute shaders for MyML WebGPU GGUF inference & residual steering.
 * Uses only core WGSL (no optional extensions required) and 2D matvec dispatch so
 * large vocabularies (e.g. Qwen2.5 151,936 tokens) stay within 65,535 workgroups/dim.
 */

export const WGSL_RMSNORM = /* wgsl */ `
struct RmsNormParams {
  n: u32,
  eps: f32,
  head_dim: u32,
  num_heads: u32,
};

@group(0) @binding(0) var<uniform> params: RmsNormParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> shared_sum: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>,
) {
  let head = wg_id.x;
  if (head >= params.num_heads) {
    return;
  }
  let tid = local_id.x;
  let dim = params.head_dim;
  let base = head * dim;

  var sum_sq: f32 = 0.0;
  for (var i = tid; i < dim; i = i + 256u) {
    let v = x[base + i];
    sum_sq = sum_sq + v * v;
  }
  shared_sum[tid] = sum_sq;
  workgroupBarrier();

  for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
    if (tid < stride) {
      shared_sum[tid] = shared_sum[tid] + shared_sum[tid + stride];
    }
    workgroupBarrier();
  }

  let inv_rms = inverseSqrt(shared_sum[0] / f32(dim) + params.eps);
  for (var i = tid; i < dim; i = i + 256u) {
    out[base + i] = x[base + i] * inv_rms * weight[i];
  }
}
`;

export const WGSL_Q8_MATVEC = /* wgsl */ `
struct MatvecParams {
  rows: u32,
  cols: u32,
  has_bias: u32,
  grid_x: u32,
};

@group(0) @binding(0) var<uniform> params: MatvecParams;
@group(0) @binding(1) var<storage, read> quants: array<u32>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;

var<workgroup> sdata0: array<f32, 64>;
var<workgroup> sdata1: array<f32, 64>;

@compute @workgroup_size(32, 2)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>,
) {
  let wg_idx = wg_id.y * params.grid_x + wg_id.x;
  let lx = local_id.x;
  let wy = local_id.y;
  let row0 = wg_idx * 4u + wy * 2u;
  let row1 = row0 + 1u;

  let has_r0 = row0 < params.rows;
  let has_r1 = row1 < params.rows;
  let n_u32 = params.cols >> 2u;
  let blocks_per_row = params.cols >> 5u;

  var acc0: f32 = 0.0;
  var acc1: f32 = 0.0;

  if (has_r0 && has_r1) {
    let q_base0 = row0 * n_u32;
    let q_base1 = row1 * n_u32;
    let s_base0 = row0 * blocks_per_row;
    let s_base1 = row1 * blocks_per_row;

    for (var w = lx; w < n_u32; w = w + 32u) {
      let xv = x[w];
      let blk = w >> 3u;

      let p0 = bitcast<i32>(quants[q_base0 + w]);
      let q0 = vec4<f32>(
        f32(extractBits(p0, 0u, 8u)),
        f32(extractBits(p0, 8u, 8u)),
        f32(extractBits(p0, 16u, 8u)),
        f32(extractBits(p0, 24u, 8u)),
      );
      acc0 = acc0 + dot(q0, xv) * scales[s_base0 + blk];

      let p1 = bitcast<i32>(quants[q_base1 + w]);
      let q1 = vec4<f32>(
        f32(extractBits(p1, 0u, 8u)),
        f32(extractBits(p1, 8u, 8u)),
        f32(extractBits(p1, 16u, 8u)),
        f32(extractBits(p1, 24u, 8u)),
      );
      acc1 = acc1 + dot(q1, xv) * scales[s_base1 + blk];
    }
  } else if (has_r0) {
    let q_base0 = row0 * n_u32;
    let s_base0 = row0 * blocks_per_row;

    for (var w = lx; w < n_u32; w = w + 32u) {
      let xv = x[w];
      let blk = w >> 3u;
      let p0 = bitcast<i32>(quants[q_base0 + w]);
      let q0 = vec4<f32>(
        f32(extractBits(p0, 0u, 8u)),
        f32(extractBits(p0, 8u, 8u)),
        f32(extractBits(p0, 16u, 8u)),
        f32(extractBits(p0, 24u, 8u)),
      );
      acc0 = acc0 + dot(q0, xv) * scales[s_base0 + blk];
    }
  }

  let sidx = wy * 32u + lx;
  sdata0[sidx] = acc0;
  sdata1[sidx] = acc1;
  workgroupBarrier();

  for (var stride = 16u; stride > 0u; stride = stride >> 1u) {
    if (lx < stride) {
      sdata0[sidx] = sdata0[sidx] + sdata0[sidx + stride];
      sdata1[sidx] = sdata1[sidx] + sdata1[sidx + stride];
    }
    workgroupBarrier();
  }

  if (lx == 0u) {
    if (has_r0) {
      var res0 = sdata0[wy * 32u];
      if (params.has_bias != 0u) {
        res0 = res0 + bias[row0];
      }
      out[row0] = res0;
    }
    if (has_r1) {
      var res1 = sdata1[wy * 32u];
      if (params.has_bias != 0u) {
        res1 = res1 + bias[row1];
      }
      out[row1] = res1;
    }
  }
}
`;

export const WGSL_ROPE = /* wgsl */ `
struct RopeParams {
  n_head: u32,
  n_head_kv: u32,
  head_dim: u32,
  pos: u32,
  freq_base: f32,
  rope_type: u32, // 0 = norm (interleaved), 1 = neox (split-half)
  pos_scale: f32,
  _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: RopeParams;
@group(0) @binding(1) var<storage, read_write> q: array<f32>;
@group(0) @binding(2) var<storage, read_write> k: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let half_dim = params.head_dim / 2u;
  let total_pairs = (params.n_head + params.n_head_kv) * half_dim;
  let idx = gid.x;
  if (idx >= total_pairs) {
    return;
  }

  let head = idx / half_dim;
  let i = idx % half_dim;
  let freq = 1.0 / pow(params.freq_base, f32(2u * i) / f32(params.head_dim));
  let angle = f32(params.pos) * params.pos_scale * freq;
  let c = cos(angle);
  let s = sin(angle);

  if (head < params.n_head) {
    let base = head * params.head_dim;
    var i0: u32;
    var i1: u32;
    if (params.rope_type == 0u) {
      i0 = base + 2u * i;
      i1 = i0 + 1u;
    } else {
      i0 = base + i;
      i1 = base + i + half_dim;
    }
    let x0 = q[i0];
    let x1 = q[i1];
    q[i0] = x0 * c - x1 * s;
    q[i1] = x0 * s + x1 * c;
  } else {
    let kv_head = head - params.n_head;
    let base = kv_head * params.head_dim;
    var i0: u32;
    var i1: u32;
    if (params.rope_type == 0u) {
      i0 = base + 2u * i;
      i1 = i0 + 1u;
    } else {
      i0 = base + i;
      i1 = base + i + half_dim;
    }
    let x0 = k[i0];
    let x1 = k[i1];
    k[i0] = x0 * c - x1 * s;
    k[i1] = x0 * s + x1 * c;
  }
}
`;

export const WGSL_KV_CACHE_WRITE = /* wgsl */ `
struct KvWriteParams {
  kv_dim: u32,
  layer_offset: u32,
  pos: u32,
  _pad: u32,
};

@group(0) @binding(0) var<uniform> params: KvWriteParams;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read_write> k_cache: array<f32>;
@group(0) @binding(4) var<storage, read_write> v_cache: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.kv_dim) {
    return;
  }
  let dst = params.layer_offset + params.pos * params.kv_dim + i;
  k_cache[dst] = k[i];
  v_cache[dst] = v[i];
}
`;

export const WGSL_ATTENTION_GQA = /* wgsl */ `
struct AttentionParams {
  n_head: u32,
  n_head_kv: u32,
  head_dim: u32,
  seq_len: u32,
  max_seq_len: u32,
  layer_kv_offset: u32,
  inv_sqrt_d: f32,
  mute_mask_lo: u32,
  mute_mask_hi: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: AttentionParams;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k_cache: array<f32>;
@group(0) @binding(3) var<storage, read> v_cache: array<f32>;
@group(0) @binding(4) var<storage, read_write> scores: array<f32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;

var<workgroup> shared_buf: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>,
) {
  let q_head = wg_id.x;
  if (q_head >= params.n_head) {
    return;
  }
  let tid = local_id.x;
  let head_dim = params.head_dim;
  let q_base = q_head * head_dim;

  var is_muted = false;
  if (q_head < 32u) {
    is_muted = ((params.mute_mask_lo >> q_head) & 1u) != 0u;
  } else if (q_head < 64u) {
    is_muted = ((params.mute_mask_hi >> (q_head - 32u)) & 1u) != 0u;
  }
  if (is_muted) {
    for (var d = tid; d < head_dim; d = d + 256u) {
      out[q_base + d] = 0.0;
    }
    return;
  }

  let seq_len = params.seq_len;
  let kv_group = params.n_head / params.n_head_kv;
  let kv_head = q_head / kv_group;
  let kv_dim = params.n_head_kv * head_dim;
  let score_base = q_head * params.max_seq_len;

  // 1. Compute scaled QK^T scores and local max
  var local_max: f32 = -3.402823466e+38;
  for (var t = tid; t < seq_len; t = t + 256u) {
    let k_base = params.layer_kv_offset + t * kv_dim + kv_head * head_dim;
    var dot_val: f32 = 0.0;
    for (var d = 0u; d < head_dim; d = d + 1u) {
      dot_val = dot_val + q[q_base + d] * k_cache[k_base + d];
    }
    let s = dot_val * params.inv_sqrt_d;
    scores[score_base + t] = s;
    if (s > local_max) {
      local_max = s;
    }
  }
  shared_buf[tid] = local_max;
  workgroupBarrier();

  for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
    if (tid < stride) {
      shared_buf[tid] = max(shared_buf[tid], shared_buf[tid + stride]);
    }
    workgroupBarrier();
  }
  let max_score = shared_buf[0];

  // 2. Exponentiate scores and reduce sum
  var local_sum: f32 = 0.0;
  for (var t = tid; t < seq_len; t = t + 256u) {
    let e = exp(scores[score_base + t] - max_score);
    scores[score_base + t] = e;
    local_sum = local_sum + e;
  }
  shared_buf[tid] = local_sum;
  workgroupBarrier();

  for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
    if (tid < stride) {
      shared_buf[tid] = shared_buf[tid] + shared_buf[tid + stride];
    }
    workgroupBarrier();
  }
  let inv_sum = 1.0 / max(shared_buf[0], 1e-12);

  // 3. Weighted sum of V
  for (var d = tid; d < head_dim; d = d + 256u) {
    var acc: f32 = 0.0;
    for (var t = 0u; t < seq_len; t = t + 1u) {
      let w = scores[score_base + t] * inv_sum;
      let v_idx = params.layer_kv_offset + t * kv_dim + kv_head * head_dim + d;
      acc = acc + w * v_cache[v_idx];
    }
    out[q_base + d] = acc;
  }
}
`;

export const WGSL_SWIGLU = /* wgsl */ `
struct ElementwiseParams {
  n: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
};

@group(0) @binding(0) var<uniform> params: ElementwiseParams;
@group(0) @binding(1) var<storage, read> gate: array<f32>;
@group(0) @binding(2) var<storage, read> up: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.n) {
    return;
  }
  let g = gate[i];
  let silu = g / (1.0 + exp(-g));
  out[i] = silu * up[i];
}
`;

export const WGSL_RESIDUAL_ADD = /* wgsl */ `
struct ElementwiseParams {
  n: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
};

@group(0) @binding(0) var<uniform> params: ElementwiseParams;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<storage, read> addend: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.n) {
    return;
  }
  dst[i] = dst[i] + addend[i];
}
`;

export const WGSL_STEER_RESIDUAL = /* wgsl */ `
struct SteerParams {
  n: u32,
  alpha: f32,
  mode: u32,          // 0 = add (h + alpha * v), 1 = abliterate (h - alpha * proj_v(h))
  norm_preserve: u32, // 0 = off, 1 = preserve original L2 norm
  vec_offset: u32,    // element offset into packed steering vector pool
  _p0: u32,
  _p1: u32,
  _p2: u32,
};

@group(0) @binding(0) var<uniform> params: SteerParams;
@group(0) @binding(1) var<storage, read_write> h: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;

var<workgroup> s_h: array<f32, 256>;
var<workgroup> s_v: array<f32, 256>;
var<workgroup> s_dot: array<f32, 256>;
var<workgroup> s_new: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) local_id: vec3<u32>) {
  let tid = local_id.x;
  let n = params.n;
  let v_off = params.vec_offset;

  var lh: f32 = 0.0;
  var lv: f32 = 0.0;
  var ld: f32 = 0.0;
  for (var i = tid; i < n; i = i + 256u) {
    let hi = h[i];
    let vi = v[v_off + i];
    lh = lh + hi * hi;
    lv = lv + vi * vi;
    ld = ld + hi * vi;
  }
  s_h[tid] = lh;
  s_v[tid] = lv;
  s_dot[tid] = ld;
  workgroupBarrier();

  for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
    if (tid < stride) {
      s_h[tid] = s_h[tid] + s_h[tid + stride];
      s_v[tid] = s_v[tid] + s_v[tid + stride];
      s_dot[tid] = s_dot[tid] + s_dot[tid + stride];
    }
    workgroupBarrier();
  }

  let h_norm_sq = s_h[0];
  let v_norm_sq = s_v[0];
  let dot_hv = s_dot[0];
  let proj_coeff = select(0.0, dot_hv / v_norm_sq, v_norm_sq > 1e-12);

  var lnew: f32 = 0.0;
  for (var i = tid; i < n; i = i + 256u) {
    let hi = h[i];
    let vi = v[v_off + i];
    var nh: f32;
    if (params.mode == 0u) {
      nh = hi + params.alpha * vi;
    } else {
      nh = hi - params.alpha * proj_coeff * vi;
    }
    h[i] = nh;
    lnew = lnew + nh * nh;
  }

  if (params.norm_preserve != 0u) {
    s_new[tid] = lnew;
    workgroupBarrier();

    for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
      if (tid < stride) {
        s_new[tid] = s_new[tid] + s_new[tid + stride];
      }
      workgroupBarrier();
    }

    let new_norm_sq = s_new[0];
    if (new_norm_sq > 1e-12 && h_norm_sq > 1e-12) {
      let scale = sqrt(h_norm_sq / new_norm_sq);
      for (var i = tid; i < n; i = i + 256u) {
        h[i] = h[i] * scale;
      }
    }
  }
}
`;

export const WGSL_SHADERS = {
  rmsnorm: WGSL_RMSNORM,
  q8_matvec: WGSL_Q8_MATVEC,
  rope: WGSL_ROPE,
  kv_cache_write: WGSL_KV_CACHE_WRITE,
  attention_gqa: WGSL_ATTENTION_GQA,
  swiglu: WGSL_SWIGLU,
  residual_add: WGSL_RESIDUAL_ADD,
  steer_residual: WGSL_STEER_RESIDUAL,
} as const;

export type WGSLKernelName = keyof typeof WGSL_SHADERS;
