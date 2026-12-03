# Copyright 2026 The Newton Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""CUDA two-float sparse LDL for the effective metric.

The two components carry approximately 48 significand bits, not full FP64.
Tree qualification must compare this factor and its solves with native FP64.
"""

import warp as wp

from mujoco_warp._src.types import M_SPARSE_FACTOR_BLOCK_MIN, OverflowType

# An exact power-of-two change of units gives small coupling products room
# for their rounding-error component. Undo it on D only; L is scale invariant.
# Range guards still reject matrices too large or small for this representation.
_MATRIX_SCALE = 18446744073709551616.0  # 2**64


@wp.func_native(snippet="""
#if defined(__CUDA_ARCH__)
  float s = __fadd_rn(a[0], b[0]);
  float v = __fsub_rn(s, a[0]);
  float e = __fadd_rn(__fadd_rn(__fsub_rn(a[0], __fsub_rn(s, v)), __fsub_rn(b[0], v)),
                      __fadd_rn(a[1], b[1]));
  float h = __fadd_rn(s, e);
  float l = __fsub_rn(e, __fsub_rn(h, s));
#else
  float s = a[0] + b[0];
  float v = s - a[0];
  float e = ((a[0] - (s - v)) + (b[0] - v)) + (a[1] + b[1]);
  float h = s + e;
  float l = e - (h - s);
#endif
  if (!isfinite(h) || !isfinite(l) || (h != 0.0f && fabsf(h) < 1.1754943508222875e-38f) ||
      (l != 0.0f && fabsf(l) < 1.1754943508222875e-38f))
    return wp::vec_t<2, float>(wp::cast<float>(0x7fc00000), wp::cast<float>(0x7fc00000));
  return wp::vec_t<2, float>(h, l);
""")
def _add(a: wp.vec2, b: wp.vec2) -> wp.vec2:
  ...


@wp.func_native(snippet="""
#if defined(__CUDA_ARCH__)
  float p = __fmul_rn(a[0], b[0]);
#else
  float p = a[0] * b[0];
#endif
  // Two-float compensation needs a normal rounding error, not just a normal product.
  if (a[0] != 0.0f && b[0] != 0.0f && (!isfinite(p) || fabsf(p) < 1.9721522630525295e-31f))
    return wp::vec_t<2, float>(wp::cast<float>(0x7fc00000), wp::cast<float>(0x7fc00000));
#if defined(__CUDA_ARCH__)
  float e = __fmaf_rn(a[0], b[0], -p);
  e = __fmaf_rn(a[0], b[1], e);
  e = __fmaf_rn(a[1], b[0], e);
  float h = __fadd_rn(p, e);
  float l = __fsub_rn(e, __fsub_rn(h, p));
#else
  float e = fmaf(a[0], b[0], -p);
  e = fmaf(a[0], b[1], e);
  e = fmaf(a[1], b[0], e);
  float h = p + e;
  float l = e - (h - p);
#endif
  if (!isfinite(h) || !isfinite(l) || (h != 0.0f && fabsf(h) < 1.1754943508222875e-38f) ||
      (l != 0.0f && fabsf(l) < 1.1754943508222875e-38f))
    return wp::vec_t<2, float>(wp::cast<float>(0x7fc00000), wp::cast<float>(0x7fc00000));
  return wp::vec_t<2, float>(h, l);
""")
def _mul(a: wp.vec2, b: wp.vec2) -> wp.vec2:
  ...


@wp.func
def _sub(a: wp.vec2, b: wp.vec2) -> wp.vec2:
  return _add(a, wp.vec2(-b[0], -b[1]))


@wp.func
def _div(a: wp.vec2, b: wp.vec2) -> wp.vec2:
  q = a[0] / b[0]
  if not wp.isfinite(q) or (a[0] != 0.0 and (q == 0.0 or wp.abs(q) < 1.1754943508222875e-38)):
    return wp.vec2(wp.nan, wp.nan)
  residual = _sub(a, _mul(b, wp.vec2(q, 0.0)))
  correction = (residual[0] + residual[1]) / b[0]
  if (not wp.isfinite(correction)
      or (correction == 0.0 and (residual[0] != 0.0 or residual[1] != 0.0))
      or (correction != 0.0 and wp.abs(correction) < 1.1754943508222875e-38)):
    return wp.vec2(wp.nan, wp.nan)
  return _add(wp.vec2(q, 0.0), wp.vec2(correction, 0.0))


@wp.func_native(snippet="""
#if defined(__CUDA_ARCH__)
  for (int offset = 16; offset > 0; offset >>= 1) {
    wp::vec_t<2, float> b(__shfl_down_sync(0xffffffffu, a[0], offset),
                          __shfl_down_sync(0xffffffffu, a[1], offset));
    float s = __fadd_rn(a[0], b[0]);
    float v = __fsub_rn(s, a[0]);
    float e = __fadd_rn(__fadd_rn(__fsub_rn(a[0], __fsub_rn(s, v)), __fsub_rn(b[0], v)),
                        __fadd_rn(a[1], b[1]));
    float h = __fadd_rn(s, e);
    a = wp::vec_t<2, float>(h, __fsub_rn(e, __fsub_rn(h, s)));
    if (!isfinite(a[0]) || !isfinite(a[1]) ||
        (a[0] != 0.0f && fabsf(a[0]) < 1.1754943508222875e-38f) ||
        (a[1] != 0.0f && fabsf(a[1]) < 1.1754943508222875e-38f))
      a = wp::vec_t<2, float>(wp::cast<float>(0x7fc00000), wp::cast<float>(0x7fc00000));
  }
#endif
  return a;
""")
def _warp_sum(a: wp.vec2) -> wp.vec2:
  ...


@wp.kernel
def _split(matrix: wp.array2d[wp.float64], factor: wp.array2d[wp.vec2]):
  world, i = wp.tid()
  value = matrix[world, i] * wp.float64(wp.static(_MATRIX_SCALE))
  hi = float(value)
  tail = value - wp.float64(hi)
  lo = float(tail)
  if (not wp.isfinite(hi) or not wp.isfinite(lo)
      or (value != wp.float64(0.0) and (hi == 0.0 or wp.abs(hi) < 1.9721522630525295e-31))
      or (tail != wp.float64(0.0) and (lo == 0.0 or wp.abs(lo) < 1.1754943508222875e-38))):
    hi = wp.nan
  factor[world, i] = wp.vec2(hi, lo)


@wp.kernel
def _owned(
  elems: wp.array[wp.vec4i], targets: wp.array[int], offsets: wp.array[int],
  offset: int, long_start: int, serial_threads: int, lanes: int,
  factor: wp.array2d[wp.vec2],
):
  world, thread = wp.tid()
  segment = offset + thread
  lane = int(0)
  stride = int(1)
  if thread < serial_threads:
    if segment >= long_start:
      return
  else:
    segment = long_start + (thread - serial_threads) // lanes
    lane = (thread - serial_threads) % lanes
    stride = lanes
  start = offsets[segment]
  if offsets[segment + 1] - start > wp.static(M_SPARSE_FACTOR_BLOCK_MIN):
    return
  total = wp.vec2(0.0, 0.0)
  for j in range(start + lane, offsets[segment + 1], stride):
    e = elems[targets[j]]
    total = _add(total, _mul(factor[world, e[1]], _div(factor[world, e[2]], factor[world, e[3]])))
  if thread >= serial_threads:
    total = _warp_sum(total)
  if lane == 0:
    adr = elems[targets[start]][0]
    factor[world, adr] = _sub(factor[world, adr], total)


@wp.kernel
def _heavy(
  elems: wp.array[wp.vec4i], targets: wp.array[int], offsets: wp.array[int],
  heavy: wp.array[int], offset: int, factor: wp.array2d[wp.vec2],
):
  world, group, tid = wp.tid()
  segment = heavy[offset + group]
  start = offsets[segment]
  total = wp.vec2(0.0, 0.0)
  for j in range(start + tid, offsets[segment + 1], wp.block_dim()):
    e = elems[targets[j]]
    total = _add(total, _mul(factor[world, e[1]], _div(factor[world, e[2]], factor[world, e[3]])))
  value = wp.tile_reduce(_add, wp.tile(total, preserve_type=True))
  if tid == 0:
    adr = elems[targets[start]][0]
    factor[world, adr] = _sub(factor[world, adr], value[0])


@wp.kernel
def _multipliers(
  rownnz: wp.array[int], rowadr: wp.array[int], updates: wp.array[wp.vec3i], offset: int,
  factor: wp.array2d[wp.vec2],
):
  world, i = wp.tid()
  update = updates[offset + i]
  k, adr = update[1], update[2]
  factor[world, adr] = _div(factor[world, adr], factor[world, rowadr[k] + rownnz[k] - 1])


@wp.kernel
def _join(factor: wp.array2d[wp.vec2], overflow: wp.array[int], out: wp.array2d[wp.float64]):
  world, i = wp.tid()
  value = factor[world, i]
  if not wp.isfinite(value[0]) or not wp.isfinite(value[1]):
    old = wp.atomic_or(overflow, world, wp.static(OverflowType.MASS_FACTOR_RANGE))
    if old & wp.static(OverflowType.MASS_FACTOR_RANGE) == 0:
      wp.printf("Two-float effective mass factor exceeded its numeric range in world %d\n", world)
  out[world, i] = wp.float64(value[0]) + wp.float64(value[1])


@wp.kernel
def _diagonal(
  rownnz: wp.array[int], rowadr: wp.array[int], factor: wp.array2d[wp.float64],
  overflow: wp.array[int], diag: wp.array2d[wp.float64],
):
  world, i = wp.tid()
  adr = rowadr[i] + rownnz[i] - 1
  pivot = factor[world, adr] / wp.float64(wp.static(_MATRIX_SCALE))
  if not wp.isfinite(pivot) or pivot <= wp.float64(0.0):
    old = wp.atomic_or(overflow, world, wp.static(OverflowType.MASS_FACTOR_RANGE))
    if old & wp.static(OverflowType.MASS_FACTOR_RANGE) == 0:
      wp.printf("Two-float effective mass factor has an invalid pivot in world %d\n", world)
  factor[world, adr] = pivot
  diag[world, i] = wp.float64(1.0) / pivot


def factor_sparse(m, d, matrix, factor, diag, layout):
  """Factor the effective metric in place, then restore its double storage view."""
  pair = factor.view(wp.vec2)
  wp.launch(_split, dim=pair.shape, inputs=[matrix], outputs=[pair])
  levels = layout.levels_host
  targets = layout.targets_host
  long_targets = layout.targets_long_host
  for level in reversed(range(len(levels) - 1)):
    serial = -(-(long_targets[level] - targets[level]) // 32) * 32
    threads = serial + 32 * (targets[level + 1] - long_targets[level])
    wp.launch(_owned, dim=(d.nworld, threads),
              inputs=[layout.factor_elem, layout.factor_target_elem, layout.factor_target_adr,
                      targets[level], long_targets[level], serial, 32], outputs=[pair])
    first, end = m.efm_qH_factor_heavy_offsets_host[level:level + 2]
    if end > first:
      wp.launch_tiled(_heavy, dim=(d.nworld, end - first),
                      inputs=[layout.factor_elem, layout.factor_target_elem, layout.factor_target_adr,
                              m.efm_qH_factor_heavy, first], outputs=[pair], block_dim=256)
    wp.launch(_multipliers, dim=(d.nworld, levels[level + 1] - levels[level]),
              inputs=[layout.rownnz, layout.rowadr, layout.all_updates, levels[level]], outputs=[pair])
  wp.launch(_join, dim=pair.shape, inputs=[pair, d.overflow], outputs=[factor])
  wp.launch(_diagonal, dim=(d.nworld, m.nv),
            inputs=[layout.rownnz, layout.rowadr, factor, d.overflow], outputs=[diag])
