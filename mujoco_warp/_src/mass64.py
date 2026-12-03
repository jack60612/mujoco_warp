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

"""Double precision factorization and backsubstitution of the inertia matrix."""

import warp as wp

from mujoco_warp._src.types import Q_LD_BLOCK_COMPACT, Q_LD_BLOCK_SPARSE
from mujoco_warp._src.types import DeterminismType
from mujoco_warp._src.types import M_SPARSE_FACTOR_BLOCK_MIN
from mujoco_warp._src.warp_util import cache_kernel

@wp.func_native(snippet="""
  double sum = value;
#if defined(__CUDA_ARCH__)
  if (lanes == 32) {
    for (int offset = 16; offset > 0; offset >>= 1) {
      sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
  }
#endif
  return sum;
""")
def _warp_sum64(value: wp.float64, lanes: int) -> wp.float64:
  ...



@wp.kernel
def _factor_owned(elems: wp.array[wp.vec4i], target_elem: wp.array[int], target_adr: wp.array[int],
                  offset: int, long_start: int, serial_threads: int, lanes: int, heavy_min: int,
                  L: wp.array2d[wp.float64]):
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
  start = target_adr[segment]
  if heavy_min > 0 and target_adr[segment + 1] - start > heavy_min:
    return
  total = wp.float64(0.0)
  for j in range(start + lane, target_adr[segment + 1], stride):
    e = elems[target_elem[j]]
    total += L[world, e[1]] * (L[world, e[2]] / L[world, e[3]])
  if thread >= serial_threads:
    total = _warp_sum64(total, lanes)
  if lane == 0:
    adr = elems[target_elem[start]][0]
    L[world, adr] = L[world, adr] - total


@wp.kernel
def _factor_heavy(elems: wp.array[wp.vec4i], target_elem: wp.array[int], target_adr: wp.array[int],
                  heavy: wp.array[int], offset: int, L: wp.array2d[wp.float64]):
  world, group, tid = wp.tid()
  segment = heavy[offset + group]
  start = target_adr[segment]
  total = wp.float64(0.0)
  for j in range(start + tid, target_adr[segment + 1], wp.block_dim()):
    e = elems[target_elem[j]]
    total += L[world, e[1]] * (L[world, e[2]] / L[world, e[3]])
  value = wp.tile_reduce(wp.add, wp.tile(total, preserve_type=True))
  if tid == 0:
    adr = elems[target_elem[start]][0]
    L[world, adr] = L[world, adr] - value[0]

@wp.kernel
def _factor_multipliers(rownnz: wp.array[int], rowadr: wp.array[int], updates: wp.array[wp.vec3i],
                        offset: int, L: wp.array2d[wp.float64]):
  world, i = wp.tid()
  update = updates[offset + i]
  k, adr = update[1], update[2]
  L[world, adr] = L[world, adr] / L[world, rowadr[k] + rownnz[k] - 1]


@wp.kernel
def _factor_diag(rownnz: wp.array[int], rowadr: wp.array[int], L: wp.array2d[wp.float64],
                 D: wp.array2d[wp.float64]):
  world, i = wp.tid()
  D[world, i] = wp.float64(1.0) / L[world, rowadr[i] + rownnz[i] - 1]


@cache_kernel
def _factor_small(size: int):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(rowadr: wp.array[int], blockadr: wp.array[int], M: wp.array2d[wp.float64],
             blocks: wp.array[int], D: wp.array2d[wp.float64], L: wp.array2d[wp.float64]):
    world, block = wp.tid()
    start = blocks[block]
    madr = rowadr[start]
    ladr = blockadr[start]
    if ladr == Q_LD_BLOCK_COMPACT:
      for i in range(wp.static(size)):
        D[world, start + i] = wp.float64(1.0) / M[world, madr + i]
    else:
      for i in range(wp.static(size)):
        value = M[world, madr + i * (i + 1) // 2 + i]
        for k in range(i):
          factor = L[world, ladr + k * size + i]
          value -= factor * factor
        diag = wp.sqrt(value)
        L[world, ladr + i * size + i] = diag
        inv = wp.float64(1.0) / diag
        for j in range(i + 1, size):
          value = M[world, madr + j * (j + 1) // 2 + i]
          for k in range(i):
            value -= L[world, ladr + k * size + i] * L[world, ladr + k * size + j]
          L[world, ladr + i * size + j] = value * inv
  return kernel


@cache_kernel
def _factor_tile(tile):
  size = tile.size
  area = size * size
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(blockadr: wp.array[int], M: wp.array2d[wp.float64], elem: wp.array[int],
             blocks: wp.array[int], L: wp.array2d[wp.float64]):
    world, block = wp.tid()
    idx = wp.tile_load(elem, shape=(area,), offset=(block * area,), storage="shared")
    value = wp.tile_load_indexed(M[world], idx, shape=(area,), storage="shared")
    factor = wp.tile_reshape(value, (size, size))
    wp.tile_cholesky_inplace(factor, fill_mode="upper")
    wp.tile_store(L[world], wp.tile_reshape(factor, (area,)), offset=(blockadr[blocks[block]],))
  return kernel


def factor_m(m, d):
  from mujoco_warp._src import smooth

  factor_blocks(m, d, d.M64, d.qLD64, d.qLDiagInv64)
  if d.qLD64.shape[1] > m.qLD_block_total:
    factor_sparse(m, d, d.M64, d.qLD64[:, m.qLD_block_total:], d.qLDiagInv64, smooth._sparse_layout(m, False))
  wp.launch(_demote(False), dim=d.qLD.shape, inputs=[None, d.qLD64], outputs=[d.qLD])
  wp.launch(_demote(False), dim=d.qLDiagInv.shape, inputs=[None, d.qLDiagInv64], outputs=[d.qLDiagInv])


@wp.kernel
def _promote(y: wp.array2d[float], out: wp.array2d[wp.float64]):
  w, i = wp.tid()
  out[w, i] = wp.float64(y[w, i])


@cache_kernel
def _demote(masked: bool):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(done: wp.array[bool], x: wp.array2d[wp.float64], out: wp.array2d[float]):
    w, i = wp.tid()
    if wp.static(masked):
      if done[w]:
        return
    out[w, i] = float(x[w, i])
  return kernel


@cache_kernel
def _solve_small(size: int, masked: bool, tree_masked: bool):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(treeid: wp.array[int], blockadr: wp.array[int], blocks: wp.array[int],
             D: wp.array2d[wp.float64], L: wp.array2d[wp.float64], y: wp.array2d[wp.float64],
             done: wp.array[bool], active: wp.array2d[int], x: wp.array2d[wp.float64]):
    w, block = wp.tid()
    if wp.static(masked):
      if done[w]:
        return
    start = blocks[block]
    if wp.static(tree_masked):
      if active[w, treeid[start]] == 0:
        for i in range(wp.static(size)):
          x[w, start + i] = wp.float64(0.0)
        return
    adr = blockadr[start]
    if adr == Q_LD_BLOCK_COMPACT:
      for i in range(wp.static(size)):
        x[w, start + i] = D[w, start + i] * y[w, start + i]
    else:
      for i in range(wp.static(size)):
        value = y[w, start + i]
        for k in range(i):
          value -= L[w, adr + k * size + i] * x[w, start + k]
        x[w, start + i] = value / L[w, adr + i * size + i]
      for n in range(wp.static(size)):
        i = size - n - 1
        value = x[w, start + i]
        for k in range(i + 1, size):
          value -= L[w, adr + i * size + k] * x[w, start + k]
        x[w, start + i] = value / L[w, adr + i * size + i]
  return kernel


@cache_kernel
def _solve_tile(tile, masked: bool, tree_masked: bool):
  size = tile.size
  area = size * size
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(treeid: wp.array[int], blockadr: wp.array[int], blocks: wp.array[int],
             L: wp.array2d[wp.float64], y: wp.array2d[wp.float64], done: wp.array[bool],
             active: wp.array2d[int], x: wp.array2d[wp.float64]):
    w, block = wp.tid()
    if wp.static(masked):
      if done[w]:
        return
    start = blocks[block]
    if wp.static(tree_masked):
      if active[w, treeid[start]] == 0:
        wp.tile_store(x[w], wp.tile_zeros(shape=(size,), dtype=wp.float64), offset=(start,))
        return
    factor = wp.tile_reshape(wp.tile_load(L[w], shape=(area,), offset=(blockadr[start],)), (size, size))
    rhs = wp.tile_load(y[w], shape=(size,), offset=(start,))
    sol = wp.tile_cholesky_solve(factor, rhs, fill_mode="upper")
    wp.tile_store(x[w], sol, offset=(start,))
  return kernel


@cache_kernel
def _solve_sparse(nv: int, nlevels: int, masked: bool, tree_masked: bool):
  @wp.func_native(snippet="WP_TILE_SYNC();")
  def sync():
    pass
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(blockadr: wp.array[int], L: wp.array2d[wp.float64], D: wp.array2d[wp.float64],
             updates: wp.array[wp.vec3i], target_update: wp.array[int], target_adr: wp.array[int],
             offsets: wp.array[int], y: wp.array2d[wp.float64], done: wp.array[bool],
             active: wp.array[int], x: wp.array2d[wp.float64]):
    w, tid = wp.tid()
    width = wp.block_dim()
    if wp.static(masked):
      if done[w]:
        return
    if wp.static(tree_masked):
      if active[w] == 0:
        for i in range(tid, wp.static(nv), width):
          if blockadr[i] == Q_LD_BLOCK_SPARSE:
            x[w, i] = wp.float64(0.0)
        return
    for i in range(tid, wp.static(nv), width):
      if blockadr[i] == Q_LD_BLOCK_SPARSE:
        x[w, i] = y[w, i]
    sync()
    for n in range(wp.static(nlevels)):
      level = wp.static(nlevels) - 1 - n
      for segment in range(offsets[level] + tid, offsets[level + 1], width):
        begin = target_adr[segment]
        target = updates[target_update[begin]][0]
        total = wp.float64(0.0)
        for j in range(begin, target_adr[segment + 1]):
          update = updates[target_update[j]]
          total += L[w, update[2]] * x[w, update[1]]
        x[w, target] = x[w, target] - total
      sync()
    for i in range(tid, wp.static(nv), width):
      if blockadr[i] == Q_LD_BLOCK_SPARSE:
        x[w, i] = x[w, i] * D[w, i]
    sync()
    for level in range(wp.static(nlevels)):
      group = wp.static(nlevels) + level
      for segment in range(offsets[group] + tid, offsets[group + 1], width):
        begin = target_adr[segment]
        target = updates[target_update[begin]][1]
        total = wp.float64(0.0)
        for j in range(begin, target_adr[segment + 1]):
          update = updates[target_update[j]]
          total += L[w, update[2]] * x[w, update[0]]
        x[w, target] = x[w, target] - total
      sync()
  return kernel


@cache_kernel
def _subtree_init(masked: bool, tree_masked: bool):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(blockadr: wp.array[int], y: wp.array2d[wp.float64], done: wp.array[bool],
             active: wp.array[int], x: wp.array2d[wp.float64]):
    w, i = wp.tid()
    if wp.static(masked):
      if done[w]:
        return
    if blockadr[i] == Q_LD_BLOCK_SPARSE:
      if wp.static(tree_masked):
        if active[w] == 0:
          x[w, i] = wp.float64(0.0)
          return
      x[w, i] = y[w, i]
  return kernel


@cache_kernel
def _subtree_phase(nv: int, nlevels: int, phase: int, masked: bool, tree_masked: bool):
  @wp.func_native(snippet="WP_TILE_SYNC();")
  def sync():
    pass
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(updates: wp.array[wp.vec3i], offsets: wp.array[int], blockadr: wp.array[int],
             L: wp.array2d[wp.float64], D: wp.array2d[wp.float64], done: wp.array[bool],
             active: wp.array[int], trunk: int, x: wp.array2d[wp.float64]):
    w, block, tid = wp.tid()
    width = wp.block_dim()
    if wp.static(masked):
      if done[w]:
        return
    if wp.static(tree_masked):
      if active[w] == 0:
        return
    if wp.static(phase == 1):
      block = trunk
    if wp.static(phase != 2):
      for n in range(wp.static(nlevels)):
        level = wp.static(nlevels) - 1 - n
        start = offsets[block * (wp.static(nlevels) + 1) + level]
        end = offsets[block * (wp.static(nlevels) + 1) + level + 1]
        if start != end:
          for j in range(start + tid, end, width):
            u = updates[j]
            wp.atomic_sub(x[w], u[0], L[w, u[2]] * x[w, u[1]])
          sync()
    if wp.static(phase == 1):
      for i in range(tid, wp.static(nv), width):
        if blockadr[i] == Q_LD_BLOCK_SPARSE:
          x[w, i] *= D[w, i]
      sync()
    if wp.static(phase != 0):
      for level in range(wp.static(nlevels)):
        start = offsets[block * (wp.static(nlevels) + 1) + level]
        end = offsets[block * (wp.static(nlevels) + 1) + level + 1]
        if start != end:
          for j in range(start + tid, end, width):
            u = updates[j]
            wp.atomic_sub(x[w], u[1], L[w, u[2]] * x[w, u[0]])
          sync()
  return kernel


def _launch_sparse(m, d, factor, diag, rhs, out, layout, done, sparse_active):
  masked, tree_masked = done is not None, sparse_active is not None
  phase = _subtree_phase(m.nv, layout.nlevels, 0, masked, tree_masked)
  owned = bool(m.opt.deterministic & DeterminismType.ATOMICS) or (
    phase.module.options["deterministic"] != wp.DeterministicMode.NOT_GUARANTEED
  )
  if wp.get_device().is_cuda and layout.subtree_count and not owned:
    wp.launch(_subtree_init(masked, tree_masked), dim=(d.nworld, m.nv),
              inputs=[layout.block_adr, rhs, done, sparse_active], outputs=[out])
    for phase_id, blocks, width in ((0, layout.subtree_count, 256), (1, 1, 1024), (2, layout.subtree_count, 256)):
      wp.launch(_subtree_phase(m.nv, layout.nlevels, phase_id, masked, tree_masked),
                dim=(d.nworld, blocks, width),
                inputs=[layout.subtree_updates, layout.subtree_offsets, layout.block_adr, factor, diag,
                        done, sparse_active, layout.subtree_count], outputs=[out], block_dim=width)
  else:
    width = m.block_dim.solve_LD_sparse_fused if wp.get_device().is_cuda else 1
    wp.launch(_solve_sparse(m.nv, layout.nlevels, masked, tree_masked), dim=(d.nworld, width),
              inputs=[layout.block_adr, factor, diag, layout.all_updates, layout.solve_target_update,
                      layout.solve_target_adr, layout.solve_target_offsets, rhs, done, sparse_active],
              outputs=[out], block_dim=width)


def solve_m(m, d, x, y, done=None, tree_active=None, sparse_active=None):
  from mujoco_warp._src import smooth

  solve_blocks_and_sparse(m, d, d.qLD64, d.qLDiagInv64, x, y, smooth._sparse_layout(m, False),
                          done=done, tree_active=tree_active, sparse_active=sparse_active)


@cache_kernel
def _solve_batched_block(size: int, masked: bool):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(blockadr: wp.array[int], blocks: wp.array[int], D: wp.array2d[wp.float64],
             L: wp.array2d[wp.float64], y: wp.array3d[float], mask: wp.array[bool],
             x: wp.array3d[wp.float64]):
    w, r, block = wp.tid()
    if wp.static(masked):
      if not mask[w]:
        return
    start = blocks[block]
    adr = blockadr[start]
    if adr == Q_LD_BLOCK_COMPACT:
      for i in range(wp.static(size)):
        x[w, r, start + i] = D[w, start + i] * wp.float64(y[w, r, start + i])
    else:
      for i in range(wp.static(size)):
        value = wp.float64(y[w, r, start + i])
        for k in range(i):
          value -= L[w, adr + k * size + i] * x[w, r, start + k]
        x[w, r, start + i] = value / L[w, adr + i * size + i]
      for n in range(wp.static(size)):
        i = size - n - 1
        value = x[w, r, start + i]
        for k in range(i + 1, size):
          value -= L[w, adr + i * size + k] * x[w, r, start + k]
        x[w, r, start + i] = value / L[w, adr + i * size + i]
  return kernel


@cache_kernel
def _solve_batched_sparse(nv: int, nlevels: int, masked: bool):
  @wp.func_native(snippet="WP_TILE_SYNC();")
  def sync():
    pass
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(blockadr: wp.array[int], L: wp.array2d[wp.float64], D: wp.array2d[wp.float64],
             updates: wp.array[wp.vec3i], target_update: wp.array[int], target_adr: wp.array[int],
             offsets: wp.array[int], y: wp.array3d[float], mask: wp.array[bool],
             x: wp.array3d[wp.float64]):
    w, r, tid = wp.tid()
    width = wp.block_dim()
    if wp.static(masked):
      if not mask[w]:
        return
    for i in range(tid, wp.static(nv), width):
      if blockadr[i] == Q_LD_BLOCK_SPARSE:
        x[w, r, i] = wp.float64(y[w, r, i])
    sync()
    for n in range(wp.static(nlevels)):
      level = wp.static(nlevels) - 1 - n
      for segment in range(offsets[level] + tid, offsets[level + 1], width):
        begin = target_adr[segment]
        target = updates[target_update[begin]][0]
        total = wp.float64(0.0)
        for j in range(begin, target_adr[segment + 1]):
          update = updates[target_update[j]]
          total += L[w, update[2]] * x[w, r, update[1]]
        x[w, r, target] = x[w, r, target] - total
      sync()
    for i in range(tid, wp.static(nv), width):
      if blockadr[i] == Q_LD_BLOCK_SPARSE:
        x[w, r, i] = x[w, r, i] * D[w, i]
    sync()
    for level in range(wp.static(nlevels)):
      group = wp.static(nlevels) + level
      for segment in range(offsets[group] + tid, offsets[group + 1], width):
        begin = target_adr[segment]
        target = updates[target_update[begin]][1]
        total = wp.float64(0.0)
        for j in range(begin, target_adr[segment + 1]):
          update = updates[target_update[j]]
          total += L[w, update[2]] * x[w, r, update[0]]
        x[w, r, target] = x[w, r, target] - total
      sync()
  return kernel


@cache_kernel
def _demote_batched(masked: bool):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(mask: wp.array[bool], x: wp.array3d[wp.float64], out: wp.array3d[float]):
    w, r, i = wp.tid()
    if wp.static(masked):
      if not mask[w]:
        return
    out[w, r, i] = float(x[w, r, i])
  return kernel


def solve_m_batched(m, d, x, y, workspace, world_mask=None):
  masked = world_mask is not None
  nrhs = y.shape[1]
  for tile in m.M_tiles:
    wp.launch(_solve_batched_block(tile.size, masked), dim=(d.nworld, nrhs, tile.adr.size),
              inputs=[m.qLD_block_adr, tile.adr, d.qLDiagInv64, d.qLD64, y, world_mask],
              outputs=[workspace], block_dim=m.block_dim.small_cholesky)
  if d.qLD64.shape[1] > m.qLD_block_total:
    width = m.block_dim.solve_LD_sparse_fused if wp.get_device().is_cuda else 1
    wp.launch(_solve_batched_sparse(m.nv, len(m.qLD_updates), masked), dim=(d.nworld, nrhs, width),
              inputs=[m.qLD_block_adr, d.qLD64[:, m.qLD_block_total:], d.qLDiagInv64,
                      m.qLD_all_updates, m.qLD_solve_target_update, m.qLD_solve_target_adr,
                      m.qLD_solve_target_offsets, y, world_mask], outputs=[workspace], block_dim=width)
  wp.launch(_demote_batched(masked), dim=(d.nworld, nrhs, m.nv),
            inputs=[world_mask, workspace], outputs=[x])


def factor_sparse(m, d, matrix, factor, diag, layout):
  wp.copy(factor, matrix)
  levels = layout.levels_host
  targets = layout.targets_host
  targets_long = layout.targets_long_host
  heavy = wp.get_device().is_cuda and layout.factor_target_adr is m.efm_qH_factor_target_adr
  lanes = 32 if wp.get_device().is_cuda else 1
  for level in reversed(range(len(levels) - 1)):
    serial = -(-(targets_long[level] - targets[level]) // lanes) * lanes
    threads = serial + lanes * (targets[level + 1] - targets_long[level])
    wp.launch(_factor_owned, dim=(d.nworld, threads),
              inputs=[layout.factor_elem, layout.factor_target_elem, layout.factor_target_adr, targets[level],
                      targets_long[level], serial, lanes,
                      M_SPARSE_FACTOR_BLOCK_MIN if heavy else 0], outputs=[factor])
    if heavy:
      first, end = m.efm_qH_factor_heavy_offsets_host[level:level + 2]
      if end > first:
        wp.launch_tiled(_factor_heavy, dim=(d.nworld, end - first),
                        inputs=[layout.factor_elem, layout.factor_target_elem, layout.factor_target_adr,
                                m.efm_qH_factor_heavy, first], outputs=[factor], block_dim=256)
    wp.launch(_factor_multipliers, dim=(d.nworld, levels[level + 1] - levels[level]),
              inputs=[layout.rownnz, layout.rowadr, layout.all_updates, levels[level]], outputs=[factor])
  wp.launch(_factor_diag, dim=(d.nworld, m.nv), inputs=[layout.rownnz, layout.rowadr, factor], outputs=[diag])


def factor_effective(m, d, matrix, factor, diag, layout):
  """Factor the coupled effective metric and return whether its inverse is ready."""
  if (getattr(d, "_tree_mass_workspace", None) is not None
      and m.efm_inverse_offsets_host and d.efm_inverse64.shape[1]):
    from mujoco_warp._src import tree_mass

    tree_mass.factor(m, d, factor, diag)
    return True
  factor_sparse(m, d, matrix, factor, diag, layout)
  return False


def factor_blocks(m, d, matrix, factor, diag):
  for tile in m.M_tiles:
    if tile.elemid.size == 0:
      wp.launch(_factor_small(tile.size), dim=(d.nworld, tile.adr.size),
                inputs=[m.M_rowadr, m.qLD_block_adr, matrix, tile.adr],
                outputs=[diag, factor], block_dim=m.block_dim.small_cholesky)
    else:
      wp.launch_tiled(_factor_tile(tile), dim=(d.nworld, tile.adr.size),
                      inputs=[m.qLD_block_adr, matrix, tile.elemid, tile.adr], outputs=[factor],
                      block_dim=m.block_dim.cholesky_factorize)


@wp.func_native(snippet="WP_TILE_SYNC();")
def _inverse_sync():
  ...


@wp.kernel
def _inverse_build(start: int, groups: wp.array[wp.vec3i], rowadr: wp.array[int],
                   rownnz: wp.array[int], colind: wp.array[int], factor: wp.array2d[wp.float64],
                   inverse: wp.array2d[wp.float64]):
  group, tid = wp.tid()
  nodes = groups[start + group]
  for r in range(3):
    i = nodes[r]
    if i >= 0:
      for j in range(tid, rownnz[i], wp.block_dim()):
        p = rowadr[i] + j
        if colind[p] == i:
          inverse[0, p] = wp.float64(1.0)
        else:
          total = wp.float64(0.0)
          for q in range(p, rowadr[i] + rownnz[i] - 1):
            k = colind[q]
            total += factor[0, q] * inverse[0, rowadr[k] + j]
          inverse[0, p] = -total
    _inverse_sync()


@cache_kernel
def _inverse_transpose(masked: bool, tree_masked: bool):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(colptr: wp.array[int], colrow: wp.array[int], perm: wp.array[int],
             inverse: wp.array2d[wp.float64], y: wp.array2d[float], diag: wp.array2d[wp.float64],
             done: wp.array[bool], active: wp.array[int], mid: wp.array2d[wp.float64]):
    row, lane = wp.tid()
    if wp.static(masked):
      if done[0]:
        return
    if wp.static(tree_masked):
      if active[0] == 0:
        if lane == 0:
          mid[0, row] = wp.float64(0.0)
        return
    total = wp.float64(0.0)
    for j in range(colptr[row] + lane, colptr[row + 1], 32):
      total += inverse[0, perm[j]] * wp.float64(y[0, colrow[j]])
    total = _warp_sum64(total, 32)
    if lane == 0:
      mid[0, row] = total * diag[0, row]
  return kernel


@cache_kernel
def _inverse_forward(masked: bool):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(rowadr: wp.array[int], rownnz: wp.array[int], colind: wp.array[int],
             inverse: wp.array2d[wp.float64], mid: wp.array2d[wp.float64], done: wp.array[bool],
             out: wp.array2d[float]):
    row, lane = wp.tid()
    if wp.static(masked):
      if done[0]:
        return
    total = wp.float64(0.0)
    for j in range(rowadr[row] + lane, rowadr[row] + rownnz[row], 32):
      total += inverse[0, j] * mid[0, colind[j]]
    total = _warp_sum64(total, 32)
    if lane == 0:
      out[0, row] = wp.float32(total)
  return kernel


def factor_inverse(m, d):
  # Each group is a non-branching chain of up to three rows. A block
  # completes the shallower row before its descendants read it.
  offsets = m.efm_inverse_offsets_host
  for start, end in zip(offsets[:-1], offsets[1:]):
    wp.launch_tiled(_inverse_build, dim=end - start,
                    inputs=[start, m.efm_inverse_groups, m.efm_qH_rowadr, m.efm_qH_rownnz,
                            m.efm_qH_colind, d.efm_qHLD64], outputs=[d.efm_inverse64], block_dim=128)


def solve_inverse(m, d, x, y, done, sparse_active):
  wp.launch(_inverse_transpose(done is not None, sparse_active is not None), dim=(m.nv, 32),
            inputs=[m.efm_inverse_colptr, m.efm_inverse_colrow, m.efm_inverse_perm, d.efm_inverse64,
                    y, d.qHDiagInv64, done, sparse_active], outputs=[d.solve_m64_rhs], block_dim=32)
  wp.launch(_inverse_forward(done is not None), dim=(m.nv, 32),
            inputs=[m.efm_qH_rowadr, m.efm_qH_rownnz, m.efm_qH_colind, d.efm_inverse64, d.solve_m64_rhs,
                    done], outputs=[x], block_dim=32)


def solve_sparse(m, d, factor, diag, x, y, layout, done=None, sparse_active=None):
  masked = done is not None
  rhs, out = d.solve_m64_rhs, d.solve_m64_x
  wp.launch(_promote, dim=(d.nworld, m.nv), inputs=[y], outputs=[rhs])
  _launch_sparse(m, d, factor, diag, rhs, out, layout, done, sparse_active)
  wp.launch(_demote(masked), dim=(d.nworld, m.nv), inputs=[done, out], outputs=[x])


def solve_blocks_and_sparse(m, d, factor, diag, x, y, layout, done=None, tree_active=None, sparse_active=None):
  masked, tree_masked = done is not None, tree_active is not None
  rhs, out = d.solve_m64_rhs, d.solve_m64_x
  wp.launch(_promote, dim=(d.nworld, m.nv), inputs=[y], outputs=[rhs])
  for tile in m.M_tiles:
    args = [m.dof_treeid, m.qLD_block_adr, tile.adr]
    if tile.elemid.size == 0:
      wp.launch(_solve_small(tile.size, masked, tree_masked), dim=(d.nworld, tile.adr.size),
                inputs=args + [diag, factor, rhs, done, tree_active], outputs=[out],
                block_dim=m.block_dim.small_cholesky)
    else:
      width = m.block_dim.cholesky_solve if tile.size <= 40 else 32
      wp.launch_tiled(_solve_tile(tile, masked, tree_masked), dim=(d.nworld, tile.adr.size),
                      inputs=args + [factor, rhs, done, tree_active], outputs=[out], block_dim=width)
  if factor.shape[1] > m.qLD_block_total:
    _launch_sparse(m, d, factor[:, m.qLD_block_total:], diag, rhs, out, layout, done, sparse_active)
  wp.launch(_demote(masked), dim=(d.nworld, m.nv), inputs=[done, out], outputs=[x])
