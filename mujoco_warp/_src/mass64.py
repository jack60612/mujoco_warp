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

"""Double-precision mass and effective-metric factors on the native v4 layouts."""

import warp as wp

from mujoco_warp._src.types import Q_LD_BLOCK_COMPACT
from mujoco_warp._src.types import Q_LD_BLOCK_SPARSE
from mujoco_warp._src.types import DeterminismType
from mujoco_warp._src.types import EnableBit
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


@wp.func_native(snippet="WP_TILE_SYNC();")
def _sync():
  ...


def _serial_atomics(m):
  """Use one lane when either MJWarp or Warp requests deterministic atomics."""
  return bool(m.opt.deterministic & DeterminismType.ATOMICS) or (
    wp.config.deterministic != wp.DeterministicMode.NOT_GUARANTEED
  )


@cache_kernel
def _demote(masked: bool):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(done: wp.array[bool], source: wp.array2d[wp.float64], out: wp.array2d[float]):
    w, i = wp.tid()
    if wp.static(masked):
      if done[w]:
        return
    out[w, i] = float(source[w, i])
  return kernel


@wp.kernel
def _promote(source: wp.array2d[float], out: wp.array2d[wp.float64]):
  w, i = wp.tid()
  out[w, i] = wp.float64(source[w, i])


@cache_kernel
def _factor_small(size: int, enable_sleep: bool):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    treeid: wp.array[int], rowadr: wp.array[int], blockadr: wp.array[int], matrix: wp.array2d[wp.float64],
    awake: wp.array2d[int], blocks: wp.array[int], diag: wp.array2d[wp.float64], factor: wp.array2d[wp.float64],
  ):
    w, block = wp.tid()
    start = blocks[block]
    if wp.static(enable_sleep):
      if awake[w, treeid[start]] == 0:
        return
    madr = rowadr[start]
    ladr = blockadr[start]
    if ladr == Q_LD_BLOCK_COMPACT:
      for i in range(wp.static(size)):
        diag[w, start + i] = wp.float64(1.0) / matrix[w, madr + i]
    else:
      for i in range(wp.static(size)):
        value = matrix[w, madr + i * (i + 1) // 2 + i]
        for k in range(i):
          v = factor[w, ladr + k * size + i]
          value -= v * v
        pivot = wp.sqrt(value)
        factor[w, ladr + i * size + i] = pivot
        inv = wp.float64(1.0) / pivot
        for j in range(i + 1, size):
          value = matrix[w, madr + j * (j + 1) // 2 + i]
          for k in range(i):
            value -= factor[w, ladr + k * size + i] * factor[w, ladr + k * size + j]
          factor[w, ladr + i * size + j] = value * inv
  return kernel


@cache_kernel
def _factor_tile(tile, enable_sleep: bool):
  size = tile.size
  area = size * size

  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    treeid: wp.array[int], blockadr: wp.array[int], matrix: wp.array2d[wp.float64], awake: wp.array2d[int],
    elem: wp.array[int], blocks: wp.array[int], factor: wp.array2d[wp.float64],
  ):
    w, block = wp.tid()
    start = blocks[block]
    if wp.static(enable_sleep):
      if awake[w, treeid[start]] == 0:
        return
    idx = wp.tile_load(elem, shape=(area,), offset=(block * area,), storage="shared")
    value = wp.tile_load_indexed(matrix[w], idx, shape=(area,), storage="shared")
    L = wp.tile_reshape(value, (size, size))
    wp.tile_cholesky_inplace(L, fill_mode="upper")
    wp.tile_store(factor[w], wp.tile_reshape(L, (area,)), offset=(blockadr[start],))
  return kernel


@cache_kernel
def _factor_native_sparse(enable_sleep: bool):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    treeid: wp.array[int], rownnz: wp.array[int], rowadr: wp.array[int], subtreenum: wp.array[int],
    level_adr: wp.array[int], pair_adr: wp.array[int], pairs: wp.array[wp.vec2i],
    matrix: wp.array2d[wp.float64], awake: wp.array2d[int],
    factor: wp.array2d[wp.float64], diag: wp.array2d[wp.float64],
  ):
    w, blockid, tid = wp.tid()
    block = wp.block_dim()
    level_beg = level_adr[blockid]
    level_end = level_adr[blockid + 1] - 1
    if wp.static(enable_sleep):
      root = pairs[pair_adr[level_beg]][0]
      if awake[w, treeid[root]] == 0:
        return
    for adr in range(level_end - 1, level_beg - 1, -1):
      level = adr - level_beg
      beg = pair_adr[adr]
      count = pair_adr[adr + 1] - beg
      if count <= 6:
        for p in range(count):
          pair = pairs[beg + p]
          row, entry = pair[0], pair[1]
          partial = wp.float64(0.0)
          for k in range(row + 1 + tid, row + subtreenum[row], block):
            kadr = rowadr[k]
            partial -= factor[w, kadr + level] * diag[w, k] * factor[w, kadr + entry]
          total = wp.tile_sum(wp.tile(partial, preserve_type=True))[0]
          if tid == 0:
            value = matrix[w, rowadr[row] + entry] + total
            factor[w, rowadr[row] + entry] = value
            if entry == level:
              diag[w, row] = wp.float64(1.0) / value
      else:
        for p in range(tid, count, block):
          pair = pairs[beg + p]
          row, entry = pair[0], pair[1]
          value = matrix[w, rowadr[row] + entry]
          for k in range(row + 1, row + subtreenum[row]):
            kadr = rowadr[k]
            value -= factor[w, kadr + level] * diag[w, k] * factor[w, kadr + entry]
          factor[w, rowadr[row] + entry] = value
          if entry == level:
            diag[w, row] = wp.float64(1.0) / value
      _sync()
    for p in range(pair_adr[level_beg] + tid, pair_adr[level_end], block):
      pair = pairs[p]
      row, entry = pair[0], pair[1]
      if entry < rownnz[row] - 1:
        adr = rowadr[row] + entry
        factor[w, adr] *= diag[w, row]
  return kernel


def factor_blocks(m, d, matrix, factor, diag):
  enable_sleep = bool(m.opt.enableflags & EnableBit.SLEEP)
  for tile in m.M_tiles:
    if tile.elemid.size == 0:
      wp.launch(
        _factor_small(tile.size, enable_sleep), dim=(d.nworld, tile.adr.size),
        inputs=[m.dof_treeid, m.M_rowadr, m.qLD_block_adr, matrix, d.tree_awake, tile.adr],
        outputs=[diag, factor], block_dim=m.block_dim.small_cholesky,
      )
    else:
      wp.launch_tiled(
        _factor_tile(tile, enable_sleep), dim=(d.nworld, tile.adr.size),
        inputs=[m.dof_treeid, m.qLD_block_adr, matrix, d.tree_awake, tile.elemid, tile.adr],
        outputs=[factor], block_dim=m.block_dim.cholesky_factorize,
      )


def factor_native(m, d, matrix, factor, diag):
  factor_blocks(m, d, matrix, factor, diag)
  if factor.shape[1] > m.qLD_block_total:
    block = m.block_dim.factor_LD_sparse_fused if matrix.device.is_cuda else 1
    wp.launch(
      _factor_native_sparse(bool(m.opt.enableflags & EnableBit.SLEEP)),
      dim=(d.nworld, m.qLD_fused_level_adr.size - 1, block),
      inputs=[m.dof_treeid, m.M_rownnz, m.M_rowadr, m.dof_subtreenum, m.qLD_fused_level_adr,
              m.qLD_fused_pair_adr, m.qLD_fused_pairs, matrix, d.tree_awake],
      outputs=[factor[:, m.qLD_block_total:], diag], block_dim=block,
    )


def factor_m(m, d):
  factor_native(m, d, d.M64, d.qLD64, d.qLDiagInv64)
  wp.launch(_demote(False), dim=d.qLD.shape, inputs=[None, d.qLD64], outputs=[d.qLD])
  wp.launch(_demote(False), dim=d.qLDiagInv.shape, inputs=[None, d.qLDiagInv64], outputs=[d.qLDiagInv])


@cache_kernel
def _factor_general(nv: int, nlevels: int, deterministic: bool):
  # The unconstrained atomic order is deliberate in fast mode. Deterministic
  # mode never uses atomics, which cannot be deferred across these barriers.
  @wp.kernel(module="unique", module_options={"enable_backward": False, "deterministic": wp.DeterministicMode.NOT_GUARANTEED})
  def kernel(
    rownnz: wp.array[int], rowadr: wp.array[int], updates: wp.array[wp.vec3i], offsets: wp.array[int],
    terms: wp.array[wp.vec4i], group_terms: wp.array[int], groups: wp.array[wp.vec2i], group_offsets: wp.array[int],
    matrix: wp.array2d[wp.float64], factor: wp.array2d[wp.float64], diag: wp.array2d[wp.float64],
  ):
    w, tid = wp.tid()
    block = wp.block_dim()
    for adr in range(tid, matrix.shape[1], block):
      factor[w, adr] = matrix[w, adr]
    _sync()
    for level in range(wp.static(nlevels)):
      idx = wp.static(nlevels) - 1 - level
      first = int(group_offsets[idx])
      last = int(group_offsets[idx + 1])
      if wp.static(deterministic):
        for group in range(first + tid, last, block):
          dest, begin = groups[group][0], groups[group][1]
          value = factor[w, dest]
          for adr in range(begin, groups[group + 1][1]):
            term = terms[group_terms[adr]]
            value -= factor[w, term[1]] * factor[w, term[2]] / factor[w, term[3]]
          factor[w, dest] = value
      else:
        for adr in range(groups[first][1] + tid, groups[last][1], block):
          term = terms[adr]
          wp.atomic_sub(factor[w], term[0], factor[w, term[1]] * factor[w, term[2]] / factor[w, term[3]])
      _sync()
      for adr in range(offsets[idx] + tid, offsets[idx + 1], block):
        u = updates[adr]
        factor[w, u[2]] /= factor[w, rowadr[u[1]] + rownnz[u[1]] - 1]
      _sync()
    for i in range(tid, wp.static(nv), block):
      diag[w, i] = wp.float64(1.0) / factor[w, rowadr[i] + rownnz[i] - 1]
  return kernel


def factor_general(m, d, matrix, factor, diag, prefix):
  levels = getattr(m, prefix + "level_offsets_host")
  block = m.block_dim.solve_LD_sparse_fused if matrix.device.is_cuda else 1
  wp.launch(
    _factor_general(m.nv, len(levels) - 1, _serial_atomics(m)), dim=(d.nworld, block),
    inputs=[getattr(m, prefix + "rownnz"), getattr(m, prefix + "rowadr"),
            getattr(m, prefix + "all_updates"), getattr(m, prefix + "level_offsets"),
            getattr(m, prefix + "factor_terms"), getattr(m, prefix + "factor_group_terms"),
            getattr(m, prefix + "factor_groups"), getattr(m, prefix + "factor_offsets"),
            matrix, factor, diag], block_dim=block,
  )


def factor_effective(m, d, matrix, factor, diag, build_factor: bool = True):
  """Factor the coupled metric and report whether its inverse was also built."""
  from mujoco_warp._src import sparse_newton_cusolver

  if getattr(d, "_leaf_mass_workspace", None) is not None:
    from mujoco_warp._src import leaf_mass

    leaf_mass.factor(m, d, matrix, factor, diag)
    return False  # The normal inverse build back-substitutes the eliminated leaf rows.

  if (
    getattr(d, "_tree_mass_workspace", None) is not None
    and sparse_newton_cusolver.use_row_newton(m, d)
    and not m.has_fluid
    and d.nvmax >= m.nv
    and m.efm_inverse_offsets_host
    and d.efm_inverse64.shape[1]
  ):
    from mujoco_warp._src import tree_mass

    tree_mass.factor(m, d, factor, diag, build_factor=build_factor)
    return True
  factor_general(m, d, matrix, factor, diag, "efm_qH_")
  return False


@cache_kernel
def _solve_small(size: int, masked: bool, tree_masked: bool):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    treeid: wp.array[int], blockadr: wp.array[int], blocks: wp.array[int], diag: wp.array2d[wp.float64],
    factor: wp.array2d[wp.float64], rhs: wp.array2d[wp.float64], done: wp.array[bool],
    active: wp.array2d[int], out: wp.array2d[wp.float64],
  ):
    w, block = wp.tid()
    if wp.static(masked):
      if done[w]:
        return
    start = blocks[block]
    if wp.static(tree_masked):
      if active[w, treeid[start]] == 0:
        for i in range(wp.static(size)):
          out[w, start + i] = wp.float64(0.0)
        return
    adr = blockadr[start]
    if adr == Q_LD_BLOCK_COMPACT:
      for i in range(wp.static(size)):
        out[w, start + i] = diag[w, start + i] * rhs[w, start + i]
    else:
      for i in range(wp.static(size)):
        value = rhs[w, start + i]
        for k in range(i):
          value -= factor[w, adr + k * size + i] * out[w, start + k]
        out[w, start + i] = value / factor[w, adr + i * size + i]
      for reverse in range(wp.static(size)):
        i = size - reverse - 1
        value = out[w, start + i]
        for k in range(i + 1, size):
          value -= factor[w, adr + i * size + k] * out[w, start + k]
        out[w, start + i] = value / factor[w, adr + i * size + i]
  return kernel


@cache_kernel
def _solve_tile(tile, masked: bool, tree_masked: bool):
  size = tile.size
  area = size * size

  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    treeid: wp.array[int], blockadr: wp.array[int], blocks: wp.array[int], factor: wp.array2d[wp.float64],
    rhs: wp.array2d[wp.float64], done: wp.array[bool], active: wp.array2d[int], out: wp.array2d[wp.float64],
  ):
    w, block = wp.tid()
    if wp.static(masked):
      if done[w]:
        return
    start = blocks[block]
    if wp.static(tree_masked):
      if active[w, treeid[start]] == 0:
        wp.tile_store(out[w], wp.tile_zeros(shape=(size,), dtype=wp.float64), offset=(start,))
        return
    L = wp.tile_reshape(wp.tile_load(factor[w], shape=(area,), offset=(blockadr[start],)), (size, size))
    value = wp.tile_load(rhs[w], shape=(size,), offset=(start,))
    sol = wp.tile_cholesky_solve(L, value, fill_mode="upper")
    wp.tile_store(out[w], sol, offset=(start,))
  return kernel


@cache_kernel
def _solve_sparse(nv: int, nlevels: int, native: bool, masked: bool, tree_masked: bool, world_masked: bool):
  @wp.kernel(module="unique", module_options={"enable_backward": False, "deterministic": wp.DeterministicMode.NOT_GUARANTEED})
  def kernel(
    treeid: wp.array[int], blockadr: wp.array[int], updates: wp.array[wp.vec3i], offsets: wp.array[int],
    factor: wp.array2d[wp.float64], diag: wp.array2d[wp.float64], rhs: wp.array2d[wp.float64],
    done: wp.array[bool], active: wp.array2d[int], world_active: wp.array[int], out: wp.array2d[wp.float64],
  ):
    w, tid = wp.tid()
    if wp.static(masked):
      if done[w]:
        return
    block = wp.block_dim()
    for i in range(tid, wp.static(nv), block):
      use = True
      if wp.static(native):
        use = blockadr[i] == Q_LD_BLOCK_SPARSE
      if use:
        value = rhs[w, i]
        if wp.static(tree_masked):
          if active[w, treeid[i]] == 0:
            value = wp.float64(0.0)
        if wp.static(world_masked):
          if world_active[w] == 0:
            value = wp.float64(0.0)
        out[w, i] = value
    _sync()
    for level in range(wp.static(nlevels)):
      idx = wp.static(nlevels) - 1 - level
      for adr in range(offsets[idx] + tid, offsets[idx + 1], block):
        u = updates[adr]
        wp.atomic_sub(out[w], u[0], factor[w, u[2]] * out[w, u[1]])
      _sync()
    for i in range(tid, wp.static(nv), block):
      if not wp.static(native) or blockadr[i] == Q_LD_BLOCK_SPARSE:
        out[w, i] *= diag[w, i]
    _sync()
    for level in range(wp.static(nlevels)):
      for adr in range(offsets[level] + tid, offsets[level + 1], block):
        u = updates[adr]
        wp.atomic_sub(out[w], u[1], factor[w, u[2]] * out[w, u[0]])
      _sync()
  return kernel


def _solve_sparse_launch(m, d, factor, diag, rhs, out, updates, offsets, nlevels, native,
                         done=None, tree_active=None, sparse_active=None):
  block = m.block_dim.solve_LD_sparse_fused if factor.device.is_cuda else 1
  if _serial_atomics(m):
    block = 1
  wp.launch(
    _solve_sparse(m.nv, nlevels, native, done is not None, tree_active is not None, sparse_active is not None),
    dim=(d.nworld, block),
    inputs=[m.dof_treeid, m.qLD_block_adr, updates, offsets, factor, diag, rhs, done, tree_active, sparse_active],
    outputs=[out], block_dim=block,
  )


def solve_native(m, d, factor, diag, x, y, done=None, tree_active=None, sparse_active=None):
  rhs, out = d.solve_m64_rhs, d.solve_m64_x
  wp.launch(_promote, dim=(d.nworld, m.nv), inputs=[y], outputs=[rhs])
  if tree_active is None and m.opt.enableflags & EnableBit.SLEEP:
    tree_active = d.tree_awake
  masked = done is not None
  for tile in m.M_tiles:
    args = [m.dof_treeid, m.qLD_block_adr, tile.adr]
    if tile.elemid.size == 0:
      wp.launch(
        _solve_small(tile.size, masked, tree_active is not None), dim=(d.nworld, tile.adr.size),
        inputs=args + [diag, factor, rhs, done, tree_active], outputs=[out], block_dim=m.block_dim.small_cholesky,
      )
    else:
      block = m.block_dim.cholesky_solve if tile.size <= 40 else 32
      wp.launch_tiled(
        _solve_tile(tile, masked, tree_active is not None), dim=(d.nworld, tile.adr.size),
        inputs=args + [factor, rhs, done, tree_active], outputs=[out], block_dim=block,
      )
  if factor.shape[1] > m.qLD_block_total:
    _solve_sparse_launch(m, d, factor[:, m.qLD_block_total:], diag, rhs, out, m.qLD_all_updates,
                         m.qLD_level_offsets, len(m.qLD_updates), True, done, tree_active, sparse_active)
  wp.launch(_demote(masked), dim=(d.nworld, m.nv), inputs=[done, out], outputs=[x])


def solve_m(m, d, x, y, done=None, tree_active=None, sparse_active=None):
  solve_native(m, d, d.qLD64, d.qLDiagInv64, x, y, done, tree_active, sparse_active)


def solve_general(m, d, factor, diag, x, y, prefix, done=None, tree_active=None, sparse_active=None):
  rhs, out = d.solve_m64_rhs, d.solve_m64_x
  wp.launch(_promote, dim=(d.nworld, m.nv), inputs=[y], outputs=[rhs])
  if tree_active is None and m.opt.enableflags & EnableBit.SLEEP:
    tree_active = d.tree_awake
  _solve_sparse_launch(
    m, d, factor, diag, rhs, out, getattr(m, prefix + "all_updates"), getattr(m, prefix + "level_offsets"),
    len(getattr(m, prefix + "level_offsets_host")) - 1, False, done, tree_active, sparse_active,
  )
  wp.launch(_demote(done is not None), dim=(d.nworld, m.nv), inputs=[done, out], outputs=[x])


def solve_effective64(m, d, x, y, done):
  """Solve the coupled effective metric without demoting the right-hand side or solution."""
  active = d.tree_awake if m.opt.enableflags & EnableBit.SLEEP else None
  _solve_sparse_launch(
    m,
    d,
    d.efm_qHLD64,
    d.efm_qHDiagInv64,
    y,
    x,
    m.efm_qH_all_updates,
    m.efm_qH_level_offsets,
    len(m.efm_qH_level_offsets_host) - 1,
    False,
    done,
    active,
  )


@cache_kernel
def _inverse_build(enable_sleep: bool):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    start: int, groups: wp.array[wp.vec3i], treeid: wp.array[int], awake: wp.array2d[int],
    rowadr: wp.array[int], rownnz: wp.array[int], colind: wp.array[int],
    factor: wp.array2d[wp.float64], inverse: wp.array2d[wp.float64],
  ):
    group, tid = wp.tid()
    nodes = groups[start + group]
    for r in range(3):
      i = nodes[r]
      if i >= 0 and not (wp.static(enable_sleep) and awake[0, treeid[i]] == 0):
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
      _sync()
  return kernel


@cache_kernel
def _inverse_transpose(masked: bool, world_masked: bool, enable_sleep: bool, same_tree: bool = False):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    colptr: wp.array[int], colrow: wp.array[int], perm: wp.array[int],
    treeid: wp.array[int], awake: wp.array2d[int], same_tree_col: wp.array[int],
    inverse: wp.array2d[wp.float64], y: wp.array2d[float], diag: wp.array2d[wp.float64],
    done: wp.array[bool], active: wp.array[int], mid: wp.array2d[wp.float64],
  ):
    row, lane = wp.tid()
    if wp.static(masked):
      if done[0]:
        return
    if wp.static(enable_sleep):
      if awake[0, treeid[row]] == 0:
        local = bool(True)
        if wp.static(not same_tree):
          local = same_tree_col[row] != 0
        if local:
          if lane == 0:
            mid[0, row] = wp.float64(0.0)
          return
    total = wp.float64(0.0)
    for j in range(colptr[row] + lane, colptr[row + 1], 32):
      i = colrow[j]
      value = y[0, i]
      if wp.static(enable_sleep and not same_tree):
        if awake[0, treeid[i]] == 0:
          value = 0.0
      total += inverse[0, perm[j]] * wp.float64(value)
    total = _warp_sum64(total, 32)
    if lane == 0:
      result = total * diag[0, row]
      if wp.static(world_masked):
        if active[0] == 0:
          result = wp.float64(0.0)
      mid[0, row] = result
  return kernel


@cache_kernel
def _inverse_forward(masked: bool, enable_sleep: bool):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    rowadr: wp.array[int], rownnz: wp.array[int], colind: wp.array[int],
    treeid: wp.array[int], awake: wp.array2d[int], inverse: wp.array2d[wp.float64],
    mid: wp.array2d[wp.float64], done: wp.array[bool], out: wp.array2d[float],
  ):
    row, lane = wp.tid()
    if wp.static(masked):
      if done[0]:
        return
    if wp.static(enable_sleep):
      if awake[0, treeid[row]] == 0:
        if lane == 0:
          out[0, row] = 0.0
        return
    total = wp.float64(0.0)
    for j in range(rowadr[row] + lane, rowadr[row] + rownnz[row], 32):
      total += inverse[0, j] * mid[0, colind[j]]
    total = _warp_sum64(total, 32)
    if lane == 0:
      out[0, row] = float(total)
  return kernel


def factor_inverse(m, d):
  """Build the chain-closed inverse of the coupled triangular factor."""
  enable_sleep = bool(m.opt.enableflags & EnableBit.SLEEP)
  offsets = m.efm_inverse_offsets_host
  for start, end in zip(offsets[:-1], offsets[1:]):
    wp.launch_tiled(
      _inverse_build(enable_sleep), dim=end - start,
      inputs=[start, m.efm_inverse_groups, m.dof_treeid, d.tree_awake, m.efm_qH_rowadr, m.efm_qH_rownnz,
              m.efm_qH_colind, d.efm_qHLD64],
      outputs=[d.efm_inverse64], block_dim=128,
    )


@cache_kernel
def _inverse_transpose64(masked: bool, enable_sleep: bool, same_tree: bool = False):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    colptr: wp.array[int], colrow: wp.array[int], perm: wp.array[int],
    treeid: wp.array[int], awake: wp.array2d[int], same_tree_col: wp.array[int],
    inverse: wp.array2d[wp.float64], y: wp.array2d[wp.float64], diag: wp.array2d[wp.float64],
    done: wp.array[bool], mid: wp.array2d[wp.float64],
  ):
    row, lane = wp.tid()
    if wp.static(masked):
      if done[0]:
        return
    if wp.static(enable_sleep):
      if awake[0, treeid[row]] == 0:
        local = bool(True)
        if wp.static(not same_tree):
          local = same_tree_col[row] != 0
        if local:
          if lane == 0:
            mid[0, row] = wp.float64(0.0)
          return
    total = wp.float64(0.0)
    for j in range(colptr[row] + lane, colptr[row + 1], 32):
      i = colrow[j]
      value = y[0, i]
      if wp.static(enable_sleep and not same_tree):
        if awake[0, treeid[i]] == 0:
          value = wp.float64(0.0)
      total += inverse[0, perm[j]] * value
    total = _warp_sum64(total, 32)
    if lane == 0:
      mid[0, row] = total * diag[0, row]
  return kernel


@cache_kernel
def _inverse_forward64(masked: bool, enable_sleep: bool):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    rowadr: wp.array[int], rownnz: wp.array[int], colind: wp.array[int],
    treeid: wp.array[int], awake: wp.array2d[int], inverse: wp.array2d[wp.float64],
    mid: wp.array2d[wp.float64], done: wp.array[bool], out: wp.array2d[wp.float64],
  ):
    row, lane = wp.tid()
    if wp.static(masked):
      if done[0]:
        return
    if wp.static(enable_sleep):
      if awake[0, treeid[row]] == 0:
        if lane == 0:
          out[0, row] = wp.float64(0.0)
        return
    total = wp.float64(0.0)
    for j in range(rowadr[row] + lane, rowadr[row] + rownnz[row], 32):
      total += inverse[0, j] * mid[0, colind[j]]
    total = _warp_sum64(total, 32)
    if lane == 0:
      out[0, row] = total
  return kernel


def solve_inverse64(m, d, x64, y64, done=None):
  """Apply the chain-closed inverse in double precision to a float64 right-hand side."""
  # Four independent rows per CTA; each still gets its own 32-lane reduction.
  enable_sleep = bool(m.opt.enableflags & EnableBit.SLEEP)
  same_tree = bool(getattr(m, "efm_inverse_same_tree", False))
  same_tree_col = m.efm_inverse_same_tree_col if enable_sleep and not same_tree else None
  wp.launch(
    _inverse_transpose64(done is not None, enable_sleep, same_tree), dim=(m.nv, 32),
    inputs=[m.efm_inverse_colptr, m.efm_inverse_colrow, m.efm_inverse_perm,
            m.dof_treeid, d.tree_awake, same_tree_col, d.efm_inverse64, y64, d.efm_qHDiagInv64, done],
    outputs=[d.solve_m64_rhs], block_dim=128,
  )
  wp.launch(
    _inverse_forward64(done is not None, enable_sleep), dim=(m.nv, 32),
    inputs=[m.efm_qH_rowadr, m.efm_qH_rownnz, m.efm_qH_colind, m.dof_treeid,
            d.tree_awake, d.efm_inverse64, d.solve_m64_rhs, done],
    outputs=[x64], block_dim=128,
  )


def solve_inverse(m, d, x, y, done=None, sparse_active=None):
  """Apply the chain-closed inverse to a single world's right-hand side."""
  enable_sleep = bool(m.opt.enableflags & EnableBit.SLEEP)
  same_tree = bool(getattr(m, "efm_inverse_same_tree", False))
  same_tree_col = m.efm_inverse_same_tree_col if enable_sleep and not same_tree else None
  wp.launch(
    _inverse_transpose(done is not None, sparse_active is not None, enable_sleep, same_tree), dim=(m.nv, 32),
    inputs=[m.efm_inverse_colptr, m.efm_inverse_colrow, m.efm_inverse_perm,
            m.dof_treeid, d.tree_awake, same_tree_col, d.efm_inverse64, y, d.efm_qHDiagInv64, done, sparse_active],
    outputs=[d.solve_m64_rhs], block_dim=32,
  )
  wp.launch(
    _inverse_forward(done is not None, enable_sleep), dim=(m.nv, 32),
    inputs=[m.efm_qH_rowadr, m.efm_qH_rownnz, m.efm_qH_colind, m.dof_treeid,
            d.tree_awake, d.efm_inverse64, d.solve_m64_rhs, done],
    outputs=[x], block_dim=32,
  )
