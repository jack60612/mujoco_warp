# Copyright 2026 The Newton Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import contextlib

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp._src import derivative
from mujoco_warp._src import mass64
from mujoco_warp._src import types


def _model(free_spur, large=False, other_host=False):
  spur = '<body name="spur" pos=".08 0 .14">{joint}<geom size=".01" mass=".0043"/><site name="stem" pos=".02 0 0"/></body>'
  if free_spur:
    tree = spur.format(joint="<freejoint/>")
  else:
    tree = (
      '<body pos="0 0 .16"><joint type="ball"/>'
      '<geom size=".02" mass=".2"/>' + spur.format(joint='<joint type="ball" stiffness="4" damping=".02"/>') + "</body>"
    )
  filler = '<body><joint/><geom size=".02" mass=".2" contype="0" conaffinity="0"/></body>' * 250 if large else ""
  extra = '<general site="apple_site" refsite="other" gear="1 0 0 0 0 0" biastype="affine" biasprm="0 0 -1"/>'
  fruit = """
    <body pos=".01 -.11 .13"><freejoint/><geom size=".025" mass=".07"/><site name="second_apple"/></body>
  """
  stalk = '<spatial stiffness="200" damping=".3" springlength="0 .09"><site site="stem"/><site site="second_apple"/></spatial>'
  return mujoco.MjModel.from_xml_string(f"""
    <mujoco>
      <option integrator="discrete" timestep=".002" solver="Newton" cone="elliptic" jacobian="sparse"
              tolerance="1e-8" iterations="500"/>
      <default><geom type="sphere" contype="0" conaffinity="0"/></default>
      <worldbody>
        <geom type="plane" size="1 1 .1" contype="1" conaffinity="1"/>
        <body pos="-.2 .3 .2"><freejoint/><geom size=".01" mass=".1"/><site name="other"/></body>
        {tree}
        <body pos=".1 .01 .032"><freejoint name="apple"/>
          <geom size=".035" mass=".159" contype="1" conaffinity="1"/><site name="apple_site" pos="-.01 0 .02"/>
        </body>
        {fruit if not other_host else ""}
        {filler}
      </worldbody>
      <tendon>
        <spatial name="fruit_stem" stiffness="400" damping=".5" springlength="0 .07">
          <site site="stem"/><site site="apple_site"/>
        </spatial>
        {stalk if not other_host else ""}
      </tendon>
      <actuator>
        <general name="ax" site="apple_site" refsite="stem" gear="1 0 0 0 0 0" gainprm="0" biastype="affine" biasprm="0 0 -40"/>
        <general name="ay" site="apple_site" refsite="stem" gear="0 1 0 0 0 0" gainprm="0" biastype="affine" biasprm="0 0 -35"/>
        <general site="apple_site" refsite="stem" gear="0 0 0 1 0 0" gainprm="0" biastype="affine" biasprm="0 0 -.8"/>
        <general site="apple_site" refsite="stem" gear="0 0 0 0 1 0" gainprm="0" biastype="affine" biasprm="0 0 -.6"/>
        {extra if other_host else ""}
      </actuator>
      <custom><text name="mjwarp_refsite_transport" data="ax ay"/></custom>
    </mujoco>
  """)


class LeafMassTest(parameterized.TestCase):
  @parameterized.product(device=("cpu", "cuda:0"), world_count=(1, 2))
  def test_exact_factor_solve_and_steps(self, device, world_count):
    """Match the general factor across release and apple contact, in a captured graph on CUDA."""
    if device == "cuda:0" and not wp.is_cuda_available():
      self.skipTest("CUDA unavailable")
    with wp.ScopedDevice(device):
      large = device == "cuda:0" and world_count == 1
      model = _model(free_spur=world_count == 2, large=large)
      cpu = mujoco.MjData(model)
      cpu.qvel[model.jnt_dofadr[model.joint("apple").id]] = 0.17
      mujoco.mj_forward(model, cpu)
      m, m_ref = mjw.put_model(model), mjw.put_model(model)
      d, ref = (mjw.put_data(model, cpu, nworld=world_count, njmax=24, nconmax=8) for _ in range(2))
      ref._leaf_mass_workspace = None
      self.assertEqual(d._leaf_mass_workspace.leaf_count, 2)
      m_ref.opt.generalized_alpha_springs = m.opt.generalized_alpha_springs = True
      for attr in ("tendon_stiffness", "tendon_damping", "actuator_biasprm"):
        initial = getattr(m, attr)
        data = np.repeat(initial.numpy(), world_count, axis=0)
        for target in (m, m_ref):
          setattr(target, attr, wp.array(data, dtype=initial.dtype))

      rhs = wp.array(np.random.default_rng(19).standard_normal((world_count, m.nv)), dtype=wp.float64)
      result = wp.empty_like(rhs)
      expect = wp.empty_like(rhs)

      def solve(target, data, output, awake=None):
        if large:
          mass64.solve_inverse64(target, data, output, rhs)
        else:
          mass64._solve_sparse_launch(
            target,
            data,
            data.efm_qHLD64,
            data.efm_qHDiagInv64,
            rhs,
            output,
            target.efm_qH_all_updates,
            target.efm_qH_level_offsets,
            len(target.efm_qH_level_offsets_host) - 1,
            False,
            tree_active=awake,
          )

      def evaluate():
        mjw.step(m, d)
        mjw.step(m_ref, ref)
        solve(m, d, result)
        solve(m_ref, ref, expect)

      evaluate()  # Prepare all kernels before capture.
      self.assertGreater(int(d.nacon.numpy()[0]), 0)
      with wp.ScopedCapture() if device == "cuda:0" else contextlib.nullcontext() as capture:
        evaluate()

      for tick in range(4):
        if tick == 2:
          # Zero only one world's tendon and damper rows without changing the graph.
          for attr in ("tendon_stiffness", "tendon_damping", "actuator_biasprm"):
            for target in (m, m_ref):
              array = getattr(target, attr)
              values = array.numpy()
              if attr == "actuator_biasprm":
                values[0] = 0
              else:
                values[0, model.tendon("fruit_stem").id] = 0
              array.assign(values)
        if capture is None:
          evaluate()
        else:
          wp.capture_launch(capture.graph)
        np.testing.assert_allclose(d.efm_qHLD64.numpy(), ref.efm_qHLD64.numpy(), rtol=2e-9, atol=2e-10)
        np.testing.assert_allclose(d.efm_qHDiagInv64.numpy(), ref.efm_qHDiagInv64.numpy(), rtol=2e-9, atol=2e-10)
        if large:
          np.testing.assert_allclose(d.efm_inverse64.numpy(), ref.efm_inverse64.numpy(), rtol=2e-9, atol=2e-10)
        np.testing.assert_allclose(result.numpy(), expect.numpy(), rtol=2e-9, atol=2e-9)
        np.testing.assert_allclose(d.qacc.numpy(), ref.qacc.numpy(), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(d.qvel.numpy(), ref.qvel.numpy(), rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(d.qpos.numpy(), ref.qpos.numpy(), rtol=1e-6, atol=1e-7)
        np.testing.assert_array_equal(d.overflow.numpy(), 0)

      # Exercise the sleeping metric without depending on the automatic sleep timer.
      m.opt.enableflags |= types.EnableBit.SLEEP
      m_ref.opt.enableflags |= types.EnableBit.SLEEP
      apple = int(model.dof_treeid[model.jnt_dofadr[model.joint("apple").id]])
      component = d._leaf_mass_workspace.tree_component.numpy()
      coupled = np.flatnonzero(component == component[apple])
      self.assertGreater(len(coupled), 2)
      self.assertLess(len(coupled), m.ntree)
      # One tree of a coupled component asleep, all of it asleep, then awake again.
      for sleeping in ([apple], coupled, []):
        awake = np.ones((world_count, m.ntree), dtype=np.int32)
        awake[-1, sleeping] = 0
        d.tree_awake.assign(awake)
        ref.tree_awake.assign(awake)
        derivative.eff_actuation(m, d)
        derivative.eff_actuation(m_ref, ref)
        solve(m, d, result, d.tree_awake)
        solve(m_ref, ref, expect, ref.tree_awake)
        np.testing.assert_allclose(result.numpy(), expect.numpy(), rtol=2e-9, atol=2e-9)
        np.testing.assert_array_equal(result.numpy()[-1, np.isin(model.dof_treeid, sleeping)], 0)

  def test_second_host_uses_general_factor(self):
    """A free body can never be condensed onto only one of its two attachment hosts."""
    with wp.ScopedDevice("cpu"):
      model = _model(free_spur=False, other_host=True)
      m, d = mjw.put_model(model), mjw.make_data(model, njmax=24, nconmax=8)
      mjw.forward(m, d)
      reference, diagonal = wp.empty_like(d.efm_qHLD64), wp.empty_like(d.efm_qHDiagInv64)
      mass64.factor_general(m, d, d.efm_qH64, reference, diagonal, "efm_qH_")
      np.testing.assert_array_equal(d.efm_qHLD64.numpy(), reference.numpy())
      np.testing.assert_array_equal(d.efm_qHDiagInv64.numpy(), diagonal.numpy())
      # Unrelated models retain the original accumulation order even if several
      # actuators share site endpoints.
      rhs = wp.array(np.random.default_rng(31).standard_normal((1, m.nv)).astype(np.float32), dtype=float)
      product = wp.empty((1, m.nv), dtype=wp.float64)
      derivative.eff_mul_m64(m, d, product, rhs)
      actual = product.numpy().copy()
      m.actuator_metric_blocks = wp.empty(0, dtype=wp.vec4i)
      derivative.eff_mul_m64(m, d, product, rhs)
      np.testing.assert_array_equal(product.numpy(), actual)


if __name__ == "__main__":
  absltest.main()
