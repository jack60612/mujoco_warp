"""Float64 objective and gradient for a captured sparse elliptic Newton entry."""

import json

import numpy as np
from scipy import sparse


class SavedObjective:
  """Reconstruct the exact metric and constraint objective from one solver entry."""

  def __init__(self, snapshot):
    self.nv = int(json.loads(str(snapshot["metadata_json"]))["model.nv"])
    rowadr = snapshot["model.efm_qH_rowadr"]
    rownnz = snapshot["model.efm_qH_rownnz"]
    colind = snapshot["model.efm_qH_colind"]
    values = snapshot["data.efm_qH64"][0]
    rows = np.repeat(np.arange(self.nv), rownnz)
    cols = np.concatenate([colind[int(a) : int(a + n)] for a, n in zip(rowadr, rownnz)])
    vals = np.concatenate([values[int(a) : int(a + n)] for a, n in zip(rowadr, rownnz)]).astype(np.float64)
    lower = sparse.coo_matrix((vals, (rows, cols)), shape=(self.nv, self.nv)).tocsc()
    self.metric = lower + lower.T - sparse.diags(lower.diagonal())

    nefc = int(snapshot["data.nefc"][0])
    adr = snapshot["data.efc.J_rowadr"][0, :nefc]
    num = snapshot["data.efc.J_rownnz"][0, :nefc]
    indices = snapshot["data.efc.J_colind"][0, 0]
    data = snapshot["data.efc.J"][0, 0]
    rows = np.repeat(np.arange(nefc), num)
    cols = np.concatenate([indices[int(a) : int(a + n)] for a, n in zip(adr, num)])
    vals = np.concatenate([data[int(a) : int(a + n)] for a, n in zip(adr, num)]).astype(np.float64)
    self.jacobian = sparse.coo_matrix((vals, (rows, cols)), shape=(nefc, self.nv)).tocsr()
    self.D = snapshot["data.efc.D"][0, :nefc].astype(np.float64)
    self.types = snapshot["data.efc.type"][0, :nefc]
    self.ids = snapshot["data.efc.id"][0, :nefc]
    self.aref = snapshot["data.efc.aref"][0, :nefc].astype(np.float64)
    self.loss = snapshot["data.efc.frictionloss"][0, :nefc].astype(np.float64)
    self.friction = snapshot["data.contact.friction"]
    self.condims = snapshot["data.contact.dim"]
    self.invsqrt = float(snapshot["model.opt.impratio_invsqrt"][0])
    self.rhs = snapshot["data.qfrc_smooth"][0, : self.nv].astype(np.float64)

  def evaluate(self, qacc):
    x = np.asarray(qacc, dtype=np.float64).reshape(self.nv)
    r = self.jacobian @ x - self.aref
    deriv = np.zeros(len(r))
    mx = self.metric @ x
    cost = 0.5 * x @ mx - self.rhs @ x
    i = 0
    while i < len(r):
      if self.types[i] == 7:
        contact = int(self.ids[i])
        k = min(int(self.condims[contact]), len(r) - i)
        fri = self.friction[contact, : k - 1].astype(np.float64)
        mu = float(fri[0]) * self.invsqrt
        normal = mu * r[i]
        tangent = fri * r[i + 1 : i + k]
        norm = float(np.linalg.norm(tangent))
        if normal >= mu * norm:
          pass
        elif mu * normal + norm <= 0.0:
          cost += 0.5 * np.dot(self.D[i : i + k] * r[i : i + k], r[i : i + k])
          deriv[i : i + k] = self.D[i : i + k] * r[i : i + k]
        else:
          dm = self.D[i] / (mu * mu * (1 + mu * mu))
          residual = normal - mu * norm
          cost += 0.5 * dm * residual * residual
          deriv[i] = dm * residual * mu
          deriv[i + 1 : i + k] = -dm * residual * mu * (tangent / norm) * fri
        i += k
      elif self.types[i] == 0:
        cost += 0.5 * self.D[i] * r[i] ** 2
        deriv[i] = self.D[i] * r[i]
        i += 1
      elif self.types[i] in (1, 2):
        bound = self.loss[i] / self.D[i]
        if abs(r[i]) < bound:
          cost += 0.5 * self.D[i] * r[i] ** 2
          deriv[i] = self.D[i] * r[i]
        else:
          cost += self.loss[i] * (abs(r[i]) - 0.5 * bound)
          deriv[i] = np.copysign(self.loss[i], r[i])
        i += 1
      else:
        if r[i] < 0:
          cost += 0.5 * self.D[i] * r[i] ** 2
          deriv[i] = self.D[i] * r[i]
        i += 1
    return float(cost), mx - self.rhs + self.jacobian.T @ deriv
