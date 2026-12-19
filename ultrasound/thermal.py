"""Steady-state Pennes bioheat solve on a 0.25 mm grid of the eye.

k lap(T) - w rho_b c_b T + q = 0, T = temperature rise (K), Dirichlet T = 0 on the
box faces (body core temperature far away; the transducer face is held at body
temperature by its coupling water). Absorption = attenuation (conservative).
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from scipy.interpolate import RegularGridInterpolator
from . import eye

RHO_B_C_B = 1050 * 3617.0


class ThermalGrid:
    def __init__(self, h=0.3e-3, L=36e-3, z0=-6e-3, z1=34e-3, propset="review2023"):
        self.h = h
        self.x = (np.arange(int(L / h)) - int(L / h) / 2 + 0.5) * h
        self.z = np.arange(z0, z1, h)
        X, Y = np.meshgrid(self.x, self.x, indexing="ij")
        self.lab = np.stack([eye.label_slice(X, Y, zz) for zz in self.z])  # (nz, nx, ny)
        P = eye.props(propset)
        self.P = P
        k = P[self.lab, 3]
        w = P[self.lab, 5]
        self.k, self.w = k, w
        self._build()

    def _build(self):
        nz, nx, ny = self.lab.shape
        N = nz * nx * ny
        idx = np.arange(N).reshape(nz, nx, ny)
        h2 = self.h**2
        diag = self.w.ravel() * RHO_B_C_B
        rows, cols, vals = [], [], []
        for ax in range(3):
            sl_a = [slice(None)] * 3
            sl_b = [slice(None)] * 3
            sl_a[ax] = slice(0, -1)
            sl_b[ax] = slice(1, None)
            ka, kb = self.k[tuple(sl_a)], self.k[tuple(sl_b)]
            kf = 2 * ka * kb / (ka + kb) / h2
            ia, ib = idx[tuple(sl_a)].ravel(), idx[tuple(sl_b)].ravel()
            kf = kf.ravel()
            rows += [ia, ib]
            cols += [ib, ia]
            vals += [-kf, -kf]
            np.add.at(diag, ia, kf)
            np.add.at(diag, ib, kf)
        # Dirichlet faces: neighbours outside the box contribute k/h^2 to the diagonal
        kk = self.k / h2
        for ax in range(3):
            for end in (0, -1):
                sl = [slice(None)] * 3
                sl[ax] = end
                np.add.at(diag, idx[tuple(sl)].ravel(), kk[tuple(sl)].ravel())
        rows.append(np.arange(N))
        cols.append(np.arange(N))
        vals.append(diag)
        self.A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))
        self.M = sp.diags(1 / diag)

    def heat_source(self, vol, zg, xg, f):
        """q (W/m^3) on this grid from an intensity volume vol[z, x, y] (W/m^2)."""
        interp = RegularGridInterpolator((zg, xg, xg), vol, bounds_error=False, fill_value=0.0)
        Z, X, Y = np.meshgrid(self.z, self.x, self.x, indexing="ij")
        I = interp(np.stack([Z, X, Y], -1).reshape(-1, 3)).reshape(Z.shape)
        alpha = self.P[self.lab, 2] * 100 * (f / 1e6) / 8.686
        return 2 * alpha * I

    def solve(self, q):
        T, info = spl.cg(self.A, q.ravel(), M=self.M, rtol=1e-6, maxiter=4000)
        return T.reshape(self.lab.shape)

    def max_in(self, T, names):
        m = np.isin(self.lab, [eye.IDX[n] for n in names])
        return float(T[m].max()) if m.any() else 0.0
