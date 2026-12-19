"""3D split-step angular-spectrum propagation (continuous wave) through the eye.

The field is marched along +z in slices. Each step applies the heterogeneous phase
and attenuation of the slice (thin-screen) and then propagates exactly in the
background medium (vitreous) with the angular spectrum. Reflections and nonlinear
propagation are ignored (impedance contrasts in the eye are < 10%, except sclera
behind the retina, which lies past the target).
"""
import numpy as np
from . import eye

C0 = 1532.0
NP_PER_DB = 1 / 8.686


class Grid:
    def __init__(self, f, L=26e-3, ppw=3, z0=-6e-3, z1=25.6e-3, dz=None, propset="review2023"):
        self.f = f
        lam = C0 / f
        self.dx = lam / ppw
        self.n = int(np.ceil(L / self.dx / 2) * 2)
        self.x = (np.arange(self.n) - self.n / 2) * self.dx
        self.X, self.Y = np.meshgrid(self.x, self.x, indexing="ij")
        self.dz = dz or min(lam / 2, 0.1e-3)
        self.z = np.arange(z0, z1 + 1e-12, self.dz)
        self.k0 = 2 * np.pi * f / C0
        k = 2 * np.pi * np.fft.fftfreq(self.n, self.dx)
        KX, KY = np.meshgrid(k, k, indexing="ij")
        kz2 = self.k0**2 - KX**2 - KY**2
        prop = np.where(kz2 > 0, np.exp(1j * np.sqrt(np.abs(kz2)) * self.dz), 0)
        self.H = prop.astype(np.complex64)
        # absorbing edge window (8% each side)
        w = np.ones(self.n)
        m = int(0.08 * self.n)
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, m))
        w[:m] = ramp
        w[-m:] = ramp[::-1]
        self.win = np.outer(w, w).astype(np.float32)
        P = eye.props(propset)
        self.c_tab, self.rho_tab, self.adb_tab = P[:, 0], P[:, 1], P[:, 2]
        # slice screens
        self.labels = [eye.label_slice(self.X, self.Y, zz) for zz in self.z]
        alpha = self.adb_tab * 100 * (f / 1e6) * NP_PER_DB          # Np/m
        self.alpha_tab = alpha
        self.homog = False

    def screen(self, i):
        lab = self.labels[i]
        dphi = (2 * np.pi * self.f / self.c_tab[lab] - self.k0) * self.dz
        amp = np.exp(-self.alpha_tab[lab] * self.dz)
        return (amp * np.exp(1j * dphi)).astype(np.complex64)

    def march(self, U, i0, i1, record=None):
        """March field U from slice i0 to i1 (either direction)."""
        step = 1 if i1 >= i0 else -1
        U = U.astype(np.complex64)
        H = self.H if step == 1 else np.conj(self.H)
        for i in range(i0, i1, step):
            scr = self.screen(i)
            if step == -1:
                # backward: phase only (undoing attenuation would amplify noise)
                scr = np.conj(scr) / np.abs(scr)
            U = U * scr
            U = np.fft.ifft2(np.fft.fft2(U) * H) * self.win
            if record is not None:
                record(i + step, U)
        return U

    def zi(self, z):
        return int(np.argmin(np.abs(self.z - z)))


def focus_phases(g, targets, z_array, elem_pitch, aperture_d, weights=None):
    """Time-reversal phases at the array for one or several retinal targets.

    Returns the source field (complex, unit pressure amplitude within aperture,
    phase per element) on the array plane.
    """
    ia = g.zi(z_array)
    acc = np.zeros((g.n, g.n), np.complex64)
    for j, (xt, yt) in enumerate(targets):
        zt = float(eye.retina_surface_z(xt, yt))
        it = g.zi(zt)
        s = (g.dx * 0.8)
        U = np.exp(-((g.X - xt) ** 2 + (g.Y - yt) ** 2) / (2 * s**2)).astype(np.complex64)
        B = g.march(U, it, ia)
        # backward march of a +z wave that is a point at the target = the converging
        # wave that focuses there (time reversal with aberration correction)
        w = 1.0 if weights is None else weights[j]
        acc += w * B / (np.abs(B).max() + 1e-30)
    # element quantisation: one complex drive per element (phase + optional amplitude)
    e = max(1, int(round(elem_pitch / g.dx)))
    n_e = g.n // e
    A = acc[: n_e * e, : n_e * e].reshape(n_e, e, n_e, e).mean(axis=(1, 3))
    xc = (np.arange(n_e) * e + e / 2 - g.n / 2) * g.dx
    XE, YE = np.meshgrid(xc, xc, indexing="ij")
    inside = (XE**2 + YE**2) <= (aperture_d / 2) ** 2
    drive = np.where(inside, np.exp(1j * np.angle(A)), 0)
    if len(targets) > 1:  # keep relative amplitudes for multi-focus holograms
        mag = np.abs(A) / (np.abs(A[inside]).max() + 1e-30)
        drive = np.where(inside, mag * np.exp(1j * np.angle(A)), 0)
    src = np.zeros((g.n, g.n), np.complex64)
    src[: n_e * e, : n_e * e] = np.kron(drive, np.ones((e, e)))
    return src, int(inside.sum())


def forward(g, src, z_array, ds=2):
    """Propagate the source to the end of the grid. Returns intensity volume
    (W/m^2 per (Pa amplitude)^2 at the source), downsampled by ds laterally,
    the retina-surface intensity map, and the source acoustic power (W) for 1 Pa."""
    ia = g.zi(z_array)
    rho_c_src = 1000 * 1500.0
    P_src = float((np.abs(src) ** 2).sum() * g.dx**2 / (2 * rho_c_src))
    nz = len(g.z)
    vol = np.zeros((nz, g.n // ds, g.n // ds), np.float32)
    ret = np.zeros((g.n, g.n), np.float32)
    zr = eye.retina_surface_z(g.X, g.Y)
    rho_tab, c_tab = g.rho_tab, g.c_tab

    def rec(i, U):
        lab = g.labels[min(i, nz - 1)]
        I = (np.abs(U) ** 2) / (2 * rho_tab[lab] * c_tab[lab])
        vol[i] = I[: (g.n // ds) * ds, : (g.n // ds) * ds].reshape(g.n // ds, ds, g.n // ds, ds).mean(axis=(1, 3))
        sel = np.abs(zr - g.z[i]) <= g.dz / 2
        ret[sel] = I[sel]

    U = src.copy()
    rec(ia, U)
    g.march(U, ia, nz - 1, record=rec)
    return vol, ret, P_src
