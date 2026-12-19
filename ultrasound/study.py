"""Pixel budget for transcorneal ultrasound retinal stimulation in the human eye.

For each frequency: focus at retinal positions 0-6 mm from the fovea through the
closed eyelid, cornea and lens with a 16 mm matrix array (pitch = 1 wavelength),
measure spot size, gain (focal intensity per watt), off-target lobes, and the
steady-state temperature rise per watt of time-averaged power in lens, retina,
cornea and lid. Results -> results/ultrasound_budget.json
"""
import json, sys, time
import numpy as np
from . import acoustic as A, eye, thermal

FREQS = [3e6, 4.5e6, 6e6, 9e6, 12e6]
POS = [0.0, 2e-3, 4e-3, 6e-3]
APERTURE = 16e-3
Z_ARRAY = -5e-3


def run(propset, out):
    res = []
    th = thermal.ThermalGrid(propset=propset)
    for f in FREQS:
        t0 = time.time()
        g = A.Grid(f, propset=propset)
        lam = A.C0 / f
        R = np.sqrt(g.X**2 + g.Y**2)
        for xp in POS:
            src, ne = A.focus_phases(g, [(xp, 0.0)], Z_ARRAY, lam, APERTURE)
            vol, ret, P = A.forward(g, src, Z_ARRAY)
            ret = np.where(R < 9e-3, ret, 0)
            i, j = np.unravel_index(ret.argmax(), ret.shape)
            pk = ret.max()
            fx = (ret[:, j] > pk / 2).sum() * g.dx
            fy = (ret[i, :] > pk / 2).sum() * g.dx
            fw = 0.5 * (fx + fy)
            d = np.sqrt((g.X - g.x[i]) ** 2 + (g.Y - g.x[j]) ** 2)
            side = ret[(d > 1.5 * fw) & (R < 9e-3)].max() / pk
            area = (ret > pk / 2).sum() * g.dx**2
            # power delivered into the half-max spot vs total
            q = th.heat_source(vol, g.z, g.x[: (g.n // 2) * 2].reshape(-1, 2).mean(1), f)
            T = th.solve(q / P)  # K per W of source power (continuous)
            rec = dict(
                propset=propset, f_mhz=f / 1e6, pos_mm=xp * 1e3, elements=ne,
                peak_at_mm=[float(g.x[i] * 1e3), float(g.x[j] * 1e3)],
                fwhm_mm=float(fw * 1e3), spot_area_mm2=float(area * 1e6),
                gain_wcm2_per_w=float(pk / P / 1e4), sidelobe=float(side),
                dT_per_w=dict(lens=th.max_in(T, ["lens"]), retina=th.max_in(T, ["retina", "choroid"]),
                              cornea=th.max_in(T, ["cornea", "aqueous"]), lid=th.max_in(T, ["skin"]),
                              vitreous=th.max_in(T, ["vitreous"])),
            )
            res.append(rec)
            print(json.dumps(rec), flush=True)
        print(f"f={f/1e6} done in {time.time()-t0:.0f}s", flush=True)
        json.dump(res, open(out, "w"), indent=1)
    return res


if __name__ == "__main__":
    ps = sys.argv[1] if len(sys.argv) > 1 else "review2023"
    run(ps, f"results/ultrasound_budget_{ps}.json")
