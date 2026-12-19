"""Turn the acoustic/thermal runs into a pixel budget.

Stimulation threshold scenarios (focal intensity at 4.5 MHz, scaled as 1/f as for a
radiation-force mechanism):
  high : 255 W/cm^2  rat in vivo, 2.83 MPa at 4.5 MHz, 10 ms (Lu et al. 2024)
  mid  :  25 W/cm^2  ten times lower (human retina could differ)
  low  :   1 W/cm^2  isolated salamander retina (Menz et al. 2019)
Each pixel is a 10 ms focused pulse. Safety: steady temperature rise <= 1 K in the
lens (beam held still: beams overlap in the lens) and in the retina (focus scanned
across a 6 mm disc, the heating smeared over that disc). Pixels per frame at 5 Hz.
Also reported: in-situ MI and the focal spatial-peak time-average intensity, against
the FDA ophthalmic diagnostic limits (MI 0.23, ISPTA 50 mW/cm^2 Track 3).
"""
import json, sys
import numpy as np
from scipy.ndimage import uniform_filter
from . import acoustic as A, thermal

ANCHOR = {"high": 255.0, "mid": 25.0, "low": 1.0}
T_ON = 10e-3
FRAME_HZ = 5.0
FIELD_R = 3e-3
RHO_C = 1.57e6


def retina_scan_dT(th, f):
    g = A.Grid(f)
    src, _ = A.focus_phases(g, [(0.0, 0.0)], -5e-3, A.C0 / f, 16e-3)
    vol, ret, P = A.forward(g, src, -5e-3)
    q = th.heat_source(vol, g.z, g.x[: (g.n // 2) * 2].reshape(-1, 2).mean(1), f) / P
    # smear laterally over the scanned disc (square of equal area)
    w = int(round(np.sqrt(np.pi) * FIELD_R / th.h))
    qs = uniform_filter(q, size=(1, w, w), mode="constant")
    T = th.solve(qs)
    return th.max_in(T, ["retina", "choroid"])


def main(propset="review2023"):
    rows = json.load(open(f"results/ultrasound_budget_{propset}.json"))
    th = thermal.ThermalGrid(propset=propset)
    per = []
    for f in sorted({r["f_mhz"] for r in rows}):
        rs = [r for r in rows if r["f_mhz"] == f]
        fw = float(np.mean([r["fwhm_mm"] for r in rs]))
        gain = float(np.min([r["gain_wcm2_per_w"] for r in rs]))
        lens = float(np.max([r["dT_per_w"]["lens"] for r in rs]))
        lid = float(np.max([r["dT_per_w"]["lid"] for r in rs]))
        cornea = float(np.max([r["dT_per_w"]["cornea"] for r in rs]))
        ret_still = float(np.max([r["dT_per_w"]["retina"] for r in rs]))
        ret_scan = retina_scan_dT(th, f * 1e6)
        worst_front = max(lens, lid, cornea)
        spots_in_field = np.pi * (FIELD_R * 1e3) ** 2 / (fw**2)
        out = dict(f_mhz=f, fwhm_mm=fw, fwhm_deg=fw / 0.29, gain_wcm2_per_w=gain, elements=rs[0]["elements"],
                   sidelobe_max=float(np.max([r["sidelobe"] for r in rs])),
                   dT_per_w=dict(lens=lens, lid=lid, cornea=cornea, retina_still=ret_still, retina_scanned=ret_scan),
                   spots_in_6mm_field=float(spots_in_field), scenarios={})
        for name, i45 in ANCHOR.items():
            ith = i45 * 4.5 / f
            p_peak = ith / gain                      # W during a pulse
            e_px = p_peak * T_ON                     # J per pixel
            r_front = 1.0 / (worst_front * e_px)
            r_ret = 1.0 / (ret_scan * e_px)
            r_time = 1.0 / T_ON                      # one focus at a time
            rate = min(r_front, r_ret)
            pmpa = np.sqrt(2 * RHO_C * ith * 1e4) / 1e6
            out["scenarios"][name] = dict(
                threshold_wcm2=ith, pressure_mpa=pmpa, mi_insitu=pmpa / np.sqrt(f), peak_power_w=p_peak,
                px_per_s_heat=rate, px_per_s_front=r_front, px_per_s_retina=r_ret,
                px_per_s_single_focus=min(rate, r_time),
                px_per_frame=rate / FRAME_HZ, px_per_frame_single_focus=min(rate, r_time) / FRAME_HZ,
                limiting="front of eye" if r_front < r_ret else "retina")
        out["pixels_per_frame_mid"] = out["scenarios"]["mid"]["px_per_frame"]
        per.append(out)
        print(json.dumps(out), flush=True)
    json.dump(dict(propset=propset, t_on_s=T_ON, frame_hz=FRAME_HZ, per_freq=per),
              open(f"results/ultrasound_summary_{propset}.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "review2023")
