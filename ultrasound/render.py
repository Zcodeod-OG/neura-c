"""Show what a scanned ultrasound 'picture' on the retina looks like.

Pictures are sampled onto a square grid of spots spaced one focal width apart
inside the macular disc, limited to the pixel budget per frame, and each lit spot
is drawn with the simulated focal intensity map (on-axis spot, shifted). The right
column marks retina above the stimulation threshold (half the focal peak).
Output: results/ultrasound_pictures.png
"""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path
from . import acoustic as A

DEG_PER_MM = 1 / 0.29      # human retina: ~0.29 mm per degree


def shapes(n=200):
    yy, xx = np.mgrid[0:n, 0:n] / n
    out = {}
    # person in a doorway
    img = np.zeros((n, n))
    img[(abs(xx - 0.5) < 0.28) & (yy > 0.05)] = 0.0
    door = ((abs(xx - 0.5) < 0.30) & (abs(xx - 0.5) > 0.24) & (yy > 0.08)) | ((yy > 0.08) & (yy < 0.14) & (abs(xx - 0.5) < 0.30))
    head = (xx - 0.5) ** 2 + (yy - 0.30) ** 2 < 0.07**2
    body = (abs(xx - 0.5) < 0.11) & (yy > 0.38) & (yy < 0.70)
    legs = ((abs(xx - 0.45) < 0.04) | (abs(xx - 0.55) < 0.04)) & (yy >= 0.70) & (yy < 0.95)
    img[door | head | body | legs] = 1
    out["Person in a doorway"] = img
    # letter E
    e = np.zeros((n, n))
    e[(xx > 0.25) & (xx < 0.38) & (yy > 0.15) & (yy < 0.85)] = 1
    for y0 in (0.15, 0.435, 0.72):
        e[(xx > 0.25) & (xx < 0.75) & (yy > y0) & (yy < y0 + 0.13)] = 1
    out["Letter E"] = e
    # chair
    c = np.zeros((n, n))
    c[(xx > 0.30) & (xx < 0.40) & (yy > 0.10) & (yy < 0.90)] = 1
    c[(xx > 0.30) & (xx < 0.72) & (yy > 0.52) & (yy < 0.62)] = 1
    c[(xx > 0.62) & (xx < 0.72) & (yy > 0.52) & (yy < 0.90)] = 1
    out["Chair"] = c
    return out


def spot(f):
    g = A.Grid(f)
    src, _ = A.focus_phases(g, [(0.0, 0.0)], -5e-3, A.C0 / f, 16e-3)
    _, ret, _ = A.forward(g, src, -5e-3)
    R = np.sqrt(g.X**2 + g.Y**2)
    ret = np.where(R < 9e-3, ret, 0)
    return g, ret / ret.max()


def picture(img, g, sp, pitch, field_r, max_px):
    n = int(2 * field_r / pitch)
    small = img[np.ix_(np.linspace(0, img.shape[0] - 1, n).astype(int), np.linspace(0, img.shape[1] - 1, n).astype(int))]
    on = np.argwhere(small > 0.5)
    if len(on) > max_px:  # budget limit: keep outline spots, spread evenly (farthest-point)
        pad = np.pad(small > 0.5, 1)
        edge = np.array([not (pad[r, k + 1] and pad[r + 2, k + 1] and pad[r + 1, k] and pad[r + 1, k + 2]) for r, k in on])
        cand = on[edge] if edge.sum() >= max_px else on
        if max_px <= 0:
            cand = cand[:0]
        else:
            pick = [0]
            d = np.full(len(cand), np.inf)
            for _ in range(max_px - 1):
                d = np.minimum(d, ((cand - cand[pick[-1]]) ** 2).sum(1))
                pick.append(int(d.argmax()))
            cand = cand[pick]
        on = cand
    field = np.zeros_like(sp)
    c = g.n // 2
    for (r, k) in on:
        x = -field_r + (k + 0.5) * pitch
        y = -field_r + (r + 0.5) * pitch
        sh = (int(round(y / g.dx)), int(round(x / g.dx)))
        field = np.maximum(field, np.roll(np.roll(sp.T, sh[0], 0), sh[1], 1))
    return small, field, len(on)


def main(propset="review2023", f=9e6):
    summ = json.load(open(f"results/ultrasound_summary_{propset}.json"))
    s = next(r for r in summ["per_freq"] if abs(r["f_mhz"] - f / 1e6) < 1e-6)
    g, sp = spot(f)
    pitch = s["fwhm_mm"] * 1e-3
    field_r = 3e-3
    cols = [("Resolution limit (every spot)", 10**6),
            ("Best case: human threshold like\nisolated retina (1 W/cm2)", int(s["scenarios"]["low"]["px_per_frame_single_focus"])),
            ("Threshold 10x below rat", max(1, int(s["scenarios"]["mid"]["px_per_frame"]))),
            ("Rat threshold (255 W/cm2):\nunder 1 spot per frame", max(0, int(s["scenarios"]["high"]["px_per_frame"])))]
    imgs = shapes()
    fig, axs = plt.subplots(len(imgs), 1 + len(cols), figsize=(2.9 * (1 + len(cols)), 3.0 * len(imgs)))
    m = int(field_r / g.dx * 1.15)
    c = g.n // 2
    ext = [-m * g.dx * 1e3, m * g.dx * 1e3, m * g.dx * 1e3, -m * g.dx * 1e3]
    for i, (name, img) in enumerate(imgs.items()):
        axs[i, 0].imshow(img, cmap="gray")
        axs[i, 0].set_title(name, fontsize=9)
        axs[i, 0].set_xticks([]); axs[i, 0].set_yticks([])
        for j, (lab, maxpx) in enumerate(cols):
            small, field, nlit = picture(img, g, sp, pitch, field_r, maxpx)
            crop = field[c - m:c + m, c - m:c + m]
            ax = axs[i, 1 + j]
            ax.imshow(crop, cmap="inferno", extent=ext, vmin=0, vmax=1)
            ax.set_title(f"{lab}\n{nlit} spots per 5 Hz frame" if i == 0 else f"{nlit} spots", fontsize=8)
            ax.set_xticks([-3, 0, 3]); ax.set_yticks([])
            ax.tick_params(labelsize=7)
    fig.suptitle(f"Ultrasound pictures on the human retina at {f/1e6:g} MHz (simulated pressure; spot {s['fwhm_mm']:.2f} mm = {s['fwhm_deg']:.1f} deg; field 6 mm = 21 deg; axes in mm)", fontsize=10)
    fig.tight_layout()
    fig.savefig("results/ultrasound_pictures.png", dpi=110)
    print("saved")


if __name__ == "__main__":
    main()
