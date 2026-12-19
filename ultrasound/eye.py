"""Human eye acoustic/thermal model for transcorneal retinal ultrasound.

Coordinates in metres. z = 0 at the anterior corneal apex, +z towards the retina.
The globe is a sphere of radius 12 mm centred at z = 12 mm (axial length 24 mm).
A 1 mm eyelid (skin) lies in front of the cornea and coupling gel fills the gap to
the transducer, so the device can sit on the closed eye like goggles.

Property sets (speed m/s, density kg/m^3, attenuation dB/cm/MHz, conductivity W/m/K,
specific heat J/kg/K, perfusion 1/s):
  "review2023": mean human ocular values from the table in PMC10334839 (Table 5).
  "hifu2015"  : lens/aqueous/vitreous attenuation from PMC4521448 (Table 3), which
                differ (vitreous 0.43 vs 0.01 dB/cm/MHz); used as a high-loss bound
                for vitreous and a low-loss bound for lens.
"""
import numpy as np

# name: (c, rho, alpha_db_cm_mhz, k, cp, perfusion_w)
BASE = {
    "gel":      (1500, 1000, 0.0025, 0.60, 4182, 0.0),
    "skin":     (1720, 1100, 1.71,   0.37, 3390, 0.002),   # eyelid; 19.7 Np/m/MHz
    "cornea":   (1640, 1000, 2.5,    0.58, 4178, 0.0),     # epithelium+stroma mix
    "aqueous":  (1537, 1000, 0.52,   0.58, 3997, 0.0),
    "lens":     (1637, 1060, 1.38,   0.40, 3000, 0.0),
    "vitreous": (1532, 1010, 0.01,   0.60, 3999, 0.0),
    "retina":   (1618,  970, 3.56,   0.57, 3680, 0.0),     # inner retina, no capillary credit
    "choroid":  (1612,  990, 6.95,   0.60, 3840, 0.10),    # very high blood flow
    "sclera":   (1618, 1030, 11.7,   0.58, 4178, 0.0),
    "orbit":    (1478,  950, 0.60,   0.21, 2348, 0.0005),  # orbital fat
}
HIFU2015 = dict(lens=0.78, aqueous=0.52, vitreous=0.43)

NAMES = list(BASE)
IDX = {n: i for i, n in enumerate(NAMES)}

R_GLOBE = 12e-3
Z_C = 12e-3
CORNEA_R = 7.8e-3          # anterior corneal radius
CORNEA_T = 0.55e-3
LIMBUS_R = 5.8e-3          # corneal radius in the plane
LENS_FRONT = 3.6e-3        # anterior lens pole
LENS_BACK = 7.6e-3         # posterior lens pole (4 mm thick)
LENS_RA, LENS_RP = 10e-3, 6e-3
LENS_EQ_R = 4.6e-3
RET_T, CHO_T, SCL_T = 0.25e-3, 0.25e-3, 1.0e-3
LID_T = 1.0e-3


def props(propset="review2023"):
    table = {n: list(v) for n, v in BASE.items()}
    if propset == "hifu2015":
        for n, a in HIFU2015.items():
            table[n][2] = a
    arr = np.array([table[n] for n in NAMES], dtype=float)
    return arr  # rows indexed by IDX


def label_slice(X, Y, z):
    """Tissue label for points (X, Y) at axial position z (scalar)."""
    rho = np.sqrt(X**2 + Y**2)
    lab = np.full(X.shape, IDX["gel"], dtype=np.int8)
    if z < -LID_T:
        return lab
    if z < 0:
        lab[:] = IDX["skin"]
        return lab
    r = np.sqrt(rho**2 + (z - Z_C) ** 2)           # distance from globe centre
    # corneal dome: anterior surface sphere radius CORNEA_R, apex at z=0
    zc_ant = CORNEA_R - np.sqrt(np.clip(CORNEA_R**2 - rho**2, 0, None))
    in_cornea_zone = rho < LIMBUS_R
    # behind the lid but outside the globe: orbit / eyelid tissue
    lab[:] = IDX["orbit"]
    globe_out = R_GLOBE
    in_globe = r < globe_out
    # sclera / choroid / retina shells
    lab[in_globe] = IDX["sclera"]
    lab[r < R_GLOBE - SCL_T] = IDX["choroid"]
    lab[r < R_GLOBE - SCL_T - CHO_T] = IDX["retina"]
    lab[r < R_GLOBE - SCL_T - CHO_T - RET_T] = IDX["vitreous"]
    # anterior segment: cornea + aqueous replace front of the globe
    front = in_cornea_zone & (z >= zc_ant)
    ant = front & (z < LENS_BACK + 1e-3) & (r < R_GLOBE + 2e-3)
    if z < 4e-3:
        lab[ant] = IDX["aqueous"]
        lab[front & (z < zc_ant + CORNEA_T)] = IDX["cornea"]
    # outside the limbus in front of the globe: sclera/orbit already set
    # lens: intersection of two spherical caps
    za = LENS_FRONT + LENS_RA - np.sqrt(np.clip(LENS_RA**2 - rho**2, 0, None))
    zp = LENS_BACK - LENS_RP + np.sqrt(np.clip(LENS_RP**2 - rho**2, 0, None))
    in_lens = (rho < LENS_EQ_R) & (z >= za) & (z <= zp)
    lab[in_lens] = IDX["lens"]
    # region between cornea and lens laterally (iris/ciliary) -> aqueous-like
    gap = (z >= 3e-3) & (z < LENS_BACK) & in_globe & (rho < R_GLOBE - 1.5e-3) & ~in_lens
    if z >= 4e-3:
        lab[gap & (r < R_GLOBE - SCL_T - CHO_T - RET_T)] = IDX["vitreous"]
    return lab


def retina_surface_z(x, y):
    """Axial position of the inner retina surface (posterior pole region)."""
    rr = R_GLOBE - SCL_T - CHO_T - RET_T / 2
    return Z_C + np.sqrt(np.clip(rr**2 - x**2 - y**2, 0, None))
