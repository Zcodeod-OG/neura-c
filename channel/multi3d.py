"""Semantic code for scenes with several objects: what to say, and in which order.

Scenes: 1 to 3 of the 10 objects from scenes3d.py, each in a different direction sector (left, ahead, right),
at random distances in front of the head-height depth camera. Objects may partly hide each other.

Order rule: announce the nearest object first, then the next nearest. At most two objects are announced; a
third, furthest one is left out. A sector network reads the 64 x 64 depth image and reports, for each of the
three directions, which object is there (or none) and how far away it is. The message is then built from that:
the two nearest reported objects, nearest first, each as what, where and near (< 3 m).
(A first version predicted the two message slots directly; it had to learn the ordering itself and got only
59% of whole messages right.)

The test page plays slot 1 then slot 2, so the listener hears the network's own answers, mistakes included.

Usage: python3 multi3d.py <out_json> [patterns_json] [scenes_train] [scenes_test] [epochs]
"""
import json
import math
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import scenes3d as s3

DIRECTIONS = ["Left", "Ahead", "Right"]
SECTOR, NEAR_M, ND, NONE = 20.0, 3.0, 3, 10
CHUNK = 25                       # scenes in a chunk share their object classes (the renderer batches per class)
MIN_PIXELS = 12                  # an object must show at least this many pixels to count as present
EXPORT = 40


def view_multi(objs, b):
    """objs: list of (sdf, yaw [b], pos [b, 3]). Returns near/edge image [b,2,64,64], thumb [b,32,32], pixels [b,K]."""
    cam = torch.tensor([[0.0, s3.CAM_H, 0.0]]).expand(b, 3)
    fwd = F.normalize(torch.tensor([[0.0, 0.7 - s3.CAM_H, -6.0]]), dim=1).expand(b, 3)
    right = F.normalize(torch.cross(fwd, torch.tensor([[0.0, 1.0, 0.0]]).expand(b, 3), dim=1), dim=1)
    up = torch.cross(right, fwd, dim=1)
    t = torch.linspace(-1, 1, s3.RES) * math.tan(s3.FOV / 2)
    yy, xx = torch.meshgrid(-t, t, indexing="ij")
    dirs = F.normalize(fwd[:, None] + xx.reshape(1, -1, 1) * right[:, None] + yy.reshape(1, -1, 1) * up[:, None], dim=-1)

    def each(p):
        out = []
        for sdf, yaw, pos in objs:
            q = p - pos[:, None]
            c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
            q = torch.stack([c * q[..., 0] - s * q[..., 2], q[..., 1], s * q[..., 0] + c * q[..., 2]], -1)
            out.append(sdf(q))
        return torch.stack(out, -1)

    def world(p):
        return each(p).min(-1).values

    o = cam[:, None].expand_as(dirs)
    depth = torch.full(dirs.shape[:2], 0.3)
    for _ in range(s3.STEPS):
        depth = depth + world(o + dirs * depth[..., None]).clamp(min=0) * 0.9
    d_all = each(o + dirs * depth[..., None])
    hit = d_all.min(-1).values < 2e-3 * depth.clamp(min=1)
    far = 30.0
    t_ground = torch.where(dirs[..., 1] < -1e-4, -s3.CAM_H / dirs[..., 1].clamp(max=-1e-4), torch.full_like(depth, far))
    mask = hit & (depth < t_ground)
    who = d_all.argmin(-1)
    pixels = torch.stack([(mask & (who == k)).sum(1) for k in range(len(objs))], 1)
    zdepth = torch.where(mask, depth, t_ground.clamp(max=far))
    p = o + dirs * zdepth[..., None]
    e = 1e-3
    n = torch.stack([world(p + torch.tensor([e, 0, 0])) - world(p - torch.tensor([e, 0, 0])),
                     world(p + torch.tensor([0, e, 0])) - world(p - torch.tensor([0, e, 0])),
                     world(p + torch.tensor([0, 0, e])) - world(p - torch.tensor([0, 0, e]))], -1)
    shade = (F.normalize(n, dim=-1) * F.normalize(torch.tensor([0.4, 0.8, 0.5]), dim=0)).sum(-1).clamp(min=0) * 0.75 + 0.25
    img = torch.where(mask, shade, (0.15 + 0.15 * (1.5 / zdepth).clamp(0, 1)) * (t_ground < far))
    near = torch.where(mask, (1.5 / depth).clamp(0, 1), torch.zeros_like(depth)).reshape(b, 1, s3.RES, s3.RES)
    sob = torch.tensor([[[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]]], dtype=torch.float32)
    gx, gy = F.conv2d(near, sob, padding=1), F.conv2d(near, sob.transpose(2, 3), padding=1)
    edges = (torch.sqrt(gx ** 2 + gy ** 2) / 2).clamp(0, 1)
    thumb = F.adaptive_avg_pool2d(img.reshape(b, 1, s3.RES, s3.RES), s3.THUMB)[:, 0]
    return torch.cat([near, edges], 1), thumb, pixels


def chunk(g):
    """One chunk of CHUNK scenes sharing object classes. Returns images, thumbs and labels [b, 2, 3] (what, where, near)."""
    k = int(torch.randint(1, 4, (1,), generator=g))
    classes = torch.randint(0, 10, (k,), generator=g).tolist()
    b = CHUNK
    sectors = torch.stack([torch.randperm(ND, generator=g)[:k] for _ in range(b)])          # [b, k], all different
    objs, dist, sect = [], [], []
    for j, c in enumerate(classes):
        sdf, _ = s3.BUILDERS[c](b)
        lo, hi = (3.0, 9.0) if c == 4 else (1.5, 6.0)
        d = lo + (hi - lo) * torch.rand(b, generator=g)
        az = (sectors[:, j] - ND / 2 + torch.rand(b, generator=g)) * SECTOR
        az = az.clamp((-ND / 2) * SECTOR + 2, (ND / 2) * SECTOR - 2)
        pos = torch.stack([d * torch.sin(torch.deg2rad(az)), torch.zeros(b), -d * torch.cos(torch.deg2rad(az))], 1)
        objs.append((sdf, 2 * math.pi * torch.rand(b, generator=g), pos))
        dist.append(d); sect.append(sectors[:, j])
    img, thumb, pixels = view_multi(objs, b)
    dist, sect = torch.stack(dist, 1), torch.stack(sect, 1)
    seen = pixels >= MIN_PIXELS
    dist = torch.where(seen, dist, torch.full_like(dist, 1e9))
    order = dist.argsort(1)
    cls = torch.tensor(classes)[None].expand(b, k)
    labels = torch.full((b, 2, 3), -1, dtype=torch.long)
    labels[:, :, 0] = NONE
    for slot in range(min(2, k)):
        o = order[:, slot]
        present = seen.gather(1, o[:, None])[:, 0]
        r = torch.arange(b)
        labels[present, slot, 0] = cls[r, o][present]
        labels[present, slot, 1] = sect[r, o][present]
        labels[present, slot, 2] = (dist[r, o] < NEAR_M).long()[present]
    sector = torch.full((b, ND), NONE, dtype=torch.long)
    sdist = torch.zeros(b, ND)
    for j in range(k):
        r = torch.arange(b)[seen[:, j]]
        sector[r, sect[r, j]] = cls[r, j]
        sdist[r, sect[r, j]] = dist[r, j]
    keep = labels[:, 0, 0] != NONE
    return img[keep].half(), (thumb[keep] * 255).byte(), labels[keep], seen[keep].sum(1), sector[keep], sdist[keep]


def make(n, seed):
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    X, T, L, K, S, D = [], [], [], [], [], []
    while sum(len(x) for x in X) < n:
        x, t, l, k, sc, sd = chunk(g)
        X.append(x); T.append(t); L.append(l); K.append(k); S.append(sc); D.append(sd)
    return tuple(torch.cat(a)[:n] for a in (X, T, L, K, S, D))


class SectorNet(nn.Module):
    """For each direction sector: object class or none (11-way), and log distance."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(4))
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(128 * 16, 512), nn.ReLU(), nn.Dropout(0.2), nn.Linear(512, ND * 12))

    def forward(self, x):
        o = self.fc(self.conv(x)).reshape(-1, ND, 12)
        return o[..., :11], o[..., 11]


def loss_fn(out, sector, sdist):
    logits, logd = out
    m = sector != NONE
    return F.cross_entropy(logits.reshape(-1, 11), sector.reshape(-1)) + F.smooth_l1_loss(logd[m], sdist[m].log())


def message(logits, logd):
    """Sector predictions -> two message slots [b, 2, 3] (what, where, near), nearest first; empty slot = NONE."""
    cls = logits.argmax(-1)
    d = torch.where(cls != NONE, logd.exp(), torch.full_like(logd, 1e9))
    order = d.argsort(1)
    msg = torch.full((len(cls), 2, 3), -1, dtype=torch.long)
    msg[:, :, 0] = NONE
    r = torch.arange(len(cls))
    for slot in range(2):
        o = order[:, slot]
        ok = cls[r, o] != NONE
        msg[ok, slot, 0] = cls[r, o][ok]
        msg[ok, slot, 1] = o[ok]
        msg[ok, slot, 2] = (d[r, o] < NEAR_M).long()[ok]
    return msg


if __name__ == "__main__":
    torch.set_num_threads(4)
    out = sys.argv[1]
    pat_out = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else None
    ntr = int(sys.argv[3]) if len(sys.argv) > 3 else 16000
    nte = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
    epochs = int(sys.argv[5]) if len(sys.argv) > 5 else 25
    t0 = time.time()
    Xtr, _, Ltr, Ktr, Str, Dtr = make(ntr, 0)
    print("train rendered", len(Xtr), f"{time.time()-t0:.0f}s", flush=True)
    Xte, Tte, Lte, Kte, Ste, Dte = make(nte, 1)
    print("test rendered", len(Xte), "objects per scene", torch.bincount(Kte).tolist(), f"{time.time()-t0:.0f}s", flush=True)
    torch.manual_seed(0)
    net = SectorNet()
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 128):
            idx = perm[i:i + 128]
            x, sec, sd = Xtr[idx].float(), Str[idx], Dtr[idx]
            if torch.rand(1) < 0.5:                                   # mirror: left and right swap
                x, sec, sd = x.flip(-1), sec.flip(1), sd.flip(1)
            loss = loss_fn(net(x), sec, sd)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        print("epoch", ep, round(loss.item(), 3), f"{time.time()-t0:.0f}s", flush=True)
    net.eval()
    with torch.no_grad():
        msg = torch.cat([message(*net(Xte[i:i + 500].float())) for i in range(0, len(Xte), 500)])
    pa, pw, pn = msg[:, :, 0], msg[:, :, 1], msg[:, :, 2]
    res = {"classes": s3.CLASSES, "directions": DIRECTIONS, "near_m": NEAR_M, "n_train": len(Xtr), "n_test": len(Xte),
           "objects_per_scene_test": torch.bincount(Kte).tolist()}
    for slot in (0, 1):
        present = Lte[:, slot, 0] != NONE
        ok_a = pa[:, slot] == Lte[:, slot, 0]
        ok_w = (pw[:, slot] == Lte[:, slot, 1]) | ~present
        ok_n = (pn[:, slot] == Lte[:, slot, 2]) | ~present
        allok = ok_a & ok_w & ok_n
        res[f"slot{slot+1}"] = {"present_share": present.float().mean().item(),
                               "what": ok_a[present].float().mean().item(), "where": ok_w[present].float().mean().item(),
                               "near": ok_n[present].float().mean().item(), "all_three": allok[present].float().mean().item(),
                               "says_none_correctly": (ok_a[~present]).float().mean().item() if (~present).any() else None}
        res[f"slot{slot+1}_all_ok"] = allok
    first_ok = res.pop("slot1_all_ok"); second_ok = res.pop("slot2_all_ok")
    res["first_message_right"] = first_ok.float().mean().item()
    res["whole_message_right"] = (first_ok & second_ok).float().mean().item()
    res["by_objects_in_scene"] = {int(k): (first_ok & second_ok)[Kte == k].float().mean().item() for k in Kte.unique()}
    print(json.dumps(res, indent=1), flush=True)
    json.dump(res, open(out, "w"), indent=1)
    if pat_out:
        g = torch.Generator().manual_seed(5)
        idx = torch.randperm(len(Xte), generator=g)[:EXPORT].tolist()
        json.dump({"classes": s3.CLASSES, "directions": DIRECTIONS,
                   "truth": [Lte[i].tolist() for i in idx],
                   "said": [[[int(pa[i, s]), int(pw[i, s]), int(pn[i, s])] for s in (0, 1)] for i in idx],
                   "objects": [int(Kte[i]) for i in idx],
                   "thumbs": [bytes(Tte[i].flatten().tolist()).hex() for i in idx]},
                  open(pat_out, "w"), separators=(",", ":"))
