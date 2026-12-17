"""Export real 3D views for the touch-shape test (v6).

Renders each object from random angles at head height with scenes3d, then keeps:
- the depth edges (outline plus inner depth steps such as stair edges), cropped to the object,
- an ordered tracing path along those edges, with nearness at every point,
so the page can draw either a still edge picture or a moving point whose strength follows depth.

Usage: python3 export_real3d.py <out_json> [views_per_class]
"""
import json
import sys

import torch

from scenes3d import CLASSES, render

PICK = {"Person": "Person", "Dog": "Dog", "Car": "Car", "Stairs": "Stairs", "Chair": "Chair", "Doorway": "Door"}


def ordered_path(pts):
    """Greedy nearest-neighbour ordering of edge pixels; returns the points in tracing order."""
    pts = pts.tolist()
    if not pts:
        return []
    # start at the lowest-leftmost point so traces begin at the ground
    cur = max(pts, key=lambda p: (p[1], -p[0]))
    left = [p for p in pts if p is not cur]
    out = [cur]
    while left:
        j = min(range(len(left)), key=lambda i: (left[i][0] - cur[0]) ** 2 + (left[i][1] - cur[1]) ** 2)
        cur = left.pop(j)
        out.append(cur)
    return out


def export(views):
    items = []
    for name, label in PICK.items():
        c = CLASSES.index(name)
        got = 0
        while got < views:
            x, _, cover = render(c, 64)
            for k in range(x.shape[0]):
                if got >= views or cover[k] < 0.02:
                    continue
                near, edges = x[k, 0], x[k, 1]
                mask = near > 0
                ys, xs = torch.nonzero(mask, as_tuple=True)
                y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
                if y0 == 0 or x0 == 0 or y1 == near.shape[0] or x1 == near.shape[1]:
                    continue                      # cut off by the frame: skip
                e = edges > 0.08
                # outline pixels sit just outside the mask too; keep edge pixels within one pixel of the object
                grown = torch.nn.functional.max_pool2d(mask[None, None].float(), 3, 1, 1)[0, 0] > 0
                e = e & grown
                pe = torch.nonzero(e[y0 - 1:y1 + 1, x0 - 1:x1 + 1])  # (row, col) in the crop
                if len(pe) < 12:
                    continue
                # nearness at each edge pixel: the nearest object pixel around it
                nb = torch.nn.functional.max_pool2d(near[None, None], 3, 1, 1)[0, 0][y0 - 1:y1 + 1, x0 - 1:x1 + 1]
                path = ordered_path(pe[:, [1, 0]])
                trace = [[int(px), int(py), int(round(float(nb[py, px]) * 255))] for px, py in path]
                items.append({"label": label, "w": x1 - x0 + 2, "h": y1 - y0 + 2, "trace": trace})
                got += 1
    return items


if __name__ == "__main__":
    torch.manual_seed(7)
    out = sys.argv[1]
    views = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    items = export(views)
    json.dump({"labels": list(PICK.values()), "items": items}, open(out, "w"), separators=(",", ":"))
    print(len(items), "views;", sum(len(i["trace"]) for i in items) / len(items), "trace points on average")
