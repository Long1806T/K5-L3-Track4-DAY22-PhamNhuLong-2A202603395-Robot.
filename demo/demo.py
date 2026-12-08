"""Depth completion demo: how many depth points do we need to reach an allowed error?

Data: 8 real RGB-D frames of TUM freiburg1_xyz (CC BY 4.0), shipped in the Day 22 repo.
For each frame we keep a fraction of the valid depth pixels (simulated sparse LiDAR / ToF),
fill the rest by interpolation, and score ONLY the valid pixels that were not given as input.

Sampling patterns
- random : uniform random pixels (optimistic, like the Day 22 lab)
- lines  : a few horizontal scan lines (LiDAR-like: dense along rows, big gaps between rows)

Methods: nearest, linear (scipy griddata; linear falls back to nearest outside the hull).
Metrics: AbsRel, RMSE (m), xyz_p95 (m, 3D error along the ray), split into edge / flat pixels.

Run:  python demo.py      (writes results.csv, summary.txt, curve.png, example.png)
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROBOT = Path(__file__).resolve().parent.parent / "src" / "robot"
sys.path.insert(0, str(ROBOT))
from perc3d import tum  # noqa: E402

OUT = Path(__file__).resolve().parent
FRACTIONS = [0.002, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20]
METHODS = ["nearest", "linear"]
TOLERANCES_M = [0.05, 0.10]          # allowed xyz_p95 error
EDGE_JUMP_M = 0.10                   # a pixel is "edge" if a 3x3 neighbour differs by > 10 cm


def sample_lines(depth, fraction, seed):
    """LiDAR-like: every row_step-th row (scan line), every col_step-th column along it.

    row_step = 12 (20 scan lines on 240 rows) while possible; col_step is chosen so the kept
    fraction ~= fraction. Random row offset per frame."""
    rng = np.random.default_rng(seed)
    row_step = 12 if fraction <= 1 / 12 else max(1, int(round(1 / fraction)))
    col_step = max(1, int(round(1 / (fraction * row_step))))
    sparse = np.full(depth.shape, np.nan)
    rows = np.arange(rng.integers(row_step), depth.shape[0], row_step)
    cols = np.arange(rng.integers(col_step), depth.shape[1], col_step)
    sparse[np.ix_(rows, cols)] = depth[np.ix_(rows, cols)]
    return sparse


def edge_mask(depth):
    d = np.where(np.isfinite(depth), depth, np.nan)
    pad = np.pad(d, 1, mode="edge")
    h, w = d.shape
    jump = np.zeros(d.shape)
    for dv in (0, 1, 2):
        for du in (0, 1, 2):
            with np.errstate(invalid="ignore"):
                diff = np.abs(pad[dv:dv + h, du:du + w] - d)
            jump = np.fmax(jump, np.nan_to_num(diff, nan=0.0))
    return jump > EDGE_JUMP_M


def ray_length(shape, K):
    v, u = np.mgrid[0:shape[0], 0:shape[1]]
    return np.sqrt(((u - K[0, 2]) / K[0, 0]) ** 2 + ((v - K[1, 2]) / K[1, 1]) ** 2 + 1)


def score(pred, gt, mask, ray):
    p, g = pred[mask], gt[mask]
    xyz = np.abs(p - g) * ray[mask]
    return {"abs_rel": float(np.mean(np.abs(p - g) / g)),
            "rmse": float(np.sqrt(np.mean((p - g) ** 2))),
            "xyz_p95_m": float(np.percentile(xyz, 95)),
            "pixels": int(mask.sum())}


def main():
    K = tum.intrinsics()
    rows = []
    example = None
    for index, entry in enumerate(tum.frames()):
        rgb, depth = tum.load(entry)
        ray = ray_length(depth.shape, K)
        edges = edge_mask(depth)
        for pattern in ("random", "lines"):
            for fraction in FRACTIONS:
                if pattern == "random":
                    sparse = tum.sample_sparse(depth, fraction, seed=index)
                else:
                    sparse = sample_lines(depth, fraction, seed=index)
                given = np.isfinite(sparse)
                target = np.isfinite(depth) & ~given          # never score the input pixels
                kept = given.sum() / np.isfinite(depth).sum()
                for method in METHODS:
                    dense = tum.interpolate(sparse, method)
                    for region, mask in (("all", target), ("edge", target & edges), ("flat", target & ~edges)):
                        r = score(dense, depth, mask, ray)
                        rows.append({"frame": index, "pattern": pattern, "fraction": fraction,
                                     "kept_fraction": round(float(kept), 5), "method": method,
                                     "region": region, **{k: (round(v, 6) if isinstance(v, float) else v)
                                                          for k, v in r.items()}})
                    if index == 0 and pattern == "random" and fraction == 0.01:
                        example = example or {"rgb": rgb, "depth": depth, "sparse": sparse}
                        example[method] = dense
        print(f"frame {index} done")

    with (OUT / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # mean over the 8 frames
    def mean(pattern, fraction, method, region, key):
        return float(np.mean([r[key] for r in rows if r["pattern"] == pattern and r["fraction"] == fraction
                              and r["method"] == method and r["region"] == region]))

    lines = ["Depth completion on TUM freiburg1_xyz, 8 frames, 320x240, scored on held-out valid pixels",
             "", f"{'pattern':8} {'frac':>6} {'method':8} {'AbsRel':>7} {'RMSE':>7} {'p95 all':>8} "
                 f"{'p95 edge':>9} {'p95 flat':>9}"]
    for pattern in ("random", "lines"):
        for fraction in FRACTIONS:
            for method in METHODS:
                lines.append(f"{pattern:8} {fraction:6.3f} {method:8} "
                             f"{mean(pattern, fraction, method, 'all', 'abs_rel'):7.4f} "
                             f"{mean(pattern, fraction, method, 'all', 'rmse'):7.4f} "
                             f"{mean(pattern, fraction, method, 'all', 'xyz_p95_m'):8.4f} "
                             f"{mean(pattern, fraction, method, 'edge', 'xyz_p95_m'):9.4f} "
                             f"{mean(pattern, fraction, method, 'flat', 'xyz_p95_m'):9.4f}")
    lines += ["", "Minimum fraction of depth points so that mean xyz_p95 (all held-out pixels) <= tolerance:"]
    for tol in TOLERANCES_M:
        for pattern in ("random", "lines"):
            for method in METHODS:
                ok = [f for f in FRACTIONS if mean(pattern, f, method, "all", "xyz_p95_m") <= tol]
                lines.append(f"  tol {tol * 100:.0f} cm  {pattern:7} {method:8}: "
                             + (f"{min(ok) * 100:.1f} %" if ok else f"not reached up to {FRACTIONS[-1] * 100:.0f} %"))
    text = "\n".join(lines)
    (OUT / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, region in zip(axes, ("all", "edge")):
        for pattern, style in (("random", "-"), ("lines", "--")):
            for method, marker in (("nearest", "o"), ("linear", "s")):
                ax.plot([f * 100 for f in FRACTIONS],
                        [mean(pattern, f, method, region, "xyz_p95_m") for f in FRACTIONS],
                        style, marker=marker, label=f"{method} / {pattern}")
        for tol in TOLERANCES_M:
            ax.axhline(tol, color="grey", lw=0.8, ls=":")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("% depth points given")
        ax.set_ylabel("xyz p95 error (m)")
        ax.set_title(f"TUM, 8 frames, {region} pixels")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "curve.png", dpi=130)

    if example:
        gt = example["depth"]
        vmin, vmax = np.nanpercentile(gt, [2, 98])
        panels = [("RGB", example["rgb"], None), ("GT depth", gt, "viridis"),
                  ("1 % points", example["sparse"], "viridis"), ("nearest", example["nearest"], "viridis"),
                  ("linear", example["linear"], "viridis"),
                  ("|linear - GT| (m)", np.abs(example["linear"] - gt), "magma"),
                  ("|nearest - GT| (m)", np.abs(example["nearest"] - gt), "magma")]
        fig, axes = plt.subplots(1, len(panels), figsize=(3 * len(panels), 2.8))
        for ax, (title, img, cmap) in zip(axes, panels):
            if cmap is None:
                ax.imshow(img)
            elif cmap == "magma":
                ax.imshow(img, cmap=cmap, vmin=0, vmax=0.3)
            else:
                shown = np.where(np.isfinite(img), img, np.nan)
                if title.startswith("1 %"):   # dilate the dots so they are visible
                    from scipy.ndimage import grey_dilation
                    shown = grey_dilation(np.nan_to_num(shown, nan=0), size=3)
                    shown = np.where(shown > 0, shown, np.nan)
                ax.imshow(shown, cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(OUT / "example.png", dpi=110)


if __name__ == "__main__":
    main()
