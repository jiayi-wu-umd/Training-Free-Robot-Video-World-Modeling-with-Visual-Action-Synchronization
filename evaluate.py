"""Evaluation: fidelity metrics of one generated clip, and the paired bootstrap of the report.

    python evaluate.py clip --pred out.mp4 --real real.mp4 --mask mask.mp4 --lpips --out metrics.json
    python evaluate.py compare ours.csv no_action.csv --metric psnr --strata set

`clip` scores a generated video against the real video: PSNR, SSIM, PSNR inside the robot
mask (PSNR_r) and, with --lpips, LPIPS. As in the report, the metrics are averaged over
all predicted frames after the first, and the reference of a predicted frame is the real
frame nearest to its time stamp.

`compare` tests the difference between two methods with a paired bootstrap over units
(10,000 resamples). Each CSV has one row per unit: a `unit` column, the metric columns,
and optionally a column that names the set, so that units are resampled within each set.
"""
import argparse
import csv
import json

import imageio
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


# --------------------------------------------------------------------------- metrics
def psnr(a, b, mask=None):
    """Per-frame PSNR. a, b: (T, H, W, 3) in [0, 1]; mask: (T, H, W) in {0, 1} or None."""
    err = (a - b) ** 2
    if mask is None:
        mse = err.flatten(1).mean(1)
    else:
        m = mask[..., None].expand_as(err)
        count = m.flatten(1).sum(1)
        mse = (err * m).flatten(1).sum(1) / count.clamp_min(1.0)
        mse = torch.where(count > 0, mse, torch.full_like(mse, float("nan")))
    return 10.0 * torch.log10(1.0 / mse.clamp_min(1e-10))


def ssim(a, b):
    """Per-frame SSIM with an 11x11 Gaussian window (sigma 1.5). a, b: (T, H, W, 3) in [0, 1]."""
    c = a.shape[-1]
    x, y = a.permute(0, 3, 1, 2), b.permute(0, 3, 1, 2)
    g = torch.exp(-((torch.arange(11.0) - 5) ** 2) / (2 * 1.5**2))
    g = g / g.sum()
    k = (g[:, None] @ g[None, :])[None, None].repeat(c, 1, 1, 1)
    mu_x, mu_y = F.conv2d(x, k, padding=5, groups=c), F.conv2d(y, k, padding=5, groups=c)
    sxx = F.conv2d(x * x, k, padding=5, groups=c) - mu_x**2
    syy = F.conv2d(y * y, k, padding=5, groups=c) - mu_y**2
    sxy = F.conv2d(x * y, k, padding=5, groups=c) - mu_x * mu_y
    c1, c2 = 0.01**2, 0.03**2
    s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x**2 + mu_y**2 + c1) * (sxx + syy + c2))
    return s.flatten(1).mean(1)


def lpips_distance(a, b, batch=8):
    """Per-frame LPIPS (AlexNet). Needs `pip install lpips`."""
    import lpips

    net = lpips.LPIPS(net="alex", verbose=False).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(a), batch):
            x = a[i:i + batch].permute(0, 3, 1, 2) * 2 - 1
            y = b[i:i + batch].permute(0, 3, 1, 2) * 2 - 1
            out += net(x, y).flatten().tolist()
    return torch.tensor(out)


# --------------------------------------------------------------------------- video input
def read_video(path, size=None):
    """Read a video as float RGB in [0, 1], shape (T, H, W, 3); size=(W, H) resizes every frame."""
    frames = []
    reader = imageio.get_reader(path)
    for frame in reader:
        image = Image.fromarray(frame[..., :3])
        if size is not None and image.size != tuple(size):
            image = image.resize(size, Image.BICUBIC)
        frames.append(np.asarray(image))
    reader.close()
    return torch.from_numpy(np.stack(frames)).float() / 255.0


def nearest_frames(n_pred, pred_fps, n_real, real_fps):
    """Index of the real frame nearest in time to each predicted frame."""
    t = torch.arange(n_pred) / pred_fps
    return (t * real_fps).round().long().clamp(max=n_real - 1)


def score_clip(pred, real, mask=None, pred_fps=15.0, real_fps=15.0, with_lpips=False):
    """Metrics of one clip, averaged over all predicted frames after the first."""
    index = nearest_frames(len(pred), pred_fps, len(real), real_fps)
    real = real[index]
    curves = {"psnr": psnr(pred, real), "ssim": ssim(pred, real)}
    if mask is not None:
        curves["psnr_robot"] = psnr(pred, real, (mask[index] > 0.5).float())
    if with_lpips:
        curves["lpips"] = lpips_distance(pred, real)
    result = {"frames_scored": len(pred) - 1}
    for name, curve in curves.items():
        later = curve[1:]
        later = later[torch.isfinite(later)]
        result[name] = float(later.mean()) if len(later) else float("nan")
        result[name + "_per_frame"] = [float(v) for v in curve]
    return result


# --------------------------------------------------------------------------- statistics
def paired_bootstrap(diff, strata=None, resamples=10000, seed=0):
    """Mean paired difference with a 95 % percentile interval and a two-sided p-value.

    diff: per-unit differences (method A minus method B). strata: one label per unit;
    units are then resampled within each label, as in the pooled rows of the report.
    """
    diff = np.asarray(diff, dtype=np.float64)
    rng = np.random.default_rng(seed)
    if strata is None:
        groups = [np.arange(len(diff))]
    else:
        strata = np.asarray(strata)
        groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    sums = np.zeros(resamples)
    for idx in groups:
        draws = rng.integers(0, len(idx), size=(resamples, len(idx)))
        sums += diff[idx][draws].sum(axis=1)
    means = sums / len(diff)
    below, above = (means <= 0).sum(), (means >= 0).sum()
    p = min(1.0, (2 * min(below, above) + 1) / (resamples + 1))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"n": int(len(diff)), "mean_diff": float(diff.mean()), "ci_lo": float(lo), "ci_hi": float(hi), "p_value": float(p)}


def read_units(path, metric, strata):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for row in rows:
        if row.get(metric, "") in ("", "nan", "None"):
            continue  # a unit without this metric, e.g. no visible keypoint
        key = (row[strata], row["unit"]) if strata else row["unit"]
        out[key] = float(row[metric])
    return out


# --------------------------------------------------------------------------- command line
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("clip", help="fidelity metrics of one generated clip")
    c.add_argument("--pred", required=True, help="generated video")
    c.add_argument("--real", required=True, help="real video of the same unit; frame 0 is the initial frame")
    c.add_argument("--mask", help="robot mask video (white = robot), for PSNR inside the robot region")
    c.add_argument("--pred-fps", type=float, default=15.0)
    c.add_argument("--real-fps", type=float, default=15.0)
    c.add_argument("--lpips", action="store_true", help="also compute LPIPS (needs the lpips package)")
    c.add_argument("--out", help="write the metrics to this JSON file")

    b = sub.add_parser("compare", help="paired bootstrap between two per-unit CSV files")
    b.add_argument("a", help="per-unit metrics of method A")
    b.add_argument("b", help="per-unit metrics of method B")
    b.add_argument("--metric", required=True, help="name of the metric column")
    b.add_argument("--strata", help="column that names the set; units are resampled within each set")
    b.add_argument("--resamples", type=int, default=10000)
    b.add_argument("--seed", type=int, default=0)

    args = p.parse_args()
    if args.command == "clip":
        pred = read_video(args.pred)
        size = (pred.shape[2], pred.shape[1])
        real = read_video(args.real, size)
        mask = read_video(args.mask, size).mean(dim=-1) if args.mask else None
        result = score_clip(pred, real, mask, args.pred_fps, args.real_fps, args.lpips)
        for name, value in result.items():
            if not name.endswith("_per_frame"):
                print(f"{name}: {value:.4f}" if isinstance(value, float) else f"{name}: {value}")
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=1)
    else:
        a = read_units(args.a, args.metric, args.strata)
        b = read_units(args.b, args.metric, args.strata)
        keys = sorted(set(a) & set(b))
        if not keys:
            p.error("the two files share no unit with this metric")
        diff = [a[k] - b[k] for k in keys]
        strata = [k[0] for k in keys] if args.strata else None
        r = paired_bootstrap(diff, strata, args.resamples, args.seed)
        print(f"{args.metric}: A - B = {r['mean_diff']:+.4f}  95% CI [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]  "
              f"p = {r['p_value']:.4g}  (n = {r['n']} units)")


if __name__ == "__main__":
    main()
