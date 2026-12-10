"""Paired metrics for robot-body-conditioned generation (pure torch/numpy; no external metric libs).

Per generated video vs. the real RGB (same episode, same frames) and vs. the robot render:
  * PSNR / SSIM over the full frame and inside the robot mask (appearance + action adherence)
  * silhouette agreement: IoU between the render mask and the generated frame's "robot-ness" (optional external masks)
  * normal consistency: cosine between the render normals and normals estimated from the generated frame (see
    geometry.py) inside the robot mask
  * all of the above per horizon bin so drift over long rollouts is visible.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

HORIZON_BINS = [(1, 20), (21, 80), (81, 160), (161, 320), (321, 640), (641, 10**9)]


def _to_t(x: np.ndarray | torch.Tensor) -> torch.Tensor:
    t = torch.as_tensor(x)
    if t.dtype == torch.uint8:
        t = t.float() / 255.0
    return t.float()


def psnr(a: torch.Tensor, b: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """a,b [T,H,W,C] in [0,1]; mask [T,H,W] in {0,1} or None -> per-frame PSNR [T] (nan if a frame has no mask)."""
    err = (a - b) ** 2
    if mask is None:
        mse = err.flatten(1).mean(1)
    else:
        m = mask[..., None].expand_as(err)
        mse = (err * m).flatten(1).sum(1) / m.flatten(1).sum(1).clamp_min(1.0)
        mse = torch.where(m.flatten(1).sum(1) > 0, mse, torch.full_like(mse, float("nan")))
    return 10.0 * torch.log10(1.0 / mse.clamp_min(1e-10))


def _gauss(win: int = 11, sigma: float = 1.5, device=None) -> torch.Tensor:
    x = torch.arange(win, dtype=torch.float32, device=device) - (win - 1) / 2
    g = torch.exp(-(x**2) / (2 * sigma**2))
    g = g / g.sum()
    return g[:, None] @ g[None, :]


def ssim(a: torch.Tensor, b: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Gaussian-window SSIM per frame; a,b [T,H,W,C] in [0,1]. With a mask, averages the SSIM map inside it."""
    t, h, w, c = a.shape
    x = a.permute(0, 3, 1, 2)
    y = b.permute(0, 3, 1, 2)
    k = _gauss(device=a.device)[None, None].repeat(c, 1, 1, 1)
    mu_x = F.conv2d(x, k, padding=5, groups=c)
    mu_y = F.conv2d(y, k, padding=5, groups=c)
    sxx = F.conv2d(x * x, k, padding=5, groups=c) - mu_x**2
    syy = F.conv2d(y * y, k, padding=5, groups=c) - mu_y**2
    sxy = F.conv2d(x * y, k, padding=5, groups=c) - mu_x * mu_y
    c1, c2 = 0.01**2, 0.03**2
    s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x**2 + mu_y**2 + c1) * (sxx + syy + c2))
    s = s.mean(1)  # [T,H,W]
    if mask is None:
        return s.flatten(1).mean(1)
    m = mask
    num = (s * m).flatten(1).sum(1)
    den = m.flatten(1).sum(1)
    return torch.where(den > 0, num / den.clamp_min(1.0), torch.full_like(num, float("nan")))


def iou(m1: torch.Tensor, m2: torch.Tensor) -> torch.Tensor:
    """Per-frame IoU of binary masks [T,H,W]."""
    inter = ((m1 > 0.5) & (m2 > 0.5)).flatten(1).sum(1).float()
    union = ((m1 > 0.5) | (m2 > 0.5)).flatten(1).sum(1).float()
    return torch.where(union > 0, inter / union.clamp_min(1.0), torch.full_like(inter, float("nan")))


def normal_cosine(n_pred: torch.Tensor, n_ref: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean cosine similarity inside mask; n_* [T,H,W,3] unit (or zero) vectors."""
    cos = (n_pred * n_ref).sum(-1)
    num = (cos * mask).flatten(1).sum(1)
    den = mask.flatten(1).sum(1)
    return torch.where(den > 0, num / den.clamp_min(1.0), torch.full_like(num, float("nan")))


def normal_angle_deg(n_pred: torch.Tensor, n_ref: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    cos = (n_pred * n_ref).sum(-1).clamp(-1, 1)
    ang = torch.rad2deg(torch.acos(cos))
    num = (ang * mask).flatten(1).sum(1)
    den = mask.flatten(1).sum(1)
    return torch.where(den > 0, num / den.clamp_min(1.0), torch.full_like(num, float("nan")))


# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class FrameMetrics:
    """Per-frame curves for one generated video (frame index 0 = first *generated* frame)."""
    psnr_full: np.ndarray
    ssim_full: np.ndarray
    psnr_robot: np.ndarray
    ssim_robot: np.ndarray
    psnr_bg: np.ndarray
    normal_cos: Optional[np.ndarray] = None
    normal_deg: Optional[np.ndarray] = None
    sil_iou: Optional[np.ndarray] = None

    def as_dict(self) -> dict:
        return {k: (None if v is None else np.asarray(v).tolist()) for k, v in self.__dict__.items()}


def frame_metrics(pred_rgb, gt_rgb, robot_mask, pred_normals=None, ref_normals=None, pred_mask=None,
                  device: str = "cpu") -> FrameMetrics:
    """pred_rgb/gt_rgb uint8 [T,H,W,3]; robot_mask uint8/float [T,H,W]; normals float [T,H,W,3] (OpenCV unit)."""
    a = _to_t(pred_rgb).to(device)
    b = _to_t(gt_rgb).to(device)
    m = _to_t(robot_mask).to(device)
    m = (m > 0.5).float()
    out = FrameMetrics(
        psnr_full=psnr(a, b).cpu().numpy(),
        ssim_full=ssim(a, b).cpu().numpy(),
        psnr_robot=psnr(a, b, m).cpu().numpy(),
        ssim_robot=ssim(a, b, m).cpu().numpy(),
        psnr_bg=psnr(a, b, 1.0 - m).cpu().numpy(),
    )
    if pred_normals is not None and ref_normals is not None:
        pn = torch.as_tensor(pred_normals).float().to(device)
        rn = torch.as_tensor(ref_normals).float().to(device)
        out.normal_cos = normal_cosine(pn, rn, m).cpu().numpy()
        out.normal_deg = normal_angle_deg(pn, rn, m).cpu().numpy()
    if pred_mask is not None:
        out.sil_iou = iou(_to_t(pred_mask).to(device), m).cpu().numpy()
    return out


def bin_curve(curve: np.ndarray, bins=HORIZON_BINS) -> dict[str, float]:
    """Mean of a per-frame curve per horizon bin (1-indexed horizons)."""
    out = {}
    for lo, hi in bins:
        seg = curve[lo - 1: min(hi, len(curve))]
        seg = seg[np.isfinite(seg)] if len(seg) else seg
        label = f"h{lo}-{hi}" if hi < 10**8 else f"h{lo}+"
        out[label] = float(seg.mean()) if len(seg) else float("nan")
    return out


def summarize(per_episode: dict[str, FrameMetrics]) -> dict:
    """Aggregate episodes -> {metric: {bin: mean}} plus the frame-weighted overall mean."""
    keys = ["psnr_full", "ssim_full", "psnr_robot", "ssim_robot", "psnr_bg", "normal_cos", "normal_deg", "sil_iou"]
    summary = {}
    for k in keys:
        curves = [getattr(fm, k) for fm in per_episode.values() if getattr(fm, k) is not None]
        if not curves:
            continue
        binned = [bin_curve(np.asarray(c)) for c in curves]
        agg = {}
        for b in binned[0]:
            vals = np.array([d[b] for d in binned], dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            agg[b] = float(vals.mean()) if len(vals) else float("nan")
        allv = np.concatenate([np.asarray(c)[np.isfinite(np.asarray(c))] for c in curves])
        agg["all"] = float(allv.mean()) if len(allv) else float("nan")
        summary[k] = agg
    return summary


def write_summary(path: Path | str, runs: dict[str, dict]) -> str:
    """runs: {run_label: summary dict}. Writes JSON + a markdown table; returns the markdown."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".json").write_text(json.dumps(runs, indent=1))
    lines = []
    metrics = sorted({m for s in runs.values() for m in s})
    for m in metrics:
        bins: list[str] = []
        for s in runs.values():
            for b in s.get(m, {}):
                if b not in bins:
                    bins.append(b)
        lines.append(f"\n### {m}\n")
        lines.append("| run | " + " | ".join(bins) + " |")
        lines.append("|---|" + "---|" * len(bins))
        for label, s in runs.items():
            if m not in s:
                continue
            cells = []
            for b in bins:
                v = s[m].get(b, float("nan"))
                cells.append("-" if v is None or v != v else f"{v:.3f}")
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
    md = "\n".join(lines)
    path.with_suffix(".md").write_text(md)
    return md
