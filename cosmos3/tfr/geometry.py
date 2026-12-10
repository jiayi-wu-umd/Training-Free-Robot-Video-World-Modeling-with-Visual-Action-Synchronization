"""Frozen, differentiable geometry estimator used for geometric-consistency guidance and for evaluation.

MoGe-2 (ViT-L, normal head) predicts per-pixel unit normals from a single RGB frame.  We use it in two roles:
  * guidance: loss between MoGe normals of the *current denoised estimate* and the rendered robot normals inside
    the robot mask; gradients flow through MoGe (frozen weights) back into the frame.
  * evaluation: the same estimator on the final frames (no gradients).

Conventions: MoGe normals are in the OpenCV camera frame (x right, y down, z forward) with camera-facing surfaces
having negative z; the DROID renders are OpenGL (see data.normals_gl_to_cv).  `normal_sign` lets you flip if a
different estimator is plugged in; the sign is verified once on a real frame by `check_convention`.
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

_THIRD_PARTY = Path(__file__).resolve().parents[1] / "third_party"
if str(_THIRD_PARTY) not in sys.path:
    sys.path.insert(0, str(_THIRD_PARTY))

MOGE_NORMAL_REPO = "Ruicheng/moge-2-vitl-normal"


def _moge_weights() -> str:
    env = os.environ.get("MOGE_WEIGHTS")
    if env:
        return env
    hits = sorted(glob.glob(os.path.expanduser(
        f"~/.cache/huggingface/hub/models--{MOGE_NORMAL_REPO.replace('/', '--')}/snapshots/*/model.pt")))
    if not hits:
        raise FileNotFoundError(f"MoGe weights not cached for {MOGE_NORMAL_REPO}; set MOGE_WEIGHTS")
    return hits[-1]


class NormalEstimator(torch.nn.Module):
    """Thin wrapper: frames [B,3,H,W] in [0,1] -> unit normals [B,H,W,3] (+ validity mask)."""

    def __init__(self, device: torch.device | str = "cuda", dtype: torch.dtype = torch.bfloat16,
                 num_tokens: int = 1800, normal_sign: float = 1.0, weights: Optional[str] = None):
        super().__init__()
        from moge.model.v2 import MoGeModel  # vendored under third_party/

        self.model = MoGeModel.from_pretrained(weights or _moge_weights()).to(device=device, dtype=dtype).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.num_tokens = int(num_tokens)
        self.normal_sign = float(normal_sign)
        self.dtype = dtype
        self.device = torch.device(device)

    def forward(self, frames: torch.Tensor, num_tokens: Optional[int] = None) -> dict[str, torch.Tensor]:
        """frames [B,3,H,W] float in [0,1] (any dtype/device; grads pass through)."""
        x = frames.to(self.device, self.dtype).clamp(0, 1)
        with torch.autocast(device_type="cuda", dtype=self.dtype, enabled=self.device.type == "cuda"):
            out = self.model(x, num_tokens=num_tokens or self.num_tokens)
        normal = out["normal"].float() * self.normal_sign  # [B,H,W,3]
        normal = F.normalize(normal, dim=-1, eps=1e-6)
        res = {"normal": normal}
        if "mask" in out:
            res["mask"] = out["mask"].float()  # [B,H,W] validity prob
        if "points" in out:
            res["points"] = out["points"].float()
        return res

    @torch.no_grad()
    def predict_video(self, frames_u8, batch: int = 8, num_tokens: Optional[int] = None) -> torch.Tensor:
        """uint8 numpy/tensor [T,H,W,3] -> normals [T,H,W,3] float32 (cpu)."""
        t = torch.as_tensor(frames_u8)
        outs = []
        for i in range(0, t.shape[0], batch):
            x = t[i:i + batch].permute(0, 3, 1, 2).float() / 255.0
            outs.append(self(x, num_tokens)["normal"].cpu())
        return torch.cat(outs, 0)


def masked_normal_loss(n_pred: torch.Tensor, n_ref: torch.Tensor, mask: torch.Tensor,
                       kind: str = "cosine") -> torch.Tensor:
    """n_pred/n_ref [B,H,W,3]; mask [B,H,W] in [0,1]. Mean over the mask of (1 - cos) or angular error."""
    cos = (n_pred * n_ref).sum(-1).clamp(-1.0, 1.0)
    if kind == "cosine":
        per = 1.0 - cos
    elif kind == "angle":
        per = torch.acos(cos.clamp(-1 + 1e-5, 1 - 1e-5))
    else:
        raise ValueError(kind)
    return (per * mask).sum() / mask.sum().clamp_min(1.0)


def ring_mask(mask: torch.Tensor, radius: int = 12) -> torch.Tensor:
    """Band of background pixels around the mask: dilate(mask) - mask.  mask [B,H,W] in {0,1}."""
    m = mask[:, None]
    d = F.max_pool2d(m, kernel_size=2 * radius + 1, stride=1, padding=radius)
    return (d - m).clamp(0, 1)[:, 0]


def depth_order_loss(points: torch.Tensor, mask: torch.Tensor, valid: Optional[torch.Tensor] = None,
                     margin: float = 0.05, radius: int = 12) -> torch.Tensor:
    """Silhouette cue without appearance: inside the rendered robot mask the generated surface must be CLOSER to the
    camera than the background ring around it.  points [B,H,W,3] (MoGe camera-space, z forward); depth is normalised
    per frame by its median so the hinge margin is relative.  Returns a scalar."""
    z = points[..., 2]
    if valid is None:
        valid = torch.ones_like(z)
    vz = torch.where(valid > 0.5, z, torch.nan)
    med = torch.nanmedian(vz.flatten(1), dim=1).values.clamp_min(1e-3)  # [B]
    d = z / med[:, None, None]
    ring = ring_mask(mask, radius) * valid
    m = mask * valid
    ring_depth = (d * ring).flatten(1).sum(1) / ring.flatten(1).sum(1).clamp_min(1.0)  # [B]
    hinge = F.relu(d - ring_depth[:, None, None] + margin) * m
    has = (m.flatten(1).sum(1) > 0) & (ring.flatten(1).sum(1) > 0)
    per = hinge.flatten(1).sum(1) / m.flatten(1).sum(1).clamp_min(1.0)
    return (per * has).sum() / has.sum().clamp_min(1)


def background_normal_loss(n_pred: torch.Tensor, n_bg_ref: torch.Tensor, exclude: torch.Tensor, radius: int = 16) -> torch.Tensor:
    """Weak static-scene prior: away from the (dilated) robot regions, normals should match the first real frame's.
    n_pred/n_bg_ref [B,H,W,3]; exclude [B,H,W] union of robot masks (t and 0)."""
    ex = F.max_pool2d(exclude[:, None], kernel_size=2 * radius + 1, stride=1, padding=radius)[:, 0]
    w = (1.0 - ex).clamp(0, 1)
    cos = (n_pred * n_bg_ref).sum(-1).clamp(-1, 1)
    return ((1.0 - cos) * w).sum() / w.sum().clamp_min(1.0)


@torch.no_grad()
def check_convention(est: NormalEstimator, rgb_u8, normals_cv_ref, mask) -> dict:
    """Sanity check on a real frame: mean cosine between MoGe normals and the render normals inside the robot mask
    for both signs.  Returns a dict with the better sign; the caller should assert it is +1."""
    x = torch.as_tensor(rgb_u8)[None].permute(0, 3, 1, 2).float() / 255.0
    n = est(x)["normal"][0].cpu()
    ref = torch.as_tensor(normals_cv_ref).float()
    m = torch.as_tensor(mask).float()
    m = (m > 0.5).float()
    cos = ((n * ref).sum(-1) * m).sum() / m.sum().clamp_min(1)
    return {"mean_cos_sign_plus": float(cos), "mean_cos_sign_minus": float(-cos),
            "best_sign": 1.0 if cos >= 0 else -1.0, "mean_z_pred": float((n[..., 2] * m).sum() / m.sum().clamp_min(1)),
            "mean_z_ref": float((ref[..., 2] * m).sum() / m.sum().clamp_min(1))}
