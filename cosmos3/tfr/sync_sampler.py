"""Synchronized, geometry-guided sampler on top of the frozen Cosmos3-Nano velocity network.

Flow matching: x_t = sigma*eps + (1-sigma)*x0, v = eps - x0, Tweedie x0_hat = x_t - sigma*v.
Each step: predict v (with text CFG) -> x0_hat -> hooks edit x0_hat -> deterministic update
    eps_hat = (x_t - (1-sigma)*x0_hat) / sigma ;  x_{t'} = (1-sigma')*x0_hat + sigma'*eps_hat
(which equals the Euler flow step when x0_hat is left untouched) -> re-impose clean context frames.

Hooks (both training-free):
  RenderSync      diffusion synchronization with the fixed render instance: x0 <- x0 + lam_k * M_lat * (z_R - x0)
  NormalGuidance  geometric-consistency guidance: decode a few latent frames with grad, MoGe normals vs rendered
                  normals inside the robot mask, normalised gradient step on x0 (MPGD-style, no DiT backprop).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F

from . import cosmos_nano, data, geometry


# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class SamplerConfig:
    num_steps: int = 30
    guidance: float = 6.0           # text CFG scale (1.0 = cond only, one forward per step)
    shift: Optional[float] = None   # None -> training shift for the resolution (480p: 5)
    seed: int = 0
    log_every: int = 5
    # WorldForge-style intra-step recursive refinement: after the hooks edit x0, re-noise to the CURRENT sigma with fresh
    # noise and re-predict (predictor-corrector, +1 forward) while k/n in [irr_start, irr_end)
    irr: bool = False
    irr_start: float = 0.0
    irr_end: float = 0.65
    # dual-path self-corrective guidance: v = v_traj + rho*beta*(v_traj - alpha*v_ori), alpha = cos(v_traj, v_ori)
    dsg_rho: float = 0.0


def _lam_schedule(k: int, n: int, full_until: float, end: float, start: float = 0.0) -> float:
    """1 on [start, full_until), linear 1->0 on [full_until, end), 0 after (fractions of the step index)."""
    f = k / max(n - 1, 1)
    if f < start:
        return 0.0
    if f < full_until:
        return 1.0
    if f >= end:
        return 0.0
    return float((end - f) / max(end - full_until, 1e-6))


# ----------------------------------------------------------------------------------------------------------------------
class RenderSync:
    """SyncTweedies-style coupling with the render instance (its clean latent is known)."""

    def __init__(self, z_render: torch.Tensor, mask_latent: torch.Tensor, full_until: float = 0.35,
                 end: float = 0.65, start: float = 0.0, gain: float = 1.0, skip_latent_frames: int = 1,
                 flf: bool = False, flf_lambda: float = 0.65, flf_ungated_steps: int = 3,
                 flf_max_untouched: tuple[int, int] = (6, 18), flf_upsample: int = 2):
        self.z_render = z_render.float()            # [C,L,h,w] normalised latent of the render video
        m = mask_latent.float().clamp(0, 1)         # [L,h,w] fractional robot coverage per latent cell
        m = (m * gain).clamp(0, 1)
        m[:skip_latent_frames] = 0.0                # never touch clean context frames
        self.mask = m[None]                         # [1,L,h,w]
        self.full_until, self.end, self.start = full_until, end, start
        self.last_lam = 0.0
        # Flow-Gated Latent Fusion (WorldForge Sec. 3.3): only motion-dominant channels receive the structure latent
        self.flf, self.flf_lambda, self.flf_ungated_steps = flf, flf_lambda, flf_ungated_steps
        self.flf_max_untouched, self.flf_upsample = flf_max_untouched, flf_upsample
        self.flf_history: list[dict] = []

    def _channel_gate(self, x0: torch.Tensor, k: int, n: int) -> Optional[torch.Tensor]:
        """[C,1,1,1] 0/1 gate or None (= all channels)."""
        if not self.flf or k < self.flf_ungated_steps:
            return None
        from . import flf as _flf

        scores = _flf.flow_agreement_scores(x0, self.z_render, self.mask[0], upsample=self.flf_upsample)
        f = k / max(n - 1, 1)
        cap = self.flf_max_untouched[0] if f < 0.35 else self.flf_max_untouched[1]
        keep = _flf.select_channels(scores, lam=self.flf_lambda, max_untouched=cap)
        self.flf_history.append({"step": k, "n_fused": int(keep.sum()), "scores": [round(float(s), 3) for s in scores]})
        return torch.as_tensor(keep, device=x0.device, dtype=x0.dtype)[:, None, None, None]

    def __call__(self, x0: torch.Tensor, k: int, n: int, sigma: float) -> torch.Tensor:
        lam = _lam_schedule(k, n, self.full_until, self.end, self.start)
        self.last_lam = lam
        if lam <= 0:
            return x0
        gate = self._channel_gate(x0, k, n)
        w = lam * self.mask if gate is None else lam * self.mask * gate
        return x0 + w * (self.z_render - x0)


# ----------------------------------------------------------------------------------------------------------------------
class NormalGuidance:
    """Gradient guidance on x0 through VAE decode + MoGe-2 normals (both frozen)."""

    def __init__(self, model, estimator: geometry.NormalEstimator, normals_cv: np.ndarray, mask: np.ndarray,
                 start: float = 0.3, end: float = 0.95, every: int = 1, frames_per_step: int = 2, eta: float = 0.2,
                 skip_latent_frames: int = 1, num_tokens: int = 1500, min_coverage: float = 0.002,
                 sigma_scaled: bool = False):
        self.model, self.est = model, estimator
        self.normals = torch.as_tensor(normals_cv).float()   # [T,H,W,3] cpu
        self.mask = torch.as_tensor(mask).float()            # [T,H,W] cpu, {0,1}
        self.start, self.end, self.every, self.eta = start, end, every, eta
        self.frames_per_step, self.skip, self.num_tokens = frames_per_step, skip_latent_frames, num_tokens
        self.sigma_scaled = sigma_scaled
        t = self.mask.shape[0]
        self.groups = data.latent_frame_groups(t)
        cov = np.array([float(self.mask[g].mean()) for g in self.groups])
        self.candidates = [i for i in range(skip_latent_frames, len(self.groups)) if cov[i] > min_coverage]
        self._cursor = 0
        self.history: list[dict] = []

    def _pick(self) -> list[int]:
        if not self.candidates:
            return []
        out = []
        for _ in range(min(self.frames_per_step, len(self.candidates))):
            out.append(self.candidates[self._cursor % len(self.candidates)])
            self._cursor += 1
        return sorted(set(out))

    def __call__(self, x0: torch.Tensor, k: int, n: int, sigma: float) -> torch.Tensor:
        f = k / max(n - 1, 1)
        if f < self.start or f >= self.end or (k % self.every):
            return x0
        sel = self._pick()
        if not sel:
            return x0
        with torch.enable_grad():
            x0_leaf = x0.detach().float().clone().requires_grad_(True)
            dec = cosmos_nano.decode_frames_selective(self.model, x0_leaf[None], sel)
            losses = []
            for i in sel:
                frames = (dec[i][0].permute(1, 0, 2, 3) + 1.0) / 2.0          # [n,3,H,W] in [0,1]
                idx = self.groups[i]
                n_pred = self.est(frames, num_tokens=self.num_tokens)["normal"]  # [n,H,W,3]
                n_ref = self.normals[idx].to(n_pred.device)
                m = self.mask[idx].to(n_pred.device)
                losses.append(geometry.masked_normal_loss(n_pred, n_ref, m))
            loss = torch.stack(losses).mean()
            (g,) = torch.autograd.grad(loss, x0_leaf)
        g_sel = g[:, sel]
        rms = g_sel.pow(2).mean().sqrt().clamp_min(1e-12)
        step = self.eta * (sigma if self.sigma_scaled else 1.0)
        new = x0.detach().float().clone()
        new[:, sel] = new[:, sel] - step * g_sel / rms
        self.history.append({"step": k, "sigma": float(sigma), "latent_frames": sel, "loss": float(loss),
                             "grad_rms": float(rms)})
        del dec, g
        return new


# ----------------------------------------------------------------------------------------------------------------------
class GeometrySync:
    """RGB chain <-> rendered geometry synchronization through a frozen estimator (the render gives geometry only).

    Each active step: decode the generated latent frames (all of them, or a round-robin subset) with autograd in
    consecutive groups (decoder cache snapshots avoid re-decoding prefixes), run MoGe-2 on one or more pixel frames
    per latent frame, and minimise
        L = <1 - cos(N_pred, N_render)>_mask                      (normals)
          + depth_weight * hinge(depth_in_mask - depth_ring + margin)   (silhouette / ordering, appearance-free)
          + bg_weight * <1 - cos(N_pred, N_real_frame0)>_far_from_robot (static-scene prior)
    with `inner_iters` normalised-gradient steps on x0 of size eta * sigma**eta_sigma_pow (MPGD-style; no DiT backprop).
    """

    def __init__(self, model, estimator: geometry.NormalEstimator, normals_cv: np.ndarray, mask: np.ndarray,
                 real_frame0: Optional[np.ndarray] = None, *, start: float = 0.1, end: float = 0.95, every: int = 1,
                 eta: float = 0.5, eta_sigma_pow: float = 0.0, inner_iters: int = 1, frames_per_step: int = 0,
                 pixel_frames: str = "last", group_size: int = 4, num_tokens: int = 1200, depth_weight: float = 0.0,
                 depth_margin: float = 0.05, bg_weight: float = 0.0, skip_latent_frames: int = 1,
                 min_coverage: float = 0.002, sigma_floor: float = 0.0):
        self.model, self.est = model, estimator
        self.normals = torch.as_tensor(normals_cv).float()   # [T,H,W,3] cpu, OpenCV, zero outside robot
        self.mask = (torch.as_tensor(mask).float() > 0.5).float()  # [T,H,W]
        self.start, self.end, self.every = start, end, every
        self.eta, self.eta_sigma_pow, self.inner_iters = eta, eta_sigma_pow, inner_iters
        self.frames_per_step, self.pixel_frames, self.group_size = frames_per_step, pixel_frames, group_size
        self.num_tokens, self.depth_weight, self.depth_margin, self.bg_weight = num_tokens, depth_weight, depth_margin, bg_weight
        self.skip, self.sigma_floor = skip_latent_frames, sigma_floor
        t = self.mask.shape[0]
        self.groups = data.latent_frame_groups(t)
        cov = np.array([float(self.mask[g].mean()) for g in self.groups])
        self.candidates = [i for i in range(skip_latent_frames, len(self.groups)) if cov[i] > min_coverage]
        self._cursor = 0
        self.history: list[dict] = []
        self.n_bg0 = None
        if bg_weight > 0 and real_frame0 is not None:
            with torch.no_grad():
                self.n_bg0 = estimator.predict_video(real_frame0[None])[0]  # [H,W,3] cpu
        self.mask0 = self.mask[0]

    # -- helpers ---------------------------------------------------------------------------------------------------
    def _pixel_idx(self, lat: int) -> list[int]:
        g = self.groups[lat]
        if self.pixel_frames == "all" or len(g) == 1:
            return list(g)
        if self.pixel_frames == "mid":
            return [g[len(g) // 2]]
        return [g[-1]]  # 'last'

    def _select(self) -> list[int]:
        if self.frames_per_step <= 0 or self.frames_per_step >= len(self.candidates):
            return list(self.candidates)
        out = []
        for _ in range(self.frames_per_step):
            out.append(self.candidates[self._cursor % len(self.candidates)])
            self._cursor += 1
        return sorted(set(out))

    @staticmethod
    def _consecutive_groups(sel: list[int], size: int) -> list[list[int]]:
        groups, cur = [], []
        for i in sel:
            if cur and (i != cur[-1] + 1 or len(cur) >= size):
                groups.append(cur)
                cur = []
            cur.append(i)
        if cur:
            groups.append(cur)
        return groups

    def _loss_for_frames(self, pixels: torch.Tensor, pix_idx: list[int]) -> tuple[torch.Tensor, dict]:
        """pixels [n,3,H,W] in [0,1] for pixel indices pix_idx -> (loss, parts)."""
        out = self.est(pixels, num_tokens=self.num_tokens)
        dev = out["normal"].device
        n_ref = self.normals[pix_idx].to(dev)
        m = self.mask[pix_idx].to(dev)
        parts = {}
        loss = geometry.masked_normal_loss(out["normal"], n_ref, m)
        parts["normal"] = float(loss)
        if self.depth_weight > 0 and "points" in out:
            ld = geometry.depth_order_loss(out["points"], m, out.get("mask"), margin=self.depth_margin)
            loss = loss + self.depth_weight * ld
            parts["depth"] = float(ld)
        if self.bg_weight > 0 and self.n_bg0 is not None:
            ex = torch.maximum(m, self.mask0.to(dev)[None].expand_as(m))
            lb = geometry.background_normal_loss(out["normal"], self.n_bg0.to(dev)[None].expand_as(out["normal"]), ex)
            loss = loss + self.bg_weight * lb
            parts["bg"] = float(lb)
        return loss, parts

    def _gradient(self, x0: torch.Tensor, sel: list[int]) -> tuple[torch.Tensor, dict]:
        groups = self._consecutive_groups(sel, self.group_size)
        snaps = cosmos_nano.decode_prefix_caches(self.model, x0.detach(), [g[0] for g in groups])
        grad = torch.zeros_like(x0, dtype=torch.float32)
        agg: dict[str, list[float]] = {}
        for g in groups:
            with torch.enable_grad():
                leaf = x0.detach().float().clone().requires_grad_(True)
                dec = cosmos_nano.decode_group_with_grad(self.model, leaf[None], g, snaps[g[0]])
                pix_idx, pixels = [], []
                for i in g:
                    sub = self._pixel_idx(i)
                    local = [self.groups[i].index(p) for p in sub]
                    frames = dec[i][0].permute(1, 0, 2, 3)[local]  # [n,3,H,W] in [-1,1]
                    pixels.append((frames + 1.0) / 2.0)
                    pix_idx += sub
                loss, parts = self._loss_for_frames(torch.cat(pixels, 0), pix_idx)
                (gl,) = torch.autograd.grad(loss, leaf)
            grad[:, g] += gl[:, g]
            for k, v in parts.items():
                agg.setdefault(k, []).append(v)
            del dec, gl, leaf
        return grad, {k: float(np.mean(v)) for k, v in agg.items()}

    momentum: float = 0.0        # re-apply a decayed copy of the previous step's total correction before the new gradient
    per_frame_norm: bool = True  # normalise the gradient per latent frame (else one global rms)
    _delta_prev: Optional[torch.Tensor] = None

    def __call__(self, x0: torch.Tensor, k: int, n: int, sigma: float) -> torch.Tensor:
        f = k / max(n - 1, 1)
        if f < self.start or f >= self.end or (k % self.every) or sigma < self.sigma_floor:
            return x0
        sel = self._select()
        if not sel:
            return x0
        step = self.eta * (sigma ** self.eta_sigma_pow)
        new = x0.detach().float().clone()
        if self.momentum > 0 and self._delta_prev is not None:
            new = new + self.momentum * self._delta_prev
        for it in range(self.inner_iters):
            grad, parts = self._gradient(new, sel)
            g_sel = grad[:, sel]
            if self.per_frame_norm:
                rms = g_sel.pow(2).mean(dim=(0, 2, 3), keepdim=True).sqrt().clamp_min(1e-12)  # [1,len(sel),1,1]
            else:
                rms = g_sel.pow(2).mean().sqrt().clamp_min(1e-12)
            new[:, sel] = new[:, sel] - step * g_sel / rms
            self.history.append({"step": k, "iter": it, "sigma": float(sigma), "n_frames": len(sel),
                                 "grad_rms": float(g_sel.pow(2).mean().sqrt()), **parts})
        self._delta_prev = (new - x0.detach().float())
        return new


class BackgroundPin:
    """Appearance comes from the FIRST frame only: far from the robot's rendered silhouette (union of the mask at t and
    at 0, dilated), the scene is static, so the latent there is pulled to the clean first-frame latent during the early
    (layout) steps.  The render contributes only its silhouette (where the arm MAY be); no render appearance enters."""

    def __init__(self, z0_latent: torch.Tensor, keep_mask_latent: torch.Tensor, full_until: float = 0.3, end: float = 0.6,
                 skip_latent_frames: int = 1):
        self.z0 = z0_latent.float()                  # [C,h,w] clean latent of frame 0 (as a 1-frame video) OR [C,L,h,w]
        m = (1.0 - keep_mask_latent.float().clamp(0, 1))  # pin weight = 1 outside the dilated robot union
        m[:skip_latent_frames] = 0.0
        self.pin = m[None]                           # [1,L,h,w]
        self.full_until, self.end = full_until, end
        self.last_lam = 0.0

    def __call__(self, x0: torch.Tensor, k: int, n: int, sigma: float) -> torch.Tensor:
        lam = _lam_schedule(k, n, self.full_until, self.end)
        self.last_lam = lam
        if lam <= 0:
            return x0
        z0 = self.z0 if self.z0.dim() == 4 else self.z0[:, None]
        return x0 + lam * self.pin * (z0 - x0)


# ----------------------------------------------------------------------------------------------------------------------
class GeometrySelector:
    """Geometry-consistency guided sampling without gradients (particle selection).

    At each active step the deterministic next state and n-1 stochastic alternatives (fresh noise mixed into the
    implied noise with weight gamma) are proposed; the model predicts x0 for each, the predictions are decoded and
    scored by the rendered-geometry loss (MoGe normals + depth ordering inside the robot mask) and the best state is
    kept.  Structural changes (where the arm is) come from the model's own samples, so quality is preserved; the
    render contributes only geometry.  The chosen candidate's velocity is cached for the next step (no extra forward)."""

    def __init__(self, model, estimator: geometry.NormalEstimator, normals_cv: np.ndarray, mask: np.ndarray, *,
                 n_particles: int = 4, gamma: float = 0.5, start: float = 0.0, end: float = 0.7, eval_stride: int = 2,
                 num_tokens: int = 1200, depth_weight: float = 0.5, depth_margin: float = 0.05,
                 skip_latent_frames: int = 1, min_coverage: float = 0.002, seed: int = 0,
                 init_search: int = 0, init_steps: int = 6):
        self.model, self.est = model, estimator
        self.normals = torch.as_tensor(normals_cv).float()
        self.mask = (torch.as_tensor(mask).float() > 0.5).float()
        self.n, self.gamma, self.start, self.end = n_particles, gamma, start, end
        self.init_search, self.init_steps = int(init_search), int(init_steps)
        self.num_tokens, self.depth_weight, self.depth_margin = num_tokens, depth_weight, depth_margin
        groups = data.latent_frame_groups(self.mask.shape[0])
        cov = np.array([float(self.mask[g].mean()) for g in groups])
        cands = [i for i in range(skip_latent_frames, len(groups)) if cov[i] > min_coverage]
        self.eval_latents = cands[::max(eval_stride, 1)] or cands
        self.eval_pixels = [groups[i][-1] for i in self.eval_latents]
        self.gen = torch.Generator(device="cuda").manual_seed(int(seed) + 12345)
        self.history: list[dict] = []

    def active(self, k: int, n: int, sigma: float) -> bool:
        f = k / max(n - 1, 1)
        return self.start <= f < self.end and self.n > 1

    @torch.no_grad()
    def score(self, x0: torch.Tensor) -> tuple[float, dict]:
        pixels = cosmos_nano.model_to_frames(self.model.decode(x0[None].to(torch.bfloat16)))  # uint8 [T,H,W,3]
        frames = torch.as_tensor(pixels[self.eval_pixels]).permute(0, 3, 1, 2).float() / 255.0
        parts = {}
        total = 0.0
        for i in range(0, frames.shape[0], 8):
            out = self.est(frames[i:i + 8], num_tokens=self.num_tokens)
            idx = self.eval_pixels[i:i + 8]
            dev = out["normal"].device
            m = self.mask[idx].to(dev)
            ln = geometry.masked_normal_loss(out["normal"], self.normals[idx].to(dev), m)
            total += float(ln) * len(idx)
            parts["normal"] = parts.get("normal", 0.0) + float(ln) * len(idx)
            if self.depth_weight > 0 and "points" in out:
                ld = geometry.depth_order_loss(out["points"], m, out.get("mask"), margin=self.depth_margin)
                total += self.depth_weight * float(ld) * len(idx)
                parts["depth"] = parts.get("depth", 0.0) + float(ld) * len(idx)
        nf = max(len(self.eval_pixels), 1)
        return total / nf, {k: v / nf for k, v in parts.items()}

    @torch.no_grad()
    def select(self, X, x0, sig, sig_next, velocity, CM, REF, step: int):
        eps_hat = (X - (1.0 - sig) * x0) / max(sig, 1e-6)
        best = None
        scores = []
        for i in range(self.n):
            if i == 0:
                eps_i = eps_hat
            else:
                xi = torch.randn(X.shape, generator=self.gen, device=X.device, dtype=X.dtype)
                eps_i = math.sqrt(1.0 - self.gamma ** 2) * eps_hat + self.gamma * xi
            X_i = CM * REF + (1.0 - CM) * ((1.0 - sig_next) * x0 + sig_next * eps_i)
            V_i = velocity(X_i, sig_next)
            s_i, parts = self.score(X_i - sig_next * V_i)
            scores.append(s_i)
            if best is None or s_i < best[0]:
                best = (s_i, X_i, V_i, i, parts)
        self.history.append({"step": step, "sigma": float(sig), "scores": [round(s, 4) for s in scores],
                             "chosen": best[3], **{k: round(v, 4) for k, v in best[4].items()}})
        return best[1], best[2]


# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class SampleResult:
    latent: torch.Tensor                 # [C,L,h,w] final x0
    sigmas: np.ndarray
    trace: list[dict] = field(default_factory=list)
    seconds: float = 0.0


@dataclass
class Window:
    """One model window over the canonical latent video: latent frames [start, start+length)."""
    batch: dict
    has_negative_prompt: bool
    start: int
    # filled by _prepare
    plans: object = None
    gdc: object = None
    cond_tok: object = None
    uncond_tok: object = None
    init_noise: torch.Tensor | None = None
    cond_ref: torch.Tensor | None = None
    cond_mask: torch.Tensor | None = None
    has_noisy_actions: bool = False
    shape: tuple = ()

    @property
    def length(self) -> int:
        return int(self.shape[1])


def _prepare(model, w: Window, seed: int) -> None:
    plans, gdc, cond_tok, uncond_tok, init_noise, cond_ref, cond_mask, hna = \
        model._prepare_inference_data(w.batch, [int(seed)], w.has_negative_prompt)
    assert len(init_noise) == 1, "one sample per window"
    w.plans, w.gdc, w.cond_tok, w.uncond_tok, w.has_noisy_actions = plans, gdc, cond_tok, uncond_tok, hna
    w.shape = tuple(gdc.x0_tokens_vision[0].shape)[-4:]            # [C,L,h,w] (drop a leading batch dim if present)
    assert init_noise[0].numel() == int(np.prod(w.shape)), (init_noise[0].numel(), w.shape)
    w.init_noise = init_noise[0].float().reshape(w.shape)
    w.cond_ref = cond_ref[0].float().reshape(w.shape)
    w.cond_mask = cond_mask[0].float().reshape(w.shape)


def _window_weights(length: int, overlap: int, is_first: bool, is_last: bool, device) -> torch.Tensor:
    """Per-latent-frame blending weights [L]: linear ramps over the overlaps (MultiDiffusion/DiffCollage in time)."""
    wgt = torch.ones(length, device=device)
    if overlap > 0:
        ramp = torch.linspace(1.0 / (overlap + 1), 1.0 - 1.0 / (overlap + 1), overlap, device=device)
        if not is_first:
            wgt[:overlap] = ramp
        if not is_last:
            wgt[-overlap:] = ramp.flip(0)
    return wgt


def sample_windows(model, windows: list[Window], cfg: SamplerConfig,
                   hooks: list[Callable[[torch.Tensor, int, int, float], torch.Tensor]] | None = None,
                   on_x0: Optional[Callable[[int, torch.Tensor], None]] = None, overlap: int = 0,
                   selector: "Optional[GeometrySelector]" = None) -> SampleResult:
    """Synchronized sampling over a canonical latent video covered by one or more model windows.

    All windows share ONE noisy state X_t (canonical).  Each step every window predicts the velocity of its slice
    (own text/CFG forward), the slices are blended with ramp weights over the overlaps, and the canonical Tweedie
    estimate x0 = X_t - sigma*V is edited by the hooks before the deterministic update.  Clean context frames
    (window 0's conditioning) are re-imposed after every step.  One window == the plain sampler."""
    hooks = hooks or []
    t0 = time.time()
    for w in windows:
        _prepare(model, w, cfg.seed)
    C, _, h, wd = windows[0].shape
    L_total = max(w.start + w.length for w in windows)
    device = windows[0].init_noise.device
    # canonical initial state: window-0 noise (incl. its clean context) then fresh seeded noise for the rest
    g = torch.Generator(device="cpu").manual_seed(int(cfg.seed) + 1)
    X = torch.randn((C, L_total, h, wd), generator=g).to(device)
    X[:, :windows[0].length] = windows[0].init_noise
    REF = torch.zeros_like(X)
    CM = torch.zeros_like(X)
    REF[:, :windows[0].length] = windows[0].cond_ref
    CM[:, :windows[0].length] = windows[0].cond_mask
    weights = []
    for i, w in enumerate(windows):
        wgt = _window_weights(w.length, overlap if len(windows) > 1 else 0, i == 0, i == len(windows) - 1, device)
        weights.append(wgt)

    shift = cfg.shift if cfg.shift is not None else cosmos_nano.training_shift(model, "480")
    sigmas = cosmos_nano.sigma_schedule(cfg.num_steps, shift)
    use_cfg = abs(cfg.guidance - 1.0) > 1e-6
    trace = []

    def window_velocity(w: Window, xt: torch.Tensor, sigma: float) -> torch.Tensor:
        ts = torch.tensor([[sigma * 1000.0]], device=xt.device, dtype=torch.float32)
        common = dict(net=None, noise_x=[xt.reshape(-1).to(torch.float32)], timestep=ts, sequence_plans=w.plans,
                      gen_data_clean=w.gdc, has_noisy_actions=w.has_noisy_actions)
        v_c = model._get_velocity(text_tokens=w.cond_tok, skip_text_tokens=False, **common)[0].float()
        if use_cfg:
            v_u = model._get_velocity(text_tokens=w.uncond_tok, skip_text_tokens=False, **common)[0].float()
            v_c = v_u + cfg.guidance * (v_c - v_u)
        return v_c.reshape(w.shape)

    @torch.no_grad()
    def blended_velocity(Xc: torch.Tensor, sigma: float) -> torch.Tensor:
        V = torch.zeros_like(Xc)
        Wsum = torch.zeros((1, L_total, 1, 1), device=device)
        for w, wgt in zip(windows, weights):
            sl = slice(w.start, w.start + w.length)
            V[:, sl] += window_velocity(w, Xc[:, sl], sigma) * wgt[None, :, None, None]
            Wsum[:, sl] += wgt[None, :, None, None]
        return V / Wsum.clamp_min(1e-6)

    return sample_generic(blended_velocity, X, CM, REF, sigmas, cfg, hooks, selector, on_x0,
                          n_windows=len(windows), t0=t0)


def sample_generic(velocity_fn: Callable[[torch.Tensor, float], torch.Tensor], X: torch.Tensor, CM: torch.Tensor,
                   REF: torch.Tensor, sigmas: np.ndarray, cfg: SamplerConfig, hooks=None,
                   selector: "Optional[GeometrySelector]" = None,
                   on_x0: Optional[Callable[[int, torch.Tensor], None]] = None, n_windows: int = 1,
                   t0: Optional[float] = None) -> SampleResult:
    """Backbone-agnostic synchronized sampling loop.

    velocity_fn(X_t [C,L,h,w], sigma) -> v with x0 = X_t - sigma*v (flow matching, x_t = sigma*eps + (1-sigma)*x0).
    X: initial state (noise with clean context frames already in place); CM/REF: context mask / reference latents
    re-imposed after every update.  Hooks edit x0; IRR/DSG (cfg) re-predict within the step; the selector performs
    geometry-consistency particle selection.  Used by the Cosmos3-Nano window sampler and the Wan2.2 adapter."""
    hooks = hooks or []
    t0 = time.time() if t0 is None else t0
    device = X.device
    trace: list[dict] = []
    n = cfg.num_steps

    def run_steps(X: torch.Tensor, k_start: int, k_end: int, cached_v: Optional[torch.Tensor], use_selector: bool,
                  trace: list) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """Steps k_start..k_end-1 on state X. Returns (X, cached velocity for step k_end or None, last x0)."""
        x0 = X
        for k in range(k_start, k_end):
            sig, sig_next = float(sigmas[k]), float(sigmas[k + 1])
            with torch.no_grad():
                V = cached_v if cached_v is not None else velocity_fn(X, sig)
                cached_v = None
                x0 = X - sig * V
            x0_pre = x0
            for hk in hooks:
                x0 = hk(x0, k, n, sig)
            with torch.no_grad():
                f = k / max(n - 1, 1)
                edited = bool((x0 - x0_pre).abs().max() > 0)
                if cfg.irr and edited and cfg.irr_start <= f < cfg.irr_end and sig_next > 0:
                    # IRR: re-noise the fused clean estimate back to the current sigma with FRESH noise and re-predict
                    g_irr = torch.Generator(device="cpu").manual_seed(int(cfg.seed) * 7919 + 31 * k + 5)
                    eps_fresh = torch.randn(X.shape, generator=g_irr).to(X.device)
                    X_re = CM * REF + (1.0 - CM) * ((1.0 - sig) * x0 + sig * eps_fresh)
                    v_traj = velocity_fn(X_re, sig)
                    v_use = v_traj
                    if cfg.dsg_rho > 0:
                        # DSG on the generated region only: alpha = cos(v_traj, v_ori), beta = sqrt(1 - alpha^2)
                        gen = (1.0 - CM)
                        a_vec, b_vec = (v_traj * gen).flatten(), (V * gen).flatten()
                        alpha = float((a_vec @ b_vec) / (a_vec.norm() * b_vec.norm() + 1e-8))
                        beta = math.sqrt(max(0.0, 1.0 - alpha * alpha))
                        v_use = v_traj + cfg.dsg_rho * beta * (v_traj - alpha * V)
                        trace_dsg = {"alpha": round(alpha, 4), "beta": round(beta, 4)}
                    else:
                        trace_dsg = {}
                    x0 = X_re - sig * v_use
                    X = X_re
                    rec_extra = {"irr": True, **trace_dsg}
                else:
                    rec_extra = {}
                if use_selector and selector is not None and sig_next > 0 and selector.active(k, n, sig):
                    X, cached_v = selector.select(X, x0, sig, sig_next, velocity_fn, CM, REF, k)
                else:
                    eps_hat = (X - (1.0 - sig) * x0) / max(sig, 1e-6)
                    X_next = (1.0 - sig_next) * x0 + sig_next * eps_hat
                    X = CM * REF + (1.0 - CM) * X_next
            if on_x0 is not None:
                on_x0(k, x0.detach())
            rec = {"step": k, "sigma": sig, "x0_edit_rms": float((x0 - x0_pre).pow(2).mean().sqrt()), **rec_extra}
            for hk in hooks:
                if isinstance(hk, (RenderSync, BackgroundPin)):
                    rec["lam"] = hk.last_lam
            trace.append(rec)
            if cfg.log_every and (k % cfg.log_every == 0 or k == n - 1):
                print(f"[sample] step {k + 1}/{n} sigma={sig:.4f} edit_rms={rec['x0_edit_rms']:.4f} "
                      f"{'lam=%.2f' % rec['lam'] if 'lam' in rec else ''} windows={n_windows} t={time.time() - t0:.0f}s",
                      flush=True)
        return X, cached_v, x0

    cached_v: Optional[torch.Tensor] = None
    k0 = 0
    if selector is not None and getattr(selector, "init_search", 0) > 1:
        # structural seed search: run the first `init_steps` steps for several initial noises, keep the one whose
        # early x0 agrees best with the rendered geometry (where the arm goes is decided in these steps)
        S = int(min(selector.init_steps, n - 1))
        best = None
        base_X = X.clone()
        for s in range(int(selector.init_search)):
            if s == 0:
                Xs = base_X.clone()
            else:
                gs = torch.Generator(device="cpu").manual_seed(int(cfg.seed) * 1000 + 7 + s)
                noise = torch.randn(base_X.shape, generator=gs).to(device)
                Xs = CM * REF + (1.0 - CM) * noise
            Xs, cv, x0s = run_steps(Xs, 0, S, None, False, [])
            score, parts = selector.score(x0s)
            selector.history.append({"init_candidate": s, "score": round(score, 4), **{k: round(v, 4) for k, v in parts.items()}})
            print(f"[sample] init candidate {s}: geometry score {score:.4f}", flush=True)
            if best is None or score < best[0]:
                best = (score, Xs, cv, s)
        X, cached_v = best[1], best[2]
        selector.history.append({"init_chosen": best[3], "score": round(best[0], 4)})
        k0 = S
        for k in range(S):
            trace.append({"step": k, "sigma": float(sigmas[k]), "x0_edit_rms": 0.0, "init_search": True})
    X, _, _ = run_steps(X, k0, n, cached_v, True, trace)
    return SampleResult(latent=X.detach(), sigmas=sigmas, trace=trace, seconds=time.time() - t0)


def sample(model, batch: dict, has_negative_prompt: bool, cfg: SamplerConfig,
           hooks: list[Callable[[torch.Tensor, int, int, float], torch.Tensor]] | None = None,
           on_x0: Optional[Callable[[int, torch.Tensor], None]] = None) -> SampleResult:
    """Single-window convenience wrapper (one vision item, no actions)."""
    return sample_windows(model, [Window(batch, has_negative_prompt, 0)], cfg, hooks, on_x0)


# ----------------------------------------------------------------------------------------------------------------------
# helpers to build the render instance
# ----------------------------------------------------------------------------------------------------------------------
def composite_render_video(ep: data.Episode, background: str = "first", erode_px: int = 1) -> np.ndarray:
    """Render instance video: robot render pasted over a frozen background (first real frame).  uint8 [T,H,W,3]."""
    assert ep.render is not None, "episode has no shaded render"
    m = ep.mask_float()
    if erode_px > 0:
        mt = torch.as_tensor(m)[:, None]
        mt = 1.0 - F.max_pool2d(1.0 - mt, kernel_size=2 * erode_px + 1, stride=1, padding=erode_px)
        m = mt[:, 0].numpy()
    if background == "first":
        bg = np.repeat(ep.rgb[:1], ep.num_frames, 0).astype(np.float32)
    elif background == "real":  # oracle background (uses future GT) - diagnostics only
        bg = ep.rgb.astype(np.float32)
    else:
        raise ValueError(background)
    out = m[..., None] * ep.render.astype(np.float32) + (1 - m[..., None]) * bg
    return out.round().clip(0, 255).astype(np.uint8)


def moving_robot_mask(ep: data.Episode, tau: int = 12) -> np.ndarray:
    """Robot pixels whose render differs from frame 0: silhouette change OR (robot in both frames and the shaded
    render changed by > tau).  Static robot parts (the base, fixed links) are excluded so the model keeps copying
    their true appearance from the context frame instead of receiving the CAD look."""
    m = ep.mask_float()
    changed = m != m[:1]
    if ep.render is not None:
        r = ep.render.astype(np.int16)
        diff = np.abs(r - r[:1]).max(-1) > tau
        changed |= (m > 0) & (m[:1] > 0) & diff
    return (m * changed).astype(np.float32)


def latent_mask(ep: data.Episode, dilate_px: int = 8, gain: float = 1.0, moving_only: bool = True,
                tau: int = 12, spatial: int = data.VAE_S) -> torch.Tensor:
    """Robot coverage on the VAE latent grid [L,h,w] (dilated in pixel space first); moving parts only by default.
    `spatial` = VAE spatial compression (16 for Wan2.2/Cosmos latents, 8 for the Wan2.1 VAE)."""
    px = moving_robot_mask(ep, tau) if moving_only else ep.mask_float()
    m = torch.as_tensor(px)[:, None]
    if dilate_px > 0:
        m = F.max_pool2d(m, kernel_size=2 * dilate_px + 1, stride=1, padding=dilate_px)
    lat = data.pool_mask_to_latent(m[:, 0].numpy(), spatial=spatial)
    return (torch.as_tensor(lat) * gain).clamp(0, 1)
