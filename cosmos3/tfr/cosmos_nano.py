"""Frozen Cosmos3-Nano (base, bidirectional) used purely as a library: loading, batch building, VAE helpers,
the flow-matching sigma schedule, and a selective-gradient VAE decode for pixel-space guidance.

Everything model-internal is reached through the public-ish OmniMoTModel API documented in
cosmos-framework/examples/integration/net_level.py (``_prepare_inference_data`` / ``_get_velocity``).
No framework file is modified.
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import torch

FRAMEWORK = Path(os.environ.get("COSMOS_FRAMEWORK", "cosmos-framework"))
if str(FRAMEWORK) not in sys.path:
    sys.path.insert(0, str(FRAMEWORK))

_INITIALISED = False


def init_runtime() -> None:
    """Framework process init (logging, seeds, cudnn).  Grad is globally disabled afterwards; guidance code
    re-enables it locally with ``torch.enable_grad()``."""
    global _INITIALISED
    if _INITIALISED:
        return
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from cosmos_framework.inference.common.init import init_script

    init_script()
    _INITIALISED = True


def default_checkpoint() -> Path:
    env = os.environ.get("COSMOS3_NANO_CKPT")
    if env:
        return Path(env)
    root = Path(os.path.expanduser("~/.cache/huggingface/hub/models--nvidia--Cosmos3-Nano"))
    ref = root / "refs" / "main"
    if ref.exists():
        snap = root / "snapshots" / ref.read_text().strip()
        if (snap / "transformer").exists():
            return snap
    for s in sorted(glob.glob(str(root / "snapshots" / "*"))):
        if (Path(s) / "transformer").exists():
            return Path(s)
    raise FileNotFoundError("Cosmos3-Nano snapshot not found; set COSMOS3_NANO_CKPT")


def load_model(checkpoint: Optional[Path] = None, compile: bool = False):
    """-> OmniMoTModel (eval, cuda, bf16) with the base Cosmos3-Nano weights."""
    init_runtime()
    from cosmos_framework.configs.base.defaults.compile import CompileConfig
    from cosmos_framework.inference.model import Cosmos3OmniModel

    ckpt = Path(checkpoint or default_checkpoint())
    model = Cosmos3OmniModel.from_pretrained_dcp(ckpt, compile_config=CompileConfig(enabled=compile)).model
    model.eval()
    return model


# ----------------------------------------------------------------------------------------------------------------------
# batches
# ----------------------------------------------------------------------------------------------------------------------
def build_v2w_batch(model, context_frames_u8: np.ndarray, prompt: str, num_frames: int, cond_latent_frames: int = 1,
                    fps: int = 15, resolution: str = "480", out_dir: Path | str = "outputs/_batch",
                    negative_prompt: Optional[str] = None, vision_path_hint: Path | str = "context_src.mp4"):
    """video2world batch: the first ``cond_latent_frames`` latent frames (1 + 4(k-1) pixel frames) of
    ``context_frames_u8`` [T,H,W,3] are clean context, the rest is generated.  Prompt formatting, negative-prompt
    defaults and the SequencePlan come from the stock sample-args helpers; the context frames are passed as an array
    (the stock loader needs torchcodec + system FFmpeg, which the compute nodes lack).  ``vision_path_hint`` must be
    an existing .mp4 path: it only tells the sample-args that the conditioning is a video."""
    from cosmos_framework.inference.args import OmniSampleOverrides
    from cosmos_framework.inference.inference import _finalize_data_batch, _get_prompt_sample_data
    from cosmos_framework.inference.vision import build_conditioned_video_batch

    kw = {}
    if negative_prompt is not None:
        kw["negative_prompt"] = negative_prompt
    overrides = OmniSampleOverrides(
        name="tfr", output_dir=Path(out_dir), prompt=prompt, model_mode="video2video", vision_path=str(vision_path_hint),
        condition_frame_indexes_vision=list(range(cond_latent_frames)), condition_video_keep="first",
        num_frames=int(num_frames), resolution=resolution, fps=int(fps), **kw,
    )
    sample_args = overrides.build_sample(model_config=model.config)
    w, h = sample_args.vision_size
    # cond_latent_frames == 0 -> fully generated window (later windows of a long video); the stock builder still
    # needs one frame to size the tensor, its content is irrelevant because no frame is marked clean.
    n_ctx = max(1 + 4 * (cond_latent_frames - 1), 1)
    ctx = torch.as_tensor(np.ascontiguousarray(context_frames_u8[:n_ctx]))
    assert ctx.shape[0] == n_ctx and tuple(ctx.shape[1:3]) == (h, w), (ctx.shape, (h, w), n_ctx)
    ctx = ctx.permute(3, 0, 1, 2).float() / 127.5 - 1.0  # [3,T,H,W] in [-1,1]
    batch = dict(build_conditioned_video_batch(ctx, condition_frames_vision=list(range(cond_latent_frames)), w=w, h=h,
                                               num_frames=int(num_frames), fps=float(fps), batch_size=1))
    batch |= _get_prompt_sample_data(sample_args, model, h=h, w=w, device="cuda")
    batch = _finalize_data_batch(batch, 1, model)
    has_neg = ("neg_" + model.input_caption_key) in batch
    return batch, sample_args, has_neg


# ----------------------------------------------------------------------------------------------------------------------
# pixels <-> latents
# ----------------------------------------------------------------------------------------------------------------------
def frames_to_model(frames_u8: np.ndarray | torch.Tensor, device="cuda") -> torch.Tensor:
    """uint8 [T,H,W,3] -> bf16 [1,3,T,H,W] in [-1,1]."""
    t = torch.as_tensor(frames_u8)
    if t.dtype == torch.uint8:
        t = t.float() / 255.0
    return (t.permute(3, 0, 1, 2)[None] * 2.0 - 1.0).to(device=device, dtype=torch.bfloat16).contiguous()


def model_to_frames(x: torch.Tensor) -> np.ndarray:
    """[1,3,T,H,W] in [-1,1] -> uint8 [T,H,W,3]."""
    x = ((x[0].float().clamp(-1, 1) + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8)
    return x.permute(1, 2, 3, 0).cpu().numpy()


@torch.no_grad()
def encode_frames(model, frames_u8: np.ndarray) -> torch.Tensor:
    """-> normalised latent [1,48,L,h,w] float32 (same space the DiT denoises in)."""
    return model.encode(frames_to_model(frames_u8)).float()


@torch.no_grad()
def decode_latent(model, z: torch.Tensor) -> np.ndarray:
    """[48,L,h,w] or [1,48,L,h,w] -> uint8 [T,H,W,3]."""
    if z.dim() == 4:
        z = z[None]
    return model_to_frames(model.decode(z.to(torch.bfloat16)))


def vae_core(model):
    """(WanVAE_ module with the undecorated decode path, (mean, 1/std) scale)."""
    wrapper = model.tokenizer_vision_gen.model  # WanVAE
    return wrapper.model, wrapper.scale


def decode_frames_selective(model, z: torch.Tensor, selected: Iterable[int]) -> dict[int, torch.Tensor]:
    """Decode latent video ``z`` [1,48,L,h,w] frame by frame through the causal decoder, keeping autograd only on
    the latent frames in ``selected`` (earlier frames feed the cache under no_grad, so memory stays bounded).
    Returns {latent_idx: pixels [1,3,n,H,W] float in [-1,1]} for the selected frames (n = 1 for idx 0, else 4)."""
    from cosmos_framework.model.generator.tokenizers.wan2pt2_vae_4x16x16 import unpatchify

    vae, scale = vae_core(model)
    if z.dim() == 4:
        z = z[None]
    assert z.dim() == 5, f"expected [1,C,L,h,w], got {tuple(z.shape)}"
    selected = set(int(i) for i in selected)
    last = max(selected) if selected else -1
    out: dict[int, torch.Tensor] = {}
    cache = vae._new_dec_cache()
    with torch.enable_grad():
        x = vae.conv2(vae._denormalize_latent(z.to(torch.bfloat16), scale))
    for i in range(last + 1):
        first = i == 0
        if i in selected:
            # NB: grad is globally disabled by the framework's init_script; every op that must stay on the graph
            # (slice/clone included) has to run inside enable_grad.
            with torch.enable_grad():
                chunk = x[:, :, i:i + 1].clone(memory_format=torch.channels_last_3d)
                part = vae.decoder.forward(chunk, feat_cache=cache, first_chunk=first)
                out[i] = unpatchify(part, patch_size=2).float()
                assert out[i].requires_grad, "decoder output lost its autograd graph"
        else:
            with torch.no_grad():
                chunk = x[:, :, i:i + 1].detach().clone(memory_format=torch.channels_last_3d)
                vae.decoder.forward(chunk, feat_cache=cache, first_chunk=first)
    return out


def _clone_cache(cache):
    return [None if c is None else c.detach().clone() for c in cache]


@torch.no_grad()
def decode_prefix_caches(model, z: torch.Tensor, group_starts: Iterable[int]) -> dict[int, list]:
    """One no-grad causal pass over latent frames [0, max(group_starts)) that snapshots the decoder feature cache
    right before each group start, so several gradient groups can later be decoded independently (and in any order)
    without re-decoding their prefixes.  Returns {start: cache_snapshot}; the snapshot for start 0 is a fresh cache."""
    vae, scale = vae_core(model)
    if z.dim() == 4:
        z = z[None]
    starts = sorted(set(int(s) for s in group_starts))
    snaps: dict[int, list] = {}
    cache = vae._new_dec_cache()
    x = vae.conv2(vae._denormalize_latent(z.to(torch.bfloat16), scale))
    last = max(starts)
    for i in range(last + 1):
        if i in starts:
            snaps[i] = _clone_cache(cache)
        if i == last:
            break
        chunk = x[:, :, i:i + 1].clone(memory_format=torch.channels_last_3d)
        vae.decoder.forward(chunk, feat_cache=cache, first_chunk=(i == 0))
    return snaps


def decode_group_with_grad(model, z: torch.Tensor, frames: list[int], cache_snapshot: list) -> dict[int, torch.Tensor]:
    """Decode the consecutive latent frames ``frames`` with autograd, continuing from ``cache_snapshot`` (the cache state
    right before frames[0]).  Returns {latent_idx: pixels [1,3,n,H,W] float in [-1,1]}."""
    from cosmos_framework.model.generator.tokenizers.wan2pt2_vae_4x16x16 import unpatchify

    vae, scale = vae_core(model)
    if z.dim() == 4:
        z = z[None]
    frames = sorted(int(i) for i in frames)
    assert frames == list(range(frames[0], frames[0] + len(frames))), "group must be consecutive"
    cache = _clone_cache(cache_snapshot)
    out: dict[int, torch.Tensor] = {}
    with torch.enable_grad():
        x = vae.conv2(vae._denormalize_latent(z.to(torch.bfloat16), scale))
        for i in frames:
            chunk = x[:, :, i:i + 1].clone(memory_format=torch.channels_last_3d)
            first = i == 0 and all(c is None for c in cache)
            part = vae.decoder.forward(chunk, feat_cache=cache, first_chunk=first)
            out[i] = unpatchify(part, patch_size=2).float()
    return out


# ----------------------------------------------------------------------------------------------------------------------
# schedule
# ----------------------------------------------------------------------------------------------------------------------
def sigma_schedule(num_steps: int, shift: float) -> np.ndarray:
    """Same sigmas the framework's UniPC scheduler uses: linspace(sigma_max, 0, N+1)[:-1] with the time-shift
    sigma' = shift*s / (1 + (shift-1)*s), then a final 0.  sigma_max is the shifted 0.999 of the training grid."""
    alphas = np.linspace(1, 1 / 1000, 1000)[::-1]
    base = 1.0 - alphas  # 0.999 .. 0 (descending)
    base = 1.0 * base / (1 + (1.0 - 1) * base)  # scheduler config shift=1.0 -> identity
    sigma_max, sigma_min = float(base[0]), float(base[-1])
    s = np.linspace(sigma_max, sigma_min, num_steps + 1)[:-1]
    s = shift * s / (1 + (shift - 1) * s)
    return np.concatenate([s, [0.0]]).astype(np.float64)


def training_shift(model, resolution: str = "480") -> float:
    rf = model.config.rectified_flow_training_config
    sh = getattr(rf, "shift", 5.0)
    if isinstance(sh, dict):
        return float(sh.get(resolution, sh.get(int(resolution), 5.0)))
    if hasattr(sh, "get"):
        try:
            return float(sh[resolution])
        except Exception:  # noqa: BLE001
            return 5.0
    return float(sh)
