"""Wan2.2-TI2V-5B (diffusers) as an alternative frozen backbone for the same training-free pipeline.

The model shares the Wan2.2 VAE with Cosmos3-Nano (48-channel, 4x16x16 latents), so every latent-space component
(matcap render sync, IRR/DSG, geometry particle selection, metrics) is reused unchanged.  This adapter exposes the
small interface the sampler needs: `encode` / `decode` (normalised latents <-> pixels in [-1,1]) and `velocity`
(flow-matching velocity v = eps - x0 with per-token timesteps: the clean first latent frame gets t = 0, as in
diffusers' WanImageToVideoPipeline for the 5B TI2V model).
"""
from __future__ import annotations

import glob
import os
from types import SimpleNamespace
from typing import Optional

import numpy as np
import torch

REPO = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
# Wan's standard negative prompt (official repo)
WAN_NEG = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，"
           "残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，"
           "三条腿，背景人很多，倒着走")


def default_snapshot() -> str:
    env = os.environ.get("WAN22_TI2V_DIR")
    if env:
        return env
    root = os.path.expanduser(f"~/.cache/huggingface/hub/models--{REPO.replace('/', '--')}")
    ref = os.path.join(root, "refs", "main")
    if os.path.exists(ref):
        return os.path.join(root, "snapshots", open(ref).read().strip())
    hits = sorted(glob.glob(os.path.join(root, "snapshots", "*")))
    if not hits:
        raise FileNotFoundError(f"{REPO} not in the HF cache; set WAN22_TI2V_DIR")
    return hits[-1]


class Wan22Adapter:
    def __init__(self, path: Optional[str] = None, device: str = "cuda", dtype: torch.dtype = torch.bfloat16,
                 offload_text_encoder: bool = True):
        from diffusers import WanImageToVideoPipeline

        self.device, self.dtype = torch.device(device), dtype
        self.pipe = WanImageToVideoPipeline.from_pretrained(path or default_snapshot(), torch_dtype=dtype)
        self.pipe.to(device)
        self.vae = self.pipe.vae
        self.transformer = self.pipe.transformer
        self.mean = torch.tensor(self.vae.config.latents_mean, dtype=torch.float32, device=device).view(1, -1, 1, 1, 1)
        self.std = torch.tensor(self.vae.config.latents_std, dtype=torch.float32, device=device).view(1, -1, 1, 1, 1)
        self.prompt_embeds = self.neg_embeds = None
        self.offload_text_encoder = offload_text_encoder
        # duck-typing for cosmos_nano.training_shift()
        self.config = SimpleNamespace(rectified_flow_training_config=SimpleNamespace(shift=5.0))

    # -- text -------------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def set_prompt(self, prompt: str, negative_prompt: Optional[str] = None, max_sequence_length: int = 512) -> None:
        pe, ne = self.pipe.encode_prompt(prompt, negative_prompt if negative_prompt is not None else WAN_NEG,
                                         do_classifier_free_guidance=True, max_sequence_length=max_sequence_length,
                                         device=self.device, dtype=self.dtype)
        self.prompt_embeds, self.neg_embeds = pe, ne
        if self.offload_text_encoder:
            self.pipe.text_encoder.to("cpu")
            torch.cuda.empty_cache()

    # -- VAE (same conventions as the cosmos path: normalised latents, pixels in [-1,1]) ----------------------------
    @torch.no_grad()
    def encode(self, video: torch.Tensor) -> torch.Tensor:
        """[1,3,T,H,W] in [-1,1] -> normalised latent [1,48,L,h,w] float32."""
        z = self.vae.encode(video.to(self.device, self.vae.dtype)).latent_dist.mode()
        return (z.float() - self.mean) / self.std

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """normalised latent [1,48,L,h,w] -> [1,3,T,H,W] in [-1,1]."""
        x = (z.float().to(self.device) * self.std + self.mean).to(self.vae.dtype)
        return self.vae.decode(x, return_dict=False)[0].float().clamp(-1, 1)

    # -- denoiser ----------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def velocity(self, X: torch.Tensor, sigma: float, guidance: float, clean_frames=(0,)) -> torch.Tensor:
        """X [48,L,h,w] normalised latent at noise level sigma -> flow velocity [48,L,h,w] (eps - x0)."""
        assert self.prompt_embeds is not None, "call set_prompt first"
        C, L, h, w = X.shape
        ts = torch.full((L, h // 2, w // 2), float(sigma) * 1000.0, device=self.device, dtype=torch.float32)
        for f in clean_frames:
            ts[f] = 0.0
        ts = ts.flatten()[None]  # [1, seq_len]
        hs = X[None].to(self.dtype)
        v_c = self.transformer(hidden_states=hs, timestep=ts, encoder_hidden_states=self.prompt_embeds,
                               return_dict=False)[0]
        if abs(guidance - 1.0) > 1e-6:
            v_u = self.transformer(hidden_states=hs, timestep=ts, encoder_hidden_states=self.neg_embeds,
                                   return_dict=False)[0]
            v_c = v_u + guidance * (v_c - v_u)
        return v_c[0].float()


REPO_A14B = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"


class Wan22A14BAdapter:
    """Wan2.2-I2V-A14B (MoE: high-noise `transformer` for t >= boundary, low-noise `transformer_2` below).

    Uses the Wan2.1 VAE (16 channels, 4x temporal, 8x spatial).  Image conditioning is NOT a clean latent frame but
    extra input channels: condition = [4-ch first-frame mask | 16-ch latent of (first frame, zeros...)] concatenated
    to the 16-ch noisy latent (36 input channels); all latent frames are denoised.  Exposes the same interface as the
    5B adapter (encode / decode / velocity) so every latent-space component is reused."""

    spatial = 8
    temporal = 4
    latent_channels = 16

    def __init__(self, path: Optional[str] = None, device: str = "cuda", dtype: torch.dtype = torch.bfloat16,
                 offload_text_encoder: bool = True, boundary_ratio: Optional[float] = None):
        from diffusers import WanImageToVideoPipeline

        self.device, self.dtype = torch.device(device), dtype
        self.pipe = WanImageToVideoPipeline.from_pretrained(path or _snapshot(REPO_A14B, "WAN22_A14B_DIR"), torch_dtype=dtype)
        self.pipe.to(device)
        self.vae = self.pipe.vae
        self.transformer, self.transformer_2 = self.pipe.transformer, self.pipe.transformer_2
        br = boundary_ratio if boundary_ratio is not None else self.pipe.config.boundary_ratio
        self.boundary_t = float(br) * 1000.0
        self.mean = torch.tensor(self.vae.config.latents_mean, dtype=torch.float32, device=device).view(1, -1, 1, 1, 1)
        self.std = torch.tensor(self.vae.config.latents_std, dtype=torch.float32, device=device).view(1, -1, 1, 1, 1)
        self.prompt_embeds = self.neg_embeds = None
        self.condition: Optional[torch.Tensor] = None  # [1,20,L,h,w]
        self.offload_text_encoder = offload_text_encoder
        self.config = SimpleNamespace(rectified_flow_training_config=SimpleNamespace(shift=3.0))

    set_prompt = Wan22Adapter.set_prompt
    encode = Wan22Adapter.encode
    decode = Wan22Adapter.decode

    @torch.no_grad()
    def set_condition(self, first_frame_u8: np.ndarray, num_frames: int) -> None:
        """diffusers prepare_latents (non-expand branch): mask [1,4,L,h,w] + latent of [image, zeros x (T-1)]."""
        from . import cosmos_nano

        img = cosmos_nano.frames_to_model(first_frame_u8[None])  # [1,3,1,H,W]
        H, W = img.shape[-2:]
        vid = torch.cat([img, torch.zeros((1, 3, num_frames - 1, H, W), device=img.device, dtype=img.dtype)], 2)
        lat = self.encode(vid)  # [1,16,L,h,w] normalised
        L, h, w = lat.shape[2:]
        mask = torch.ones((1, 1, num_frames, h, w), device=self.device)
        mask[:, :, 1:] = 0.0
        first = mask[:, :, 0:1].repeat_interleave(self.temporal, dim=2)
        mask = torch.cat([first, mask[:, :, 1:]], 2)                       # [1,1,4+T-1,h,w] = [1,1,4L,h,w]
        mask = mask.view(1, -1, self.temporal, h, w).transpose(1, 2)        # [1,4,L,h,w]
        self.condition = torch.cat([mask, lat], 1).to(self.dtype)

    offload_high_noise_expert: bool = True  # sigma only decreases: once below the boundary the high-noise expert is idle

    @torch.no_grad()
    def velocity(self, X: torch.Tensor, sigma: float, guidance: float, clean_frames=()) -> torch.Tensor:
        assert self.prompt_embeds is not None and self.condition is not None
        t = float(sigma) * 1000.0
        if t < self.boundary_t and self.offload_high_noise_expert and next(self.transformer.parameters()).is_cuda:
            self.transformer.to("cpu")  # frees ~28 GB for decode / geometry scoring in the low-noise phase
            torch.cuda.empty_cache()
        if t >= self.boundary_t and not next(self.transformer.parameters()).is_cuda:
            self.transformer.to(self.device)  # only if a caller goes back up in noise (not done by our samplers)
        model = self.transformer if t >= self.boundary_t else self.transformer_2
        hs = torch.cat([X[None].to(self.dtype), self.condition], 1)
        ts = torch.tensor([t], device=self.device, dtype=torch.float32)
        v_c = model(hidden_states=hs, timestep=ts, encoder_hidden_states=self.prompt_embeds, return_dict=False)[0]
        if abs(guidance - 1.0) > 1e-6:
            v_u = model(hidden_states=hs, timestep=ts, encoder_hidden_states=self.neg_embeds, return_dict=False)[0]
            v_c = v_u + guidance * (v_c - v_u)
        return v_c[0].float()


def _snapshot(repo: str, env_key: str) -> str:
    env = os.environ.get(env_key)
    if env:
        return env
    root = os.path.expanduser(f"~/.cache/huggingface/hub/models--{repo.replace('/', '--')}")
    ref = os.path.join(root, "refs", "main")
    if os.path.exists(ref):
        return os.path.join(root, "snapshots", open(ref).read().strip())
    hits = sorted(glob.glob(os.path.join(root, "snapshots", "*")))
    if not hits:
        raise FileNotFoundError(f"{repo} not in the HF cache; set {env_key}")
    return hits[-1]


def build_state_a14b(adapter: Wan22A14BAdapter, first_frame_u8: np.ndarray, num_frames: int, seed: int):
    """Pure-noise initial state (conditioning lives in the concat channels): (X, CM=0, REF=0), each [16,L,h,w]."""
    from . import data

    adapter.set_condition(first_frame_u8, num_frames)
    _, _, L, h, w = adapter.condition.shape
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    X = torch.randn((adapter.latent_channels, L, h, w), generator=g).to(adapter.device)
    return X, torch.zeros_like(X), torch.zeros_like(X)


def build_state(adapter: Wan22Adapter, first_frame_u8: np.ndarray, num_frames: int, seed: int):
    """Initial noisy state with the clean first-frame latent in place: (X, CM, REF) each [48,L,h,w]."""
    from . import cosmos_nano, data

    L = data.num_latent_frames(num_frames)
    z0 = adapter.encode(cosmos_nano.frames_to_model(first_frame_u8[None]))[0]  # [48,1,h,w] (1-frame video)
    C, _, h, w = z0.shape
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    X = torch.randn((C, L, h, w), generator=g).to(adapter.device)
    REF = torch.zeros_like(X)
    CM = torch.zeros_like(X)
    REF[:, 0] = z0[:, 0]
    CM[:, 0] = 1.0
    X = CM * REF + (1.0 - CM) * X
    return X, CM, REF


def make_velocity(adapter: Wan22Adapter, guidance: float):
    def fn(X: torch.Tensor, sigma: float) -> torch.Tensor:
        return adapter.velocity(X, sigma, guidance)
    return fn
