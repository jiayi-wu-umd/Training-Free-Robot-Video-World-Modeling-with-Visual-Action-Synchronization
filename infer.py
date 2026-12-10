"""Inference code: training-free robot video generation with visual action synchronization.

A rendered robot motion (the "visual action") steers a frozen image-to-video model at
sampling time. No weight is trained or updated.

    python infer.py --image first.png --render render.mp4 --mask mask.mp4 \
        --prompt "A fixed camera view of a robot arm picking up the cup." --out out.mp4

This code implements the synchronization-only variant (Ours-fast in the report) on
Wan2.2-I2V-A14B through diffusers. The Cosmos3-Nano code, with geometry-based selection,
is in cosmos3/.
"""
import argparse
import inspect

import imageio
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from diffusers import FlowMatchEulerDiscreteScheduler

# Wan's default negative prompt.
NEGATIVE = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
    "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，"
    "手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)


# --------------------------------------------------------------------------- schedule

def sync_weight(k, n, hold, release):
    """lambda_k: 1 until `hold`, linear to 0 at `release` (fractions of the n steps)."""
    f = k / max(n - 1, 1)
    if f < hold:
        return 1.0
    if f < release:
        return (release - f) / (release - hold)
    return 0.0


class SyncScheduler(FlowMatchEulerDiscreteScheduler):
    """Euler flow sampler that synchronizes the clean estimate with a render target.

    At step k, with x_k at noise level s_k and predicted velocity v:
        x0_hat   = x_k - s_k * v                       clean estimate
        x0_tilde = x0_hat + lam_k * m * (z_R - x0_hat) pull the robot region to the render
        eps_hat  = (x_k - (1 - s_k) * x0_tilde) / s_k  noise implied by the edited estimate
        x_{k+1}  = (1 - s_{k+1}) * x0_tilde + s_{k+1} * eps_hat
    The last two lines equal an Euler step with the edited velocity (x_k - x0_tilde) / s_k,
    which is how the step is computed here. No fresh noise is added.
    """

    def set_sync(self, target, mask, hold=0.45, release=0.75):
        self._sync = (target.float(), mask.float(), float(hold), float(release))

    def step(self, model_output, timestep, sample, *args, **kwargs):
        if self.step_index is None:
            self._init_step_index(timestep)
        velocity = model_output.float()
        sync = getattr(self, "_sync", None)
        if sync is not None:
            target, mask, hold, release = sync
            lam = sync_weight(self.step_index, len(self.sigmas) - 1, hold, release)
            if lam > 0:
                x = sample.float()
                sigma = self.sigmas[self.step_index].to(x.device)
                x0 = x - sigma * velocity
                x0 = x0 + lam * mask.to(x.device) * (target.to(x.device) - x0)
                velocity = (x - x0) / sigma
        return super().step(velocity, timestep, sample, *args, **kwargs)


# --------------------------------------------------------------------------- inputs

def num_valid_frames(n, temporal=4):
    """Largest frame count <= n of the form temporal * j + 1."""
    return (n - 1) // temporal * temporal + 1


def read_video(path, size, max_frames):
    """Read a video as float RGB in [0, 1], shape (T, H, W, 3), resized to size=(W, H)."""
    frames = []
    reader = imageio.get_reader(path)
    for frame in reader:
        frames.append(np.asarray(Image.fromarray(frame[..., :3]).resize(size, Image.BICUBIC)))
        if len(frames) >= max_frames:
            break
    reader.close()
    return torch.from_numpy(np.stack(frames)).float() / 255.0


def dilate(mask, px):
    """Binary dilation of (T, H, W) masks by `px` pixels."""
    return F.max_pool2d(mask[:, None], 2 * px + 1, stride=1, padding=px)[:, 0]


def erode(mask, px):
    return 1.0 - dilate(1.0 - mask, px)


def composite_target(image, render, mask):
    """S_t = erode(M_t) * R_t + (1 - erode(M_t)) * I_0: the render pasted on the first frame."""
    m = erode(mask, 1)[..., None]
    return m * render + (1.0 - m) * image[None]


def moving_robot_mask(render, mask, threshold=12 / 255, dilation=8):
    """Robot pixels at frame t whose silhouette or shaded render differs from frame 0."""
    changed = (mask != mask[:1]) | ((render - render[:1]).abs().amax(dim=-1) > threshold)
    return dilate((mask.bool() & changed).float(), dilation)


def latent_mask(pixel_mask, spatial, temporal):
    """Average a (T, H, W) pixel mask over VAE cells: (1, 1, 1 + (T - 1) / temporal, H / s, W / s)."""
    m = F.avg_pool2d(pixel_mask[:, None], spatial)[:, 0]
    rest = m[1:].reshape(-1, temporal, *m.shape[1:]).mean(dim=1)
    return torch.cat([m[:1], rest])[None, None]


@torch.no_grad()
def encode_video(vae, video, device=None):
    """Encode (T, H, W, 3) frames in [0, 1] to normalized Wan latents (1, C, T', H', W').

    `device` is where the VAE runs; with CPU offload it differs from where the VAE rests.
    """
    x = (video * 2.0 - 1.0).permute(3, 0, 1, 2)[None].to(device or vae.device, vae.dtype)
    z = vae.encode(x).latent_dist.mode().float()
    mean = torch.tensor(vae.config.latents_mean, device=z.device).view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=z.device).view(1, -1, 1, 1, 1)
    return (z - mean) / std


# --------------------------------------------------------------------------- sampling

def generate(pipe, image, render, mask, *, steps=40, guidance=3.5, shift=3.0,
             hold=0.45, release=0.75, sync=True, seed=0, **prompt_kwargs):
    """Sample a video. image: (H, W, 3); render: (T, H, W, 3); mask: (T, H, W); all in [0, 1].

    Returns frames as a float array (T, H, W, 3) in [0, 1].
    """
    frames, height, width = render.shape[:3]
    pipe.scheduler = SyncScheduler(num_train_timesteps=1000, shift=shift)
    if sync:
        target = encode_video(pipe.vae, composite_target(image, render, mask), pipe._execution_device)
        m = latent_mask(moving_robot_mask(render, mask),
                        pipe.vae_scale_factor_spatial, pipe.vae_scale_factor_temporal)
        pipe.scheduler.set_sync(target, m, hold, release)

    kwargs = dict(
        image=Image.fromarray((image * 255).round().byte().numpy()),
        height=height, width=width, num_frames=frames,
        num_inference_steps=steps, guidance_scale=guidance,
        generator=torch.Generator("cpu").manual_seed(seed),
        output_type="np", **prompt_kwargs,
    )
    if "guidance_scale_2" in inspect.signature(pipe.__call__).parameters:
        kwargs["guidance_scale_2"] = guidance  # same scale for both Wan2.2 experts
    return pipe(**kwargs).frames[0]


def load_config(path, parser):
    """Read a YAML config whose keys are command-line options and return them as parser defaults."""
    import yaml

    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    known = {a.dest for a in parser._actions}
    out = {}
    for key, value in cfg.items():
        dest = key.replace("-", "_")
        if dest == "sync":  # "sync: false" is the --no-sync switch
            out["no_sync"] = not value
        elif dest in known:
            out[dest] = value
        else:
            parser.error(f"{path}: unknown option '{key}'")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="YAML file with option values (see configs/); command-line options win")
    p.add_argument("--image", required=True, help="real first frame")
    p.add_argument("--render", required=True, help="robot render video, aligned with the camera")
    p.add_argument("--mask", help="robot mask video (white = robot); default: non-white render pixels")
    p.add_argument("--prompt", required=True)
    p.add_argument("--negative-prompt", default=NEGATIVE)
    p.add_argument("--out", default="out.mp4")
    p.add_argument("--model", default="Wan-AI/Wan2.2-I2V-A14B-Diffusers")
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--frames", type=int, default=149, help="at most this many frames (4k + 1)")
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--guidance", type=float, default=3.5)
    p.add_argument("--shift", type=float, default=3.0)
    p.add_argument("--hold", type=float, default=0.45, help="full-strength sync until this fraction of steps")
    p.add_argument("--release", type=float, default=0.75, help="sync reaches zero at this fraction of steps")
    p.add_argument("--no-sync", action="store_true", help="plain image-to-video sampling (no action)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--offload", action="store_true", help="keep idle sub-models on the CPU (less GPU memory)")
    p.add_argument("--save-target", help="also save the composite sync target to this path")
    config = argparse.ArgumentParser(add_help=False)
    config.add_argument("--config")
    config_path = config.parse_known_args()[0].config
    if config_path:
        p.set_defaults(**load_config(config_path, p))
    args = p.parse_args()

    from diffusers import WanImageToVideoPipeline
    from diffusers.utils import export_to_video

    size = (args.width, args.height)
    render = read_video(args.render, size, args.frames)
    render = render[: num_valid_frames(len(render))]
    if args.mask:
        mask = (read_video(args.mask, size, len(render)).mean(dim=-1) > 0.5).float()
    else:
        mask = ((1.0 - render).amax(dim=-1) > 8 / 255).float()
    image = torch.from_numpy(np.asarray(Image.open(args.image).convert("RGB").resize(size, Image.BICUBIC))).float() / 255.0
    if args.save_target:
        export_to_video(list(composite_target(image, render, mask).numpy()), args.save_target, fps=args.fps)

    pipe = WanImageToVideoPipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    pipe.vae.to(torch.float32)
    if args.offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")

    video = generate(
        pipe, image, render, mask,
        steps=args.steps, guidance=args.guidance, shift=args.shift,
        hold=args.hold, release=args.release, sync=not args.no_sync, seed=args.seed,
        prompt=args.prompt, negative_prompt=args.negative_prompt,
    )
    export_to_video(list(video), args.out, fps=args.fps)
    print("saved", args.out)


if __name__ == "__main__":
    main()
