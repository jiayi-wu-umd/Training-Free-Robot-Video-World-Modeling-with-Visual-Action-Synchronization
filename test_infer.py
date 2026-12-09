"""Checks that run on a CPU in seconds, with a tiny randomly initialized Wan pipeline.

    python test_infer.py

They verify the sampler math and the wiring into the diffusers pipeline, not video quality.
"""
import torch
from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanTransformer3DModel

import infer


def test_schedule():
    w = [infer.sync_weight(k, 40, 0.45, 0.75) for k in range(40)]
    assert w[0] == 1.0 and w[17] == 1.0 and w[-1] == 0.0
    assert all(a >= b for a, b in zip(w, w[1:]))
    assert 0.0 < w[23] < 1.0


def test_step_matches_paper():
    """The scheduler step equals the implied-noise update written in the report."""
    torch.manual_seed(0)
    x, v, target = torch.randn(3, 1, 16, 3, 4, 4).unbind(0)
    mask = torch.rand(1, 1, 3, 4, 4)
    for k in (0, 5, 9):
        s = infer.SyncScheduler(num_train_timesteps=1000, shift=3.0)
        s.set_timesteps(10)
        s.set_sync(target, mask, 0.45, 0.75)
        s._step_index = k
        out = s.step(v, s.timesteps[k], x, return_dict=False)[0]
        sig, nxt = s.sigmas[k], s.sigmas[k + 1]
        lam = infer.sync_weight(k, 10, 0.45, 0.75)
        x0 = x - sig * v
        x0 = x0 + lam * mask * (target - x0)
        eps = (x - (1 - sig) * x0) / sig
        assert torch.allclose(out, (1 - nxt) * x0 + nxt * eps, atol=1e-5), k
    # without a target the step is a plain Euler flow step
    s = infer.SyncScheduler(num_train_timesteps=1000, shift=3.0)
    s.set_timesteps(10)
    out = s.step(v, s.timesteps[0], x, return_dict=False)[0]
    assert torch.allclose(out, x + (s.sigmas[1] - s.sigmas[0]) * v, atol=1e-5)


def toy_inputs(frames=9, height=32, width=32):
    """A grey bar that slides to the right over a static base, on a white background."""
    render = torch.ones(frames, height, width, 3)
    mask = torch.zeros(frames, height, width)
    for t in range(frames):
        render[t, 20:28, 4:12] = 0.2
        mask[t, 20:28, 4:12] = 1  # static base
        render[t, 6:12, 4 + 2 * t:10 + 2 * t] = 0.5
        mask[t, 6:12, 4 + 2 * t:10 + 2 * t] = 1  # moving link
    image = torch.rand(height, width, 3)
    return image, render, mask


def test_masks():
    image, render, mask = toy_inputs()
    moving = infer.moving_robot_mask(render, mask, dilation=1)
    assert moving[0].sum() == 0, "nothing moves at frame 0"
    assert moving[:, 22:26, 6:10].sum() == 0, "the static base is excluded"
    assert moving[4, 8, 15] == 1, "the moving link is included"
    m = infer.latent_mask(moving, 8, 4)
    assert m.shape == (1, 1, 3, 4, 4) and 0 <= m.min() and m.max() <= 1
    target = infer.composite_target(image, render, mask)
    assert torch.equal(target[3, 0, 0], image[0, 0]) and target[3, 9, 13, 0] == 0.5


def tiny_pipe():
    torch.manual_seed(0)
    vae = AutoencoderKLWan(base_dim=3, z_dim=16, dim_mult=[1, 1, 1, 1], num_res_blocks=1,
                           temperal_downsample=[False, True, True])
    cfg = dict(patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=12, in_channels=36,
               out_channels=16, text_dim=32, freq_dim=256, ffn_dim=32, num_layers=2,
               cross_attn_norm=True, qk_norm="rms_norm_across_heads", rope_max_seq_len=32)
    return WanImageToVideoPipeline(
        tokenizer=None, text_encoder=None, vae=vae, scheduler=infer.SyncScheduler(shift=3.0),
        transformer=WanTransformer3DModel(**cfg), transformer_2=WanTransformer3DModel(**cfg),
        image_encoder=None, image_processor=None, boundary_ratio=0.875,
    )


def test_pipeline():
    pipe = tiny_pipe()
    pipe.set_progress_bar_config(disable=True)
    image, render, mask = toy_inputs()
    embeds = dict(prompt_embeds=torch.randn(1, 8, 32), negative_prompt_embeds=torch.randn(1, 8, 32))

    # our latent normalization matches the pipeline's own encoding of its image condition
    cond_video = torch.cat([image[None], torch.zeros(8, 32, 32, 3) + 0.5])
    ours = infer.encode_video(pipe.vae, cond_video)
    pil = infer.Image.fromarray((image * 255).round().byte().numpy())
    pre = pipe.video_processor.preprocess(pil, height=32, width=32)
    _, cond = pipe.prepare_latents(pre, 1, 16, 32, 32, 9, torch.float32, torch.device("cpu"), None, None, None)
    ref = infer.encode_video(pipe.vae, torch.cat([((pre[0] + 1) / 2).permute(1, 2, 0)[None],
                                                  torch.zeros(8, 32, 32, 3) + 0.5]))
    assert torch.allclose(cond[:, 4:], ref, atol=1e-4), "latent normalization differs from the pipeline"
    assert ours.shape == (1, 16, 3, 4, 4)

    run = lambda **kw: infer.generate(pipe, image, render, mask, steps=6, **embeds, **kw)
    plain = run(sync=False)
    synced = run()
    assert plain.shape == (9, 32, 32, 3)
    assert abs(plain - synced).max() > 1e-3, "synchronization changed nothing"
    assert abs(run(sync=False) - plain).max() < 1e-5, "sampling is not deterministic"

    # with sync held to the last step, the final latent equals the target wherever m = 1
    captured = {}
    step = infer.SyncScheduler.step

    def spy(self, *a, **k):
        out = step(self, *a, **k)
        captured["x"] = out[0]
        return out

    infer.SyncScheduler.step = spy
    try:
        run(hold=2.0, release=3.0)
    finally:
        infer.SyncScheduler.step = step
    target, m = pipe.scheduler._sync[:2]
    full = (m == 1).expand_as(target)
    assert full.any() and torch.allclose(captured["x"][full], target[full], atol=1e-4)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
