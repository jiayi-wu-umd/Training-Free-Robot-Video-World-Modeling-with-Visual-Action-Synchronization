"""Generate one DROID episode with the frozen Cosmos3-Nano under a chosen variant and evaluate it.

Variants
  v2w    video2world from the real context frame(s) + prompt, no action information (lower bound)
  sync   + diffusion synchronization with the render instance (RenderSync)
  guide  + geometric-consistency guidance through MoGe-2 normals (NormalGuidance)
  full   sync + guide

Outputs (<out>/<episode>/<tag>/): pred.mp4, gt.mp4, render_instance.mp4, grid.mp4 (render normals | pred | gt),
pred_normals.mp4, run.json (config + timings + sampler trace), metrics.json / curves.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tfr import cosmos_nano, data, geometry, metrics, sync_sampler  # noqa: E402

ARM_NAMES = {"droid_fr3_robotiq": "Franka FR3", "droid_panda_robotiq": "Franka Panda"}


def default_prompt(ep: data.Episode) -> str:
    arm = ARM_NAMES.get(str(ep.meta.get("embodiment", "")), "Franka")
    task = ep.task.strip().rstrip(".")
    task = task[0].lower() + task[1:] if task else "manipulating objects on a table"
    return (f"A fixed camera view of a {arm} robot arm with a Robotiq parallel gripper {task}. "
            f"The camera is static; only the robot and the objects it touches move.")


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", default="AUTOLab+84bd5053+2023-07-27-10h-18m-57s")
    ap.add_argument("--root", default=str(data.DEFAULT_ROOT))
    ap.add_argument("--variant", choices=["v2w", "geo", "matcap", "sync", "guide", "full"], default="geo",
                    help="v2w = no action; geo = geometry-only gradient sync; matcap = latent sync with a robot shaded "
                         "from the FIRST FRAME's colours (normal->colour lookup; render gives geometry only); "
                         "sync = latent synchronization with the render composited over the first frame (the method of the report); full = sync + gradient guidance")
    # particle selection (orthogonal to the variant): geometry-consistency guided sampling without gradients
    ap.add_argument("--select", type=int, default=0, help="particles per step (0/1 = off)")
    ap.add_argument("--select-gamma", type=float, default=0.5, help="fresh-noise mixing weight for alternatives")
    ap.add_argument("--select-start", type=float, default=0.0)
    ap.add_argument("--select-end", type=float, default=0.7)
    ap.add_argument("--select-stride", type=int, default=2, help="score every k-th generated latent frame")
    ap.add_argument("--select-depth-weight", type=float, default=0.5)
    # WorldForge-style components (arXiv 2509.15130) on top of the latent sync
    ap.add_argument("--irr", action="store_true", help="intra-step recursive refinement: re-noise fused x0 to the current sigma and re-predict")
    ap.add_argument("--irr-end", type=float, default=0.65, help="apply IRR while k/n < this fraction")
    ap.add_argument("--dsg-rho", type=float, default=0.0, help="dual-path self-corrective guidance strength (paper: 4.0); needs --irr")
    ap.add_argument("--flf", action="store_true", help="flow-gated latent fusion: only motion channels receive the structure latent")
    ap.add_argument("--flf-lambda", type=float, default=0.65)
    ap.add_argument("--select-init", type=int, default=0, help="structural seed search: initial noises to try (0 = off)")
    ap.add_argument("--select-init-steps", type=int, default=6, help="steps run per candidate before scoring")
    # geo (GeometrySync)
    ap.add_argument("--geo-start", type=float, default=0.1)
    ap.add_argument("--geo-end", type=float, default=0.95)
    ap.add_argument("--geo-every", type=int, default=1)
    ap.add_argument("--geo-eta", type=float, default=0.5)
    ap.add_argument("--geo-eta-sigma-pow", type=float, default=0.0, help="step = eta * sigma**pow")
    ap.add_argument("--geo-inner", type=int, default=1, help="inner gradient iterations per step")
    ap.add_argument("--geo-frames", type=int, default=0, help="latent frames per step (0 = all generated frames)")
    ap.add_argument("--geo-pixel-frames", default="last", choices=["last", "mid", "all"])
    ap.add_argument("--geo-group", type=int, default=4, help="latent frames per autograd group")
    ap.add_argument("--geo-tokens", type=int, default=1200)
    ap.add_argument("--geo-depth-weight", type=float, default=0.0)
    ap.add_argument("--geo-depth-margin", type=float, default=0.05)
    ap.add_argument("--geo-bg-weight", type=float, default=0.0)
    ap.add_argument("--geo-momentum", type=float, default=0.0, help="re-apply this fraction of the previous step's correction")
    ap.add_argument("--geo-global-norm", action="store_true", help="one global gradient rms instead of per-frame")
    # background pin (orthogonal to the variant; appearance from frame 0 only, render gives the silhouette)
    ap.add_argument("--bgpin", action="store_true", help="pin latents far from the robot silhouette to the static frame-0 latent")
    ap.add_argument("--bgpin-dilate", type=int, default=48, help="pixel dilation of the robot-mask union before pinning")
    ap.add_argument("--bgpin-until", type=float, default=0.3)
    ap.add_argument("--bgpin-end", type=float, default=0.6)
    ap.add_argument("--frames", type=int, default=149, help="pixel frames incl. context (1+4k); 0 = episode max")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--cond-latent", type=int, default=1, help="clean context latent frames (1 -> 1 pixel frame)")
    ap.add_argument("--window-frames", type=int, default=149, help="model window (pixel frames, 1+4k); longer "
                    "episodes use overlapping windows synchronized through one canonical latent")
    ap.add_argument("--overlap-latent", type=int, default=8, help="latent-frame overlap between windows")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=6.0)
    ap.add_argument("--shift", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--negative-prompt", default=None)
    # sync
    ap.add_argument("--sync-full-until", type=float, default=0.35)
    ap.add_argument("--sync-end", type=float, default=0.65)
    ap.add_argument("--sync-start", type=float, default=0.0)
    ap.add_argument("--sync-gain", type=float, default=1.0)
    ap.add_argument("--sync-dilate", type=int, default=8)
    ap.add_argument("--sync-background", default="first", choices=["first", "real"])
    ap.add_argument("--sync-static", action="store_true", help="also sync static robot parts (default: moving only)")
    ap.add_argument("--sync-tau", type=int, default=12, help="render change threshold (0-255) for 'moving'")
    ap.add_argument("--matcap-smooth", type=float, default=0.0, help="Gaussian smoothing (in normal bins) of the first-frame matcap")
    # guide
    ap.add_argument("--guide-start", type=float, default=0.3)
    ap.add_argument("--guide-end", type=float, default=0.95)
    ap.add_argument("--guide-every", type=int, default=1)
    ap.add_argument("--guide-frames", type=int, default=4, help="latent frames decoded with grad per guided step")
    ap.add_argument("--guide-eta", type=float, default=0.5, help="normalised-gradient step on x0 (latent rms units)")
    ap.add_argument("--guide-tokens", type=int, default=1500)
    ap.add_argument("--guide-sigma-scaled", action="store_true")
    # io
    ap.add_argument("--out", default=str(ROOT / "outputs" / "runs"))
    ap.add_argument("--tag", default=None)
    ap.add_argument("--no-metrics", action="store_true")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--native-res", action="store_true", help="use the original 1280x720 videos/renders cropped to 1280x704 (Wan2.2 native)")
    ap.add_argument("--backbone", choices=["cosmos", "wan22", "wan14b"], default="cosmos",
                    help="frozen video model: Cosmos3-Nano (default), Wan2.2-TI2V-5B (same VAE/latents) or "
                         "Wan2.2-I2V-A14B (MoE, Wan2.1 16-ch VAE, 8x spatial) via diffusers")
    return ap.parse_args()


def save_grid(path, panels: list[np.ndarray], fps: float):
    h = min(p.shape[1] for p in panels)
    panels = [p[:, :h] for p in panels]
    data.write_video(path, np.concatenate(panels, axis=2), fps=fps)


def main():
    args = parse()
    t_start = time.time()
    tag = args.tag or f"{args.variant}_s{args.steps}_g{args.guidance:g}_seed{args.seed}"
    out_dir = Path(args.out) / args.episode / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[run] {args.episode} variant={args.variant} -> {out_dir}", flush=True)

    # ---------------------------------------------------------------- data
    if args.native_res:
        assert args.backbone == "wan22", "--native-res (1280x704) is only wired for the Wan2.2 backbone"
        ep_full = data.load_episode_native(args.episode, args.root)
    else:
        ep_full = data.load_episode(args.episode, args.root, with_render=args.variant in ("sync", "full", "matcap"))
    n_avail = ep_full.num_frames - args.start
    n_frames = data.valid_num_frames(n_avail if args.frames <= 0 else min(args.frames, n_avail))
    ep = ep_full.window(args.start, n_frames)
    prompt = args.prompt or default_prompt(ep)
    print(f"[run] frames={n_frames} (latent {data.num_latent_frames(n_frames)}) fps={ep.fps} prompt={prompt!r}",
          flush=True)
    # context video for the stock loader: the first pixel frames of the window
    ctx_path = out_dir / "context_src.mp4"
    n_ctx_px = 1 + 4 * (args.cond_latent - 1)
    data.write_video(ctx_path, ep.rgb[:max(n_ctx_px, 1)], fps=ep.fps, crf=8)

    # ---------------------------------------------------------------- model + batch(es)
    wan_state = None
    spatial = data.VAE_S            # VAE spatial compression of the backbone's latent grid
    skip_lat = args.cond_latent     # clean latent frames the hooks must not touch
    if args.backbone in ("wan22", "wan14b"):
        from tfr import wan22
        if args.backbone == "wan22":
            model = wan22.Wan22Adapter(args.checkpoint)
            model.set_prompt(prompt, args.negative_prompt)
            wan_state = wan22.build_state(model, ep.rgb[0], n_frames, args.seed)
            name = "Wan2.2-TI2V-5B"
        else:
            model = wan22.Wan22A14BAdapter(args.checkpoint)
            model.set_prompt(prompt, args.negative_prompt)
            wan_state = wan22.build_state_a14b(model, ep.rgb[0], n_frames, args.seed)
            spatial, skip_lat = model.spatial, 0  # no clean latent frame: conditioning is in the concat channels
            name = "Wan2.2-I2V-A14B"
        windows, L_win = [], data.num_latent_frames(n_frames)
        has_neg = True
        print(f"[run] {name} loaded ({time.time() - t_start:.0f}s); latent {tuple(wan_state[0].shape)}", flush=True)
    else:
        model = cosmos_nano.load_model(args.checkpoint)
    L_total = data.num_latent_frames(n_frames)
    if args.backbone == "cosmos":
        win_frames = min(args.window_frames, n_frames)
        L_win = data.num_latent_frames(win_frames)
        starts = [0]
        if L_total > L_win:
            stride = max(L_win - args.overlap_latent, 1)
            n_win = int(np.ceil((L_total - L_win) / stride)) + 1
            starts = [int(round(v)) for v in np.linspace(0, L_total - L_win, n_win)]  # evenly spaced, flush at both ends
        windows = []
        for i, s in enumerate(starts):
            cond = args.cond_latent if i == 0 else 0
            batch, sample_args, has_neg = cosmos_nano.build_v2w_batch(
                model, ep.rgb, prompt, win_frames, cond_latent_frames=cond, fps=int(round(ep.fps)),
                resolution="480", out_dir=out_dir / "_batch", negative_prompt=args.negative_prompt, vision_path_hint=ctx_path)
            windows.append(sync_sampler.Window(batch, has_neg, s))
        print(f"[run] model loaded ({time.time() - t_start:.0f}s); has_negative_prompt={has_neg}; "
              f"windows={[(w.start, L_win) for w in windows]} of {L_total} latent frames", flush=True)

    # ---------------------------------------------------------------- hooks
    hooks = []
    est = None
    run_info = {"args": vars(args), "prompt": prompt, "frames": n_frames, "episode": ep.meta}
    if args.variant in ("sync", "full", "matcap"):
        if args.variant == "matcap":
            from tfr import appearance
            mc = appearance.estimate_matcap(ep, smooth_bins=args.matcap_smooth)
            rv = appearance.shade_with_matcap(ep, mc, background=args.sync_background)
            run_info["matcap"] = {"coverage": mc["coverage"], "counts": mc["count"].sum((1, 2)).tolist()}
        else:
            rv = sync_sampler.composite_render_video(ep, background=args.sync_background)
        data.write_video(out_dir / "render_instance.mp4", rv, fps=ep.fps)
        z_r = cosmos_nano.encode_frames(model, rv)[0]
        m_lat = sync_sampler.latent_mask(ep, dilate_px=args.sync_dilate, gain=args.sync_gain,
                                         moving_only=not args.sync_static, tau=args.sync_tau, spatial=spatial).to(z_r.device)
        hooks.append(sync_sampler.RenderSync(z_r, m_lat, full_until=args.sync_full_until, end=args.sync_end,
                                             start=args.sync_start, skip_latent_frames=skip_lat,
                                             flf=args.flf, flf_lambda=args.flf_lambda))
        run_info["sync"] = {"latent_mask_mean": float(m_lat.mean()), "z_render_shape": list(z_r.shape)}
    if args.variant in ("geo", "guide", "full") or not args.no_metrics:
        est = geometry.NormalEstimator()
    if args.bgpin:
        import torch.nn.functional as F  # noqa: N812
        z_static = cosmos_nano.encode_frames(model, np.repeat(ep.rgb[:1], n_frames, 0))[0]  # [C,L,h,w] static frame-0 video
        m = torch.as_tensor(ep.mask_float())
        union = torch.maximum(m, m[:1].expand_as(m))[:, None]
        if args.bgpin_dilate > 0:
            union = F.max_pool2d(union, kernel_size=2 * args.bgpin_dilate + 1, stride=1, padding=args.bgpin_dilate)
        keep = torch.as_tensor(data.pool_mask_to_latent(union[:, 0].numpy(), spatial=spatial))
        keep = (keep * 4.0).clamp(0, 1).to(z_static.device)
        hooks.append(sync_sampler.BackgroundPin(z_static, keep, full_until=args.bgpin_until, end=args.bgpin_end,
                                                skip_latent_frames=skip_lat))
        run_info["bgpin"] = {"pinned_fraction": float((1 - keep).mean())}
    if args.variant == "geo":
        gs = sync_sampler.GeometrySync(
            model, est, ep.normals_cv(), ep.mask_float(), real_frame0=ep.rgb[0], start=args.geo_start, end=args.geo_end,
            every=args.geo_every, eta=args.geo_eta, eta_sigma_pow=args.geo_eta_sigma_pow, inner_iters=args.geo_inner,
            frames_per_step=args.geo_frames, pixel_frames=args.geo_pixel_frames, group_size=args.geo_group,
            num_tokens=args.geo_tokens, depth_weight=args.geo_depth_weight, depth_margin=args.geo_depth_margin,
            bg_weight=args.geo_bg_weight, skip_latent_frames=skip_lat)
        gs.momentum = args.geo_momentum
        gs.per_frame_norm = not args.geo_global_norm
        hooks.append(gs)
    if args.variant in ("guide", "full"):
        hooks.append(sync_sampler.NormalGuidance(
            model, est, ep.normals_cv(), ep.mask_float(), start=args.guide_start, end=args.guide_end,
            every=args.guide_every, frames_per_step=args.guide_frames, eta=args.guide_eta,
            skip_latent_frames=args.cond_latent, num_tokens=args.guide_tokens, sigma_scaled=args.guide_sigma_scaled))

    # ---------------------------------------------------------------- sample
    cfg = sync_sampler.SamplerConfig(num_steps=args.steps, guidance=args.guidance, shift=args.shift, seed=args.seed,
                                     irr=args.irr, irr_end=args.irr_end, dsg_rho=args.dsg_rho)
    torch.cuda.reset_peak_memory_stats()
    selector = None
    if (args.select and args.select > 1) or (args.select_init and args.select_init > 1):
        if est is None:
            est = geometry.NormalEstimator()
        selector = sync_sampler.GeometrySelector(
            model, est, ep.normals_cv(), ep.mask_float(), n_particles=max(args.select, 1), gamma=args.select_gamma,
            start=args.select_start, end=args.select_end, eval_stride=args.select_stride,
            depth_weight=args.select_depth_weight, skip_latent_frames=skip_lat, seed=args.seed,
            init_search=args.select_init, init_steps=args.select_init_steps)
    if args.backbone in ("wan22", "wan14b"):
        from tfr import wan22
        X, CM, REF = wan_state
        default_shift = 5.0 if args.backbone == "wan22" else 3.0  # scheduler flow_shift of each diffusers repo
        sigmas = cosmos_nano.sigma_schedule(args.steps, args.shift if args.shift is not None else default_shift)
        res = sync_sampler.sample_generic(wan22.make_velocity(model, args.guidance), X, CM, REF, sigmas, cfg, hooks,
                                          selector)
    else:
        res = sync_sampler.sample_windows(model, windows, cfg, hooks, overlap=args.overlap_latent, selector=selector)
    if selector is not None:
        run_info["selector_history"] = selector.history
    pred = cosmos_nano.decode_latent(model, res.latent)
    print(f"[run] sampled {n_frames} frames in {res.seconds:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB",
          flush=True)
    run_info.update({"sample_seconds": res.seconds, "sigmas": res.sigmas.tolist(), "trace": res.trace,
                     "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30})
    for h in hooks:
        if isinstance(h, (sync_sampler.NormalGuidance, sync_sampler.GeometrySync)):
            run_info["guidance_history"] = h.history
        if isinstance(h, sync_sampler.RenderSync) and h.flf_history:
            run_info["flf_history"] = h.flf_history

    # ---------------------------------------------------------------- save
    pred = pred[:n_frames]
    data.write_video(out_dir / "pred.mp4", pred, fps=ep.fps)
    data.write_video(out_dir / "gt.mp4", ep.rgb, fps=ep.fps)
    save_grid(out_dir / "grid.mp4", [ep.normal_gl, pred, ep.rgb], fps=ep.fps)
    (out_dir / "run.json").write_text(json.dumps(run_info, indent=1, default=str))

    # ---------------------------------------------------------------- metrics (generated frames only)
    if not args.no_metrics:
        g0 = 1 + 4 * (args.cond_latent - 1)  # first generated pixel frame
        with torch.no_grad():
            n_pred = est.predict_video(pred[g0:]).numpy()
            n_gt = est.predict_video(ep.rgb[g0:]).numpy()
        n_ref = ep.normals_cv()[g0:]
        m = ep.mask_float()[g0:]
        fm = metrics.frame_metrics(pred[g0:], ep.rgb[g0:], m, pred_normals=n_pred, ref_normals=n_ref, device="cuda")
        oracle = metrics.frame_metrics(ep.rgb[g0:], ep.rgb[g0:], m, pred_normals=n_gt, ref_normals=n_ref, device="cuda")
        summary = metrics.summarize({args.episode: fm})
        summary_oracle = {"normal_cos": metrics.bin_curve(oracle.normal_cos), "normal_deg": metrics.bin_curve(oracle.normal_deg)}
        (out_dir / "metrics.json").write_text(json.dumps({"summary": summary, "oracle_real_rgb": summary_oracle,
                                                          "first_generated_frame": g0}, indent=1))
        (out_dir / "curves.json").write_text(json.dumps(fm.as_dict()))
        vis = ((n_pred * 0.5 + 0.5) * 255).clip(0, 255).astype(np.uint8)
        data.write_video(out_dir / "pred_normals.mp4", vis, fps=ep.fps)
        print("[metrics] " + json.dumps({k: {b: round(v, 3) for b, v in d.items()} for k, d in summary.items()}),
              flush=True)
        print("[metrics-oracle(real rgb)] normal_cos " + json.dumps({b: round(v, 3) for b, v in summary_oracle['normal_cos'].items()}),
              flush=True)
    print(f"[run] done in {time.time() - t_start:.0f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
