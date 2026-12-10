"""Paired DROID episodes: real RGB + pixel-aligned robot-body renders (the *fixed action*).

Source: <TFR_DATA_ROOT>/<uuid>/{rgb,normal_robot,mask_robot}.mp4 (832x480, 15 fps,
frame-aligned; normals in OpenGL camera convention, encoded (n+1)/2, background 0) + selection.json.  The shaded
robot render (white CAD render on white) lives next to the source at <source_render>/render.mp4 (1280x720) and is
rescaled with the same `scale=W:H:flags=area` mapping the prep used, so it stays pixel-aligned.

Nothing here touches the diffusion model; this module only produces aligned uint8 arrays and latent-grid masks.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

DEFAULT_ROOT = Path(os.environ.get("TFR_DATA_ROOT", "data/worldmodel"))

# Wan2.2 VAE used by Cosmos3-Nano: 4x temporal (first frame alone), 16x spatial; the DiT then patchifies 2x2 -> 32 px/token.
VAE_T = 4
VAE_S = 16
PATCH = 2


# ----------------------------------------------------------------------------------------------------------------------
# video io
# ----------------------------------------------------------------------------------------------------------------------
def read_video(path: str | os.PathLike, max_frames: Optional[int] = None, size: Optional[tuple[int, int]] = None,
               gray: bool = False) -> np.ndarray:
    """Decode an mp4 to uint8 [T,H,W,3] (RGB) or [T,H,W] if gray.  `size=(W,H)` rescales with area interpolation."""
    path = str(path)
    try:
        import cv2  # noqa: WPS433
    except ImportError:  # pragma: no cover - fallback for envs without opencv
        cv2 = None
    frames = []
    if cv2 is not None:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise FileNotFoundError(path)
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if size is not None and (bgr.shape[1], bgr.shape[0]) != tuple(size):
                bgr = cv2.resize(bgr, tuple(size), interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if gray else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if max_frames is not None and len(frames) >= max_frames:
                break
        cap.release()
    else:
        import imageio.v3 as iio
        from PIL import Image

        for rgb in iio.imiter(path, plugin="pyav"):
            if size is not None and (rgb.shape[1], rgb.shape[0]) != tuple(size):
                rgb = np.asarray(Image.fromarray(rgb).resize(tuple(size), Image.BOX))
            frames.append(np.asarray(Image.fromarray(rgb).convert("L")) if gray else rgb)
            if max_frames is not None and len(frames) >= max_frames:
                break
    if not frames:
        raise RuntimeError(f"no frames decoded from {path}")
    return np.stack(frames, 0)


def write_video(path: str | os.PathLike, frames: np.ndarray, fps: float = 15.0, crf: int = 14) -> None:
    """uint8 [T,H,W,3] RGB -> mp4 (libx264, yuv420p). Even dims are padded by replicating the last row/col."""
    import av
    from fractions import Fraction

    frames = np.asarray(frames)
    if frames.ndim == 3:
        frames = np.repeat(frames[..., None], 3, -1)
    t, h, w, _ = frames.shape
    if h % 2 or w % 2:
        frames = np.pad(frames, ((0, 0), (0, h % 2), (0, w % 2), (0, 0)), mode="edge")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    rate = Fraction(fps).limit_denominator(1000)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=rate)
        stream.width, stream.height = int(frames.shape[2]), int(frames.shape[1])
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": str(int(crf)), "preset": "medium"}
        for f in frames:
            frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(f.astype(np.uint8)), format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


# ----------------------------------------------------------------------------------------------------------------------
# episode container
# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class Episode:
    key: str
    root: Path
    meta: dict
    rgb: np.ndarray                       # [T,H,W,3] uint8, real camera
    normal_gl: np.ndarray                 # [T,H,W,3] uint8, robot normals, OpenGL camera convention, bg 0
    mask: np.ndarray                      # [T,H,W] uint8 0/255, robot silhouette
    render: Optional[np.ndarray] = None   # [T,H,W,3] uint8 shaded CAD render (white bg), optional
    extras: dict = field(default_factory=dict)

    # -- basic properties ------------------------------------------------------------------------------------------
    @property
    def num_frames(self) -> int:
        return int(self.rgb.shape[0])

    @property
    def hw(self) -> tuple[int, int]:
        return int(self.rgb.shape[1]), int(self.rgb.shape[2])

    @property
    def fps(self) -> float:
        return float(self.meta.get("fps", 15))

    @property
    def task(self) -> str:
        return str(self.meta.get("task", ""))

    def window(self, start: int, num_frames: int) -> "Episode":
        """Frame window [start, start+num_frames) with every stream sliced identically."""
        sl = slice(start, start + num_frames)
        return Episode(self.key, self.root, dict(self.meta, window_start=start, window_frames=num_frames),
                       self.rgb[sl], self.normal_gl[sl], self.mask[sl],
                       None if self.render is None else self.render[sl], dict(self.extras))

    # -- derived tensors ---------------------------------------------------------------------------------------------
    def mask_float(self) -> np.ndarray:
        return (self.mask.astype(np.float32) / 255.0 > 0.5).astype(np.float32)

    def normals_cv(self) -> np.ndarray:
        """Robot normals as float32 unit vectors [T,H,W,3] in the OpenCV camera convention (x right, y down, z forward).
        Background (no robot) is zero."""
        return normals_gl_to_cv(self.normal_gl, self.mask_float())


def normals_gl_to_cv(normal_gl_u8: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """(n+1)/2-encoded OpenGL normals (x right, y up, z toward viewer) -> unit OpenCV normals (x right, y down, z forward).
    OpenGL -> OpenCV flips y and z.  Returns float32 [..., 3]; zero where mask==0 (or where the encoded normal is ~0)."""
    n = normal_gl_u8.astype(np.float32) / 255.0 * 2.0 - 1.0
    n[..., 1] *= -1.0
    n[..., 2] *= -1.0
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    valid = norm[..., 0] > 0.2
    if mask is not None:
        valid &= mask > 0.5
    n = np.where(valid[..., None], n / np.clip(norm, 1e-6, None), 0.0).astype(np.float32)
    return n


def list_episodes(root: Path | str = DEFAULT_ROOT) -> list[dict]:
    """Episode meta dicts from selection.json (falls back to directory listing)."""
    root = Path(root)
    sel = root / "selection.json"
    if sel.exists():
        data = json.loads(sel.read_text())
        return list(data.get("meta", []))
    out = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        mj = d / "meta.json"
        out.append(json.loads(mj.read_text()) if mj.exists() else {"key": d.name, "dir": d.name})
    return out


def load_episode(key: str, root: Path | str = DEFAULT_ROOT, max_frames: Optional[int] = None,
                 with_render: bool = True, size: Optional[tuple[int, int]] = None) -> Episode:
    """Load one paired episode.  All streams are truncated to their common frame count (and `max_frames`)."""
    root = Path(root)
    d = root / key
    meta_path = d / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"key": key, "dir": key}
    rgb = read_video(d / "rgb.mp4", max_frames, size)
    nrm = read_video(d / "normal_robot.mp4", max_frames, size)
    msk = read_video(d / "mask_robot.mp4", max_frames, size, gray=True)
    t = min(len(rgb), len(nrm), len(msk))
    render = None
    if with_render:
        src = meta.get("source_render")
        rpath = Path(src) / "render.mp4" if src else None
        if rpath is not None and rpath.exists():
            render = read_video(rpath, max_frames, size=(rgb.shape[2], rgb.shape[1]))
            t = min(t, len(render))
            render = render[:t]
    msk = ((msk[:t] > 127).astype(np.uint8) * 255)
    return Episode(key, root, meta, rgb[:t], nrm[:t], msk, render)


def load_episode_native(key: str, root: Path | str = DEFAULT_ROOT, max_frames: Optional[int] = None,
                        height: int = 704, width: int = 1280) -> Episode:
    """Same episode at the ORIGINAL 1280x720 camera resolution (source rgb + source render dir), centre-cropped to
    ``height x width`` (default 1280x704 = Wan2.2 native).  Frames are aligned 1:1 as in the 832x480 prep."""
    root = Path(root)
    meta = json.loads((root / key / "meta.json").read_text())
    src_rgb, src_render = Path(meta["source_rgb"]), Path(meta["source_render"])
    rgb = read_video(src_rgb, max_frames)
    nrm = read_video(src_render / "normal.mp4", max_frames)
    msk = read_video(src_render / "mask.mp4", max_frames, gray=True)
    render = read_video(src_render / "render.mp4", max_frames)
    t = min(len(rgb), len(nrm), len(msk), len(render))
    H, W = rgb.shape[1:3]
    y0, x0 = (H - height) // 2, (W - width) // 2
    sl = (slice(None), slice(y0, y0 + height), slice(x0, x0 + width))
    msk = ((msk[:t][sl] > 127).astype(np.uint8) * 255)
    meta = dict(meta, size=[width, height], native=True)
    return Episode(key, root, meta, rgb[:t][sl], nrm[:t][sl], msk, render[:t][sl])


def iter_episodes(root: Path | str = DEFAULT_ROOT, keys: Optional[list[str]] = None, **kw) -> Iterator[Episode]:
    metas = list_episodes(root)
    for m in metas:
        k = m.get("key") or m.get("dir")
        if keys is not None and k not in keys:
            continue
        yield load_episode(k, root, **kw)


# ----------------------------------------------------------------------------------------------------------------------
# latent-grid helpers (pixel frames <-> Wan latent frames / DiT tokens)
# ----------------------------------------------------------------------------------------------------------------------
def num_latent_frames(num_frames: int) -> int:
    """Wan VAE: latent frame 0 <- pixel frame 0; latent frame k>=1 <- pixel frames 4k-3..4k.  Requires T = 1 + 4(L-1)."""
    if (num_frames - 1) % VAE_T:
        raise ValueError(f"num_frames must be 1 + 4k, got {num_frames}")
    return 1 + (num_frames - 1) // VAE_T


def valid_num_frames(num_frames: int) -> int:
    """Largest T' <= num_frames with T' = 1 + 4k."""
    return 1 + ((num_frames - 1) // VAE_T) * VAE_T


def latent_frame_groups(num_frames: int) -> list[list[int]]:
    """Pixel-frame indices feeding each latent frame."""
    groups = [[0]]
    for k in range(1, num_latent_frames(num_frames)):
        groups.append(list(range(4 * k - 3, 4 * k + 1)))
    return groups


def pool_mask_to_latent(mask: np.ndarray, spatial: int = VAE_S, temporal: bool = True) -> np.ndarray:
    """Fractional robot coverage per latent cell.  mask [T,H,W] float/uint8 -> [L, H/spatial, W/spatial] float32
    (temporal grouping as the VAE) or [T, h, w] when temporal=False."""
    m = mask.astype(np.float32)
    if m.max() > 1.0:
        m = m / 255.0
    t, h, w = m.shape
    assert h % spatial == 0 and w % spatial == 0, (h, w, spatial)
    m = m.reshape(t, h // spatial, spatial, w // spatial, spatial).mean((2, 4))
    if not temporal:
        return m
    groups = latent_frame_groups(t)
    return np.stack([m[g].mean(0) for g in groups], 0)


def upsample_latent_mask(mask_lat: np.ndarray, num_frames: int, hw: tuple[int, int]) -> np.ndarray:
    """Inverse of pool_mask_to_latent for visualisation: [L,h,w] -> [T,H,W] nearest."""
    groups = latent_frame_groups(num_frames)
    out = np.zeros((num_frames, *hw), np.float32)
    h, w = hw
    sh, sw = h // mask_lat.shape[1], w // mask_lat.shape[2]
    for li, g in enumerate(groups):
        up = np.kron(mask_lat[li], np.ones((sh, sw), np.float32))
        for f in g:
            out[f] = up
    return out
