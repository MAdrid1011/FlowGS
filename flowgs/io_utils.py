"""Self-contained 3DGS PLY loader, official test-view loader, and PSNR/SSIM/LPIPS evaluators."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def load_ply(ply_path: str, device: str = "cuda"):
    """Load standard 3DGS binary PLY checkpoint to `device` (`cuda` or `cpu` for sharded staging)."""
    with open(ply_path, "rb") as f:
        header_lines = []
        while True:
            line = f.readline().decode("ascii").strip()
            header_lines.append(line)
            if line == "end_header":
                break
        n_verts = 0
        props = []
        type_map = {
            "float": "<f4",
            "float32": "<f4",
            "double": "<f8",
            "uchar": "u1",
            "int": "<i4",
        }
        for line in header_lines:
            if line.startswith("element vertex"):
                n_verts = int(line.split()[-1])
            elif line.startswith("property "):
                parts = line.split()
                props.append((parts[2], type_map[parts[1]]))
        dt = np.dtype(props)
        raw = np.frombuffer(f.read(n_verts * dt.itemsize), dtype=dt)

    means = np.stack([raw["x"], raw["y"], raw["z"]], axis=-1).astype(np.float32)
    opacities = 1.0 / (1.0 + np.exp(-raw["opacity"].astype(np.float32)))
    scales = np.exp(np.stack([raw["scale_0"], raw["scale_1"], raw["scale_2"]], axis=-1).astype(np.float32))
    quats = np.stack([raw["rot_0"], raw["rot_1"], raw["rot_2"], raw["rot_3"]], axis=-1).astype(np.float32)
    quats = quats / np.maximum(np.linalg.norm(quats, axis=-1, keepdims=True), 1e-8)

    f_dc = np.stack([raw["f_dc_0"], raw["f_dc_1"], raw["f_dc_2"]], axis=-1).astype(np.float32)[:, None, :]
    rest_names = [p[0] for p in props if p[0].startswith("f_rest_")]
    rest_names.sort(key=lambda s: int(s.split("_")[-1]))
    if rest_names:
        f_rest = np.stack([raw[k] for k in rest_names], axis=-1).astype(np.float32)
        f_rest = f_rest.reshape(n_verts, 3, -1).transpose(0, 2, 1)
        sh = np.concatenate([f_dc, f_rest], axis=1)
    else:
        sh = f_dc

    return (
        torch.from_numpy(means).to(device),
        torch.from_numpy(quats).to(device),
        torch.from_numpy(scales).to(device),
        torch.from_numpy(opacities).to(device),
        torch.from_numpy(sh).to(device),
    )


def cam_to_viewmat_K(cam: dict, target_w: Optional[int] = 1920):
    """Convert cameras.json entry to CUDA viewmat [4,4], K [3,3], and tile-aligned (W, H)."""
    R_c2w = np.array(cam["rotation"], dtype=np.float32)
    t_c2w = np.array(cam["position"], dtype=np.float32)
    R_w2c = R_c2w.T
    t_w2c = -R_w2c @ t_c2w
    viewmat = np.eye(4, dtype=np.float32)
    viewmat[:3, :3] = R_w2c
    viewmat[:3, 3] = t_w2c

    W0, H0 = int(cam["width"]), int(cam["height"])
    if target_w is not None:
        scale = target_w / float(W0)
        W = int(round(W0 * scale))
        H = int(round(H0 * scale))
    else:
        W, H = W0, H0
    W = max(16, (W // 16) * 16)
    H = max(16, (H // 16) * 16)
    fx = float(cam["fx"]) * (W / float(W0))
    fy = float(cam["fy"]) * (H / float(H0))
    K = np.array([[fx, 0.0, W * 0.5], [0.0, fy, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)
    return torch.from_numpy(viewmat).cuda(), torch.from_numpy(K).cuda(), W, H


def load_test_views(scene_dir: Path, max_views: Optional[int] = None) -> list[tuple[dict, Optional[Path]]]:
    """Select official 3DGS test views matching gt/ filenames (fallback: every 8th camera)."""
    cams = json.loads((scene_dir / "cameras.json").read_text(encoding="utf-8"))
    gt_dir = scene_dir / "gt"
    gt_map: dict[str, Path] = {}
    if gt_dir.is_dir():
        for fp in gt_dir.iterdir():
            if fp.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                gt_map[fp.stem] = fp

    matched = [(c, gt_map[c["img_name"]]) for c in cams if c.get("img_name") in gt_map]
    if not matched:
        matched = [(c, None) for c in cams[::8]]
    if max_views is not None and max_views > 0 and len(matched) > max_views:
        idx = np.linspace(0, len(matched) - 1, max_views, dtype=int)
        matched = [matched[i] for i in idx]
    return matched


def load_gt_tensor(gt_path: Optional[Path], W: int, H: int) -> Optional[torch.Tensor]:
    if gt_path is None or not gt_path.exists():
        return None
    img = Image.open(gt_path).convert("RGB")
    if img.size != (W, H):
        img = img.resize((W, H), Image.Resampling.LANCZOS)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).cuda()


def compute_psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = torch.mean((a.clamp(0.0, 1.0) - b.clamp(0.0, 1.0)) ** 2).item()
    if mse <= 1e-12:
        return 99.0
    return 10.0 * math.log10(1.0 / mse)


def _gaussian_window(window_size: int = 11, sigma: float = 1.5, channels: int = 3, device="cuda") -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    g = g / g.sum()
    w2d = (g[:, None] * g[None, :]).unsqueeze(0).unsqueeze(0)
    return w2d.expand(channels, 1, window_size, window_size).contiguous()


def compute_ssim(img1: torch.Tensor, img2: torch.Tensor, window_size: int = 11) -> float:
    """Exact 3DGS-standard 11x11 Gaussian SSIM on [H, W, 3] CUDA tensors in [0, 1]."""
    x = img1.clamp(0.0, 1.0).permute(2, 0, 1).unsqueeze(0).float()
    y = img2.clamp(0.0, 1.0).permute(2, 0, 1).unsqueeze(0).float()
    win = _gaussian_window(window_size, 1.5, 3, x.device)
    pad = window_size // 2
    mu1 = F.conv2d(x, win, padding=pad, groups=3)
    mu2 = F.conv2d(y, win, padding=pad, groups=3)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = F.conv2d(x * x, win, padding=pad, groups=3) - mu1_sq
    sigma2_sq = F.conv2d(y * y, win, padding=pad, groups=3) - mu2_sq
    sigma12 = F.conv2d(x * y, win, padding=pad, groups=3) - mu1_mu2
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-12
    )
    return float(ssim_map.mean().item())


class LPIPSEvaluator:
    """Official VGG-LPIPS evaluator backed by `lpips` (fallback: `lpipsPyTorch`)."""

    def __init__(self, extra_paths: tuple[str, ...] = ()):
        self._fn = None
        self._mode = None
        for p in extra_paths:
            if Path(p).is_dir() and p not in sys.path:
                sys.path.insert(0, p)
        try:
            import lpips  # type: ignore
            self._model = lpips.LPIPS(net="vgg", verbose=False).cuda().eval()
            self._mode = "lpips"
            self._fn = self._eval_impl
        except Exception:
            try:
                from lpipsPyTorch.modules.lpips import LPIPS  # type: ignore
                self._model = LPIPS(net_type="vgg", version="0.1").cuda().eval()
                self._mode = "lpipsPyTorch"
                self._fn = self._eval_impl
            except Exception as exc:
                self._model = None
                self._fn = None
                self._err = exc

    @property
    def available(self) -> bool:
        return self._fn is not None

    @torch.no_grad()
    def _eval_impl(self, img1: torch.Tensor, img2: torch.Tensor) -> float:
        x = img1.clamp(0.0, 1.0).permute(2, 0, 1).unsqueeze(0).float()
        y = img2.clamp(0.0, 1.0).permute(2, 0, 1).unsqueeze(0).float()
        if self._mode == "lpips":
            x = x * 2.0 - 1.0
            y = y * 2.0 - 1.0
        return float(self._model(x, y).item())

    def __call__(self, img1: torch.Tensor, img2: torch.Tensor) -> float:
        if self._fn is None:
            raise RuntimeError(f"VGG-LPIPS unavailable (install `lpips` via requirements.txt): {self._err}")
        return self._fn(img1, img2)
