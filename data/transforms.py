"""Hand-centered cropping, canonical right-hand flipping, and extended pose-safe augmentations.

Applies TA-approved extended visual + crop-bbox augmentations strictly to the
Training split, preserving exact 3D camera-space ground-truth consistency.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class AddGaussianNoise:
    """Additive zero-mean Gaussian sensor noise on [0, 1] float tensors."""

    def __init__(self, std: float = 0.02, p: float = 0.3) -> None:
        self.std = float(std)
        self.p = float(p)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.std <= 0.0 or torch.rand(1).item() >= self.p:
            return tensor
        noisy = tensor + torch.randn_like(tensor) * self.std
        return torch.clamp(noisy, 0.0, 1.0)


def apply_bbox_jitter(
    cx: float,
    cy: float,
    box_size: float,
    aug_cfg: Dict[str, Any] | None,
    rng: np.random.Generator | None = None,
) -> Tuple[float, float, float]:
    """Pose-safe random bounding-box center shift and scale jitter (Training only).

    Does NOT modify camera-space 3D hand or object targets because `crop_meta`
    tracks the jittered (cx, cy, box_size) passed to the model.
    """
    if not aug_cfg:
        return cx, cy, box_size
    jitter_cfg = aug_cfg.get("crop_bbox_jitter")
    if not jitter_cfg:
        return cx, cy, box_size

    gen = rng if rng is not None else np.random.default_rng()
    if float(gen.random()) >= float(jitter_cfg.get("p", 0.7)):
        return cx, cy, box_size

    shift_frac = float(jitter_cfg.get("shift_frac", 0.08))
    scale_lo, scale_hi = jitter_cfg.get("scale_range", [0.90, 1.15])

    dx = float(gen.uniform(-shift_frac, shift_frac)) * box_size
    dy = float(gen.uniform(-shift_frac, shift_frac)) * box_size
    scale = float(gen.uniform(float(scale_lo), float(scale_hi)))
    return cx + dx, cy + dy, max(box_size * scale, 32.0)


def crop_and_resize_hand(
    image_rgb: np.ndarray,
    cx: float,
    cy: float,
    box_size: float,
    out_size: int = 256,
    flip_horizontal: bool = False,
) -> np.ndarray:
    """Extract a zero-padded square crop centered at (cx, cy) with side `box_size`, resized to `out_size`."""
    h, w = image_rgb.shape[:2]
    half = 0.5 * float(box_size)
    x1 = int(round(cx - half))
    y1 = int(round(cy - half))
    x2 = x1 + max(int(round(box_size)), 2)
    y2 = y1 + max(int(round(box_size)), 2)

    pad_left = max(0, -x1)
    pad_top = max(0, -y1)
    pad_right = max(0, x2 - w)
    pad_bottom = max(0, y2 - h)

    src_x1 = max(0, x1)
    src_y1 = max(0, y1)
    src_x2 = min(w, x2)
    src_y2 = min(h, y2)

    if src_x2 <= src_x1 or src_y2 <= src_y1:
        crop = np.zeros((out_size, out_size, 3), dtype=np.uint8)
    else:
        patch = image_rgb[src_y1:src_y2, src_x1:src_x2]
        if pad_left > 0 or pad_top > 0 or pad_right > 0 or pad_bottom > 0:
            patch = cv2.copyMakeBorder(
                patch, pad_top, pad_bottom, pad_left, pad_right, borderType=cv2.BORDER_CONSTANT, value=(0, 0, 0)
            )
        interp = cv2.INTER_AREA if patch.shape[0] > out_size else cv2.INTER_LINEAR
        crop = cv2.resize(patch, (out_size, out_size), interpolation=interp)

    if flip_horizontal:
        crop = np.ascontiguousarray(crop[:, ::-1, :])
    return crop


def build_crop_meta(
    cx: float,
    cy: float,
    box_size: float,
    K: np.ndarray,
    img_w: int = 640,
    img_h: int = 480,
    flipped: bool = False,
) -> np.ndarray:
    """Build normalized CLIFF-style crop + camera conditioning vector (7,) float32.

    Encodes crop offset from camera principal point, relative crop scale, and
    normalized focal length so downstream 3D heads can recover global depth/translation.
    """
    fx, fy = float(K[0, 0]), float(K[1, 1])
    ppx, ppy = float(K[0, 2]), float(K[1, 2])
    eff_cx = (float(img_w) - cx) if flipped else cx
    eff_ppx = (float(img_w) - ppx) if flipped else ppx

    diag = float(np.hypot(img_w, img_h))
    return np.array(
        [
            (eff_cx - eff_ppx) / max(fx, 1e-6),  # normalized x-ray angle of crop center
            (cy - ppy) / max(fy, 1e-6),          # normalized y-ray angle of crop center
            box_size / max(fx, 1e-6),            # angular width of hand crop
            eff_cx / float(img_w),               # normalized pixel x
            cy / float(img_h),                   # normalized pixel y
            box_size / diag,                     # relative crop size
            fx / diag,                           # normalized focal length
        ],
        dtype=np.float32,
    )


def build_image_transforms(is_train: bool, aug_cfg: Dict[str, Any] | None = None) -> transforms.Compose:
    """Build TorchVision transform pipeline (extended pose-safe augmentations on Train only)."""
    pil_ops: list[Any] = []
    tensor_ops: list[Any] = [transforms.ToTensor()]

    if is_train and aug_cfg:
        cj = aug_cfg.get("color_jitter")
        if cj:
            pil_ops.append(
                transforms.RandomApply(
                    [
                        transforms.ColorJitter(
                            brightness=float(cj.get("brightness", 0.25)),
                            contrast=float(cj.get("contrast", 0.25)),
                            saturation=float(cj.get("saturation", 0.25)),
                            hue=float(cj.get("hue", 0.05)),
                        )
                    ],
                    p=float(cj.get("p", 0.8)),
                )
            )

        gb = aug_cfg.get("gaussian_blur")
        if gb:
            sigma = tuple(float(s) for s in gb.get("sigma", [0.1, 2.0]))
            pil_ops.append(
                transforms.RandomApply(
                    [transforms.GaussianBlur(kernel_size=int(gb.get("kernel_size", 5)), sigma=sigma)],
                    p=float(gb.get("p", 0.3)),
                )
            )

        sharp = aug_cfg.get("random_adjust_sharpness")
        if sharp:
            pil_ops.append(
                transforms.RandomAdjustSharpness(
                    sharpness_factor=float(sharp.get("sharpness_factor", 1.5)),
                    p=float(sharp.get("p", 0.25)),
                )
            )

        gray = aug_cfg.get("random_grayscale")
        if gray:
            pil_ops.append(transforms.RandomGrayscale(p=float(gray.get("p", 0.08))))

        noise = aug_cfg.get("gaussian_noise")
        if noise:
            tensor_ops.append(
                AddGaussianNoise(std=float(noise.get("std", 0.02)), p=float(noise.get("p", 0.3)))
            )

    tensor_ops.append(transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))

    if is_train and aug_cfg:
        erasing = aug_cfg.get("random_erasing")
        if erasing:
            tensor_ops.append(
                transforms.RandomErasing(
                    p=float(erasing.get("p", 0.35)),
                    scale=tuple(float(x) for x in erasing.get("scale", [0.02, 0.15])),
                    ratio=tuple(float(x) for x in erasing.get("ratio", [0.3, 3.3])),
                    value=0.0,
                )
            )

    return transforms.Compose(pil_ops + tensor_ops)


def apply_image_transform(crop_rgb_uint8: np.ndarray, transform_fn: transforms.Compose) -> torch.Tensor:
    """Convert uint8 RGB crop (H, W, 3) through PIL/TorchVision transform pipeline to (3, H, W) tensor."""
    pil_img = Image.fromarray(crop_rgb_uint8)
    return transform_fn(pil_img)
