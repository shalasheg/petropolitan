#!/usr/bin/env python3
"""Landscape season transformation (autumn <-> summer).

The script performs two independent passes:
- autumn frame -> summer look;
- summer frame -> autumn look.

General principle:
1) foliage is detected in HSV with a soft mask;
2) foliage hue is remapped to the target range;
3) saturation and value in the foliage area are adjusted for the season;
4) the result is softly blended with the original image.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class LeafMaskRule:
    """Rules for foliage detection in HSV space."""

    hue_windows: tuple[tuple[int, int], ...]
    sat_min: int
    val_min: int


@dataclass(frozen=True)
class SeasonPlan:
    """Color transfer parameters for the target season."""

    source_rule: str
    source_hue_windows: tuple[tuple[int, int], ...]
    target_hue_min: int
    target_hue_max: int
    sat_scale: float
    val_scale: float


LEAF_RULES: dict[str, LeafMaskRule] = {
    "autumn": LeafMaskRule(hue_windows=((0, 35), (170, 179)), sat_min=35, val_min=50),
    "summer": LeafMaskRule(hue_windows=((30, 85),), sat_min=30, val_min=40),
}

SEASON_PLANS: dict[str, SeasonPlan] = {
    "summer": SeasonPlan(
        source_rule="autumn",
        source_hue_windows=LEAF_RULES["autumn"].hue_windows,
        target_hue_min=42,
        target_hue_max=62,
        sat_scale=0.60,
        val_scale=0.90,
    ),
    "autumn": SeasonPlan(
        source_rule="summer",
        source_hue_windows=LEAF_RULES["summer"].hue_windows,
        target_hue_min=9,
        target_hue_max=31,
        sat_scale=1.35,
        val_scale=1.08,
    ),
}


def read_bgr(path: str) -> np.ndarray:
    """Loads an image in BGR format."""
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Не удалось прочитать изображение: {path}")
    return image


def write_bgr(path: str, image: np.ndarray) -> None:
    """Saves an image and validates write success."""
    if not cv2.imwrite(path, image):
        raise OSError(f"Не удалось записать изображение: {path}")


def hue_windows_mask(hue: np.ndarray, windows: tuple[tuple[int, int], ...]) -> np.ndarray:
    """Builds a binary mask from Hue windows (including wrap-around ranges)."""
    mask = np.zeros(hue.shape, dtype=np.uint8)

    for lo, hi in windows:
        if lo <= hi:
            piece = cv2.inRange(hue, lo, hi)
        else:
            upper = cv2.inRange(hue, lo, 179)
            lower = cv2.inRange(hue, 0, hi)
            piece = cv2.bitwise_or(upper, lower)
        mask = cv2.bitwise_or(mask, piece)

    return mask


def soften_leaf_mask(binary_mask: np.ndarray) -> np.ndarray:
    """Makes mask transitions smooth: cleanup + edge blur.

    First, close small gaps inside tree crowns, then remove isolated noise
    pixels. After that, blur the edges so color changes blend in gradually
    without visible halos.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel, iterations=1)

    alpha = cleaned.astype(np.float32) / 255.0
    alpha = cv2.GaussianBlur(alpha, (21, 21), 0)
    return np.clip(alpha, 0.0, 1.0)


def build_leaf_alpha(image_bgr: np.ndarray, rule_name: str) -> np.ndarray:
    """Builds a soft foliage alpha mask from the selected rule set."""
    if rule_name not in LEAF_RULES:
        raise ValueError("rule_name должен быть 'autumn' или 'summer'")

    rule = LEAF_RULES[rule_name]
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)

    hue_mask = hue_windows_mask(hue, rule.hue_windows)
    sv_mask = ((sat >= rule.sat_min) & (val >= rule.val_min)).astype(np.uint8) * 255
    binary_mask = cv2.bitwise_and(hue_mask, sv_mask)

    return soften_leaf_mask(binary_mask)


def normalize_hue_position(values: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """Normalizes Hue to 0..1 within the specified range."""
    if lo <= hi:
        span = max(hi - lo, 1)
        return (values - lo) / span

    span = (180 - lo) + hi
    span = max(span, 1)
    shifted = values - lo
    shifted[shifted < 0] += 180
    return shifted / span


def remap_leaf_hue(
    hue_channel: np.ndarray,
    alpha: np.ndarray,
    source_windows: tuple[tuple[int, int], ...],
    target_hue_min: int,
    target_hue_max: int,
) -> np.ndarray:
    """Remaps foliage Hue to the target range while preserving relative position.

    For each source window, compute the local hue position (0..1), then map that
    position into the target window. The correction is applied only where the
    foliage mask is confident enough.
    """
    hue = hue_channel.astype(np.float32).copy()
    active = alpha > 0.01
    if not np.any(active):
        return hue_channel

    target_span = float(target_hue_max - target_hue_min)

    for lo, hi in source_windows:
        if lo <= hi:
            inside = active & (hue >= lo) & (hue <= hi)
        else:
            inside = active & ((hue >= lo) | (hue <= hi))

        if not np.any(inside):
            continue

        positions = normalize_hue_position(hue[inside], lo, hi)
        hue[inside] = target_hue_min + positions * target_span

    return np.clip(hue, 0, 179).astype(np.uint8)


def adjust_sv_inside_mask(hsv: np.ndarray, alpha: np.ndarray, sat_scale: float, val_scale: float) -> np.ndarray:
    """Adjusts saturation and value only inside the mask with soft edge falloff."""
    out = hsv.astype(np.float32).copy()
    alpha_3d = alpha[:, :, None]

    sv = out[:, :, 1:3]
    scales = np.array([sat_scale, val_scale], dtype=np.float32)
    sv_scaled = sv * scales[None, None, :]
    out[:, :, 1:3] = sv * (1.0 - alpha_3d) + sv_scaled * alpha_3d

    return np.clip(out, 0, 255).astype(np.uint8)


def alpha_mix(original_bgr: np.ndarray, transformed_bgr: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Blends original and transformed images using the soft mask."""
    alpha_3d = alpha[:, :, None].astype(np.float32)
    merged = original_bgr.astype(np.float32) * (1.0 - alpha_3d)
    merged += transformed_bgr.astype(np.float32) * alpha_3d
    return np.clip(merged, 0, 255).astype(np.uint8)


def convert_season(image_bgr: np.ndarray, target: str) -> np.ndarray:
    """Runs full seasonal transfer for a single image."""
    if target not in SEASON_PLANS:
        raise ValueError("target должен быть 'summer' или 'autumn'")

    plan = SEASON_PLANS[target]
    alpha = build_leaf_alpha(image_bgr, rule_name=plan.source_rule)

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    hsv[:, :, 0] = remap_leaf_hue(
        hsv[:, :, 0],
        alpha,
        source_windows=plan.source_hue_windows,
        target_hue_min=plan.target_hue_min,
        target_hue_max=plan.target_hue_max,
    )
    hsv = adjust_sv_inside_mask(hsv, alpha, sat_scale=plan.sat_scale, val_scale=plan.val_scale)

    recolored = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return alpha_mix(image_bgr, recolored, alpha)


def build_parser() -> argparse.ArgumentParser:
    """Defines CLI parameters for script execution."""
    parser = argparse.ArgumentParser(description="Преобразование осени и лета на фотографиях")
    parser.add_argument("--autumn", default="Photo1.jpg", help="Путь к осеннему исходному кадру")
    parser.add_argument("--summer", default="Photo2.jpg", help="Путь к летнему исходному кадру")
    parser.add_argument("--out-summer", default="Summer.jpg", help="Куда сохранить результат осень->лето")
    parser.add_argument("--out-autumn", default="Autumn.jpg", help="Куда сохранить результат лето->осень")
    return parser


def main() -> None:
    """Entry point: reads inputs, runs both directions, writes outputs."""
    args = build_parser().parse_args()

    autumn_image = read_bgr(args.autumn)
    summer_image = read_bgr(args.summer)

    summer_result = convert_season(autumn_image, target="summer")
    autumn_result = convert_season(summer_image, target="autumn")

    write_bgr(args.out_summer, summer_result)
    write_bgr(args.out_autumn, autumn_result)

    print(f"Сохранено: {args.out_summer}")
    print(f"Сохранено: {args.out_autumn}")


if __name__ == "__main__":
    main()
