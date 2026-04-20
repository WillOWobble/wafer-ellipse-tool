from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from config_schema import AppConfig, MaskRect


@dataclass
class DetectResult:
    found: bool
    center_x: int = 0
    center_y: int = 0
    axis_a: float = 0.0
    axis_b: float = 0.0
    angle_deg: float = 0.0

    gray: np.ndarray | None = None
    mask: np.ndarray | None = None
    blur: np.ndarray | None = None

    debug_bgr: np.ndarray | None = None
    edge_bgr: np.ndarray | None = None
    contour_bgr: np.ndarray | None = None

    score: float = 0.0
    message: str = ""


def _apply_mask(
    gray: np.ndarray,
    masks: list[MaskRect],
    offset_x: int,
    offset_y: int,
    dilate_px: int,
) -> tuple[np.ndarray, np.ndarray]:
    keep = np.ones(gray.shape[:2], dtype=np.uint8) * 255

    for m in masks:
        if not m.enabled or not m.is_valid():
            continue

        n = m.normalized()
        x1 = max(0, n.x - offset_x)
        y1 = max(0, n.y - offset_y)
        x2 = min(gray.shape[1], n.x + n.w - offset_x)
        y2 = min(gray.shape[0], n.y + n.h - offset_y)

        if x2 > x1 and y2 > y1:
            keep[y1:y2, x1:x2] = 0

    if dilate_px > 0:
        k = max(1, int(dilate_px))
        kernel = np.ones((k, k), np.uint8)
        keep = cv2.erode(keep, kernel, iterations=1)

    masked = cv2.bitwise_and(gray, gray, mask=keep)
    return masked, keep


def _preprocess(roi_bgr: np.ndarray, config: AppConfig, offset_x: int, offset_y: int):
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

    masked, keep_mask = _apply_mask(
        gray=gray,
        masks=config.masks,
        offset_x=offset_x,
        offset_y=offset_y,
        dilate_px=config.params.mask_dilate_px,
    )

    work = masked.copy()

    if config.params.normalize_enable:
        work = cv2.normalize(work, None, 0, 255, cv2.NORM_MINMAX)

    if config.params.clahe_enable:
        tile = max(1, int(config.params.clahe_tile))
        clahe = cv2.createCLAHE(
            clipLimit=float(config.params.clahe_clip),
            tileGridSize=(tile, tile),
        )
        work = clahe.apply(work)

    blur = work.copy()

    blur_type = config.params.blur_type
    k = max(1, int(config.params.blur_ksize))
    if k % 2 == 0:
        k += 1

    if blur_type == "gaussian":
        blur = cv2.GaussianBlur(work, (k, k), 0)
    elif blur_type == "median":
        blur = cv2.medianBlur(work, k)

    edges = cv2.Canny(blur, int(config.params.canny_low), int(config.params.canny_high))

    if config.params.edge_erode_size > 0:
        k = max(1, int(config.params.edge_erode_size))
        kernel = np.ones((k, k), np.uint8)
        edges = cv2.erode(edges, kernel, iterations=1)

    if config.params.edge_dilate_size > 0:
        k = max(1, int(config.params.edge_dilate_size))
        kernel = np.ones((k, k), np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=1)

    return gray, keep_mask, blur, edges


def _collect_candidate_edge_points(
    edges: np.ndarray,
    ref_cx: float,
    ref_cy: float,
    ref_r: float,
    band_width: float,
) -> np.ndarray:
    ys, xs = np.where(edges > 0)
    if len(xs) == 0:
        return np.empty((0, 1, 2), dtype=np.int32)

    pts = np.stack([xs, ys], axis=1).astype(np.float32)

    dx = pts[:, 0] - ref_cx
    dy = pts[:, 1] - ref_cy
    dist = np.sqrt(dx * dx + dy * dy)

    keep = np.abs(dist - ref_r) <= band_width
    pts = pts[keep]

    if len(pts) == 0:
        return np.empty((0, 1, 2), dtype=np.int32)

    return pts.reshape(-1, 1, 2).astype(np.int32)


def _fit_from_partial_edges(
    edges: np.ndarray,
    ref_cx: float,
    ref_cy: float,
    ref_r: float,
    band_width: float,
    min_edge_points: int,
):
    pts = _collect_candidate_edge_points(edges, ref_cx, ref_cy, ref_r, band_width)

    if len(pts) < max(20, min_edge_points):
        return None, pts

    ellipse = cv2.fitEllipse(pts)
    return ellipse, pts


def _score_ellipse(
    ellipse,
    ref_global_cx: float,
    ref_global_cy: float,
    ref_r: float,
    center_tol: float,
    radius_tol_pct: float,
    max_axis_ratio: float,
    offset_x: int,
    offset_y: int,
):
    (cx, cy), (d1, d2), angle_deg = ellipse

    major = max(float(d1), float(d2))
    minor = min(float(d1), float(d2))

    if minor <= 1.0:
        return None

    axis_ratio = major / minor
    if axis_ratio > max_axis_ratio:
        return None

    gx = cx + offset_x
    gy = cy + offset_y
    a = major / 2.0
    b = minor / 2.0

    center_err = ((gx - ref_global_cx) ** 2 + (gy - ref_global_cy) ** 2) ** 0.5
    if center_err > center_tol:
        return None

    tol = radius_tol_pct / 100.0
    min_axis = ref_r * (1.0 - tol)
    max_axis = ref_r * (1.0 + tol)

    if not (min_axis <= a <= max_axis and min_axis <= b <= max_axis):
        return None

    axis_err = abs(a - ref_r) + abs(b - ref_r)

    score = center_err * 3.0 + axis_err * 2.0 + abs(axis_ratio - 1.0) * 200.0

    return {
        "gx": gx,
        "gy": gy,
        "a": a,
        "b": b,
        "angle_deg": float(angle_deg),
        "score": float(score),
    }


def run_detect(image_bgr: np.ndarray, config: AppConfig) -> DetectResult:
    raw_vis = image_bgr.copy()

    if config.crop_roi.is_valid():
        crop = config.crop_roi.normalized()
        roi_bgr = image_bgr[crop.y:crop.y + crop.h, crop.x:crop.x + crop.w].copy()
        offset_x = crop.x
        offset_y = crop.y
    else:
        roi_bgr = image_bgr.copy()
        offset_x = 0
        offset_y = 0

    gray, keep_mask, blur, edges = _preprocess(roi_bgr, config, offset_x, offset_y)
    edge_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    contour_vis = roi_bgr.copy()

    if config.crop_roi.is_valid():
        crop = config.crop_roi.normalized()
        cv2.rectangle(raw_vis, (crop.x, crop.y), (crop.x + crop.w, crop.y + crop.h), (0, 255, 0), 2)

    ref = config.wafer_roi
    if not ref.is_valid():
        return DetectResult(
            found=False,
            gray=gray,
            mask=keep_mask,
            blur=blur,
            debug_bgr=raw_vis,
            edge_bgr=edge_bgr,
            contour_bgr=contour_vis,
            message="wafer roi not set",
        )

    # 用 ROI 先驗圓，在 crop local 座標系下找點
    local_ref_cx = ref.cx - offset_x
    local_ref_cy = ref.cy - offset_y
    local_ref_r = float(ref.r)

    best = None
    best_pts = None

    # --- 方法 1：先試 partial edge fit ---
    if config.params.use_robust_partial_fit:
        ellipse, pts = _fit_from_partial_edges(
            edges=edges,
            ref_cx=local_ref_cx,
            ref_cy=local_ref_cy,
            ref_r=local_ref_r,
            band_width=float(config.params.fit_band_width),
            min_edge_points=int(config.params.min_edge_points),
        )

        if ellipse is not None:
            scored = _score_ellipse(
                ellipse=ellipse,
                ref_global_cx=float(ref.cx),
                ref_global_cy=float(ref.cy),
                ref_r=float(ref.r),
                center_tol=float(config.params.center_tolerance_px),
                radius_tol_pct=float(config.params.radius_tolerance_pct),
                max_axis_ratio=float(config.params.max_axis_ratio),
                offset_x=offset_x,
                offset_y=offset_y,
            )
            if scored is not None:
                best = scored
                best_pts = pts

    # --- 方法 2：若 partial fit 失敗，再退回 contour fit ---
    if best is None:
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

        best_score = 1e18
        for contour in contours:
            if len(contour) < max(5, int(config.params.min_contour_points)):
                continue

            arc_len = cv2.arcLength(contour, False)
            if arc_len < float(config.params.min_arc_length):
                continue

            ellipse = cv2.fitEllipse(contour)
            scored = _score_ellipse(
                ellipse=ellipse,
                ref_global_cx=float(ref.cx),
                ref_global_cy=float(ref.cy),
                ref_r=float(ref.r),
                center_tol=float(config.params.center_tolerance_px),
                radius_tol_pct=float(config.params.radius_tolerance_pct),
                max_axis_ratio=float(config.params.max_axis_ratio),
                offset_x=offset_x,
                offset_y=offset_y,
            )
            if scored is None:
                continue

            if scored["score"] < best_score:
                best_score = scored["score"]
                best = scored
                best_pts = contour

    if best is None:
        return DetectResult(
            found=False,
            gray=gray,
            mask=keep_mask,
            blur=blur,
            debug_bgr=raw_vis,
            edge_bgr=edge_bgr,
            contour_bgr=contour_vis,
            message="no ellipse found",
        )

    gx = best["gx"]
    gy = best["gy"]
    a = best["a"]
    b = best["b"]
    angle_deg = best["angle_deg"]
    score = best["score"]

    cv2.ellipse(
        raw_vis,
        ((float(gx), float(gy)), (float(a * 2.0), float(b * 2.0)), float(angle_deg)),
        (0, 0, 255),
        2,
    )
    cv2.circle(raw_vis, (int(round(gx)), int(round(gy))), 3, (0, 255, 255), -1)

    if best_pts is not None and len(best_pts) > 0:
        cv2.drawContours(contour_vis, [best_pts.astype(np.int32)], -1, (0, 255, 0), 1)

    cv2.ellipse(
        contour_vis,
        (
            (float(gx - offset_x), float(gy - offset_y)),
            (float(a * 2.0), float(b * 2.0)),
            float(angle_deg),
        ),
        (0, 0, 255),
        2,
    )

    return DetectResult(
        found=True,
        center_x=int(round(gx)),
        center_y=int(round(gy)),
        axis_a=float(a),
        axis_b=float(b),
        angle_deg=float(angle_deg),
        gray=gray,
        mask=keep_mask,
        blur=blur,
        debug_bgr=raw_vis,
        edge_bgr=edge_bgr,
        contour_bgr=contour_vis,
        score=float(score),
        message="ok",
    )