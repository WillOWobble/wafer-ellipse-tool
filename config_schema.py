from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Literal


DrawMode = Literal[
    "pan",
    "crop",
    "wafer_circle",
    "mask_rect",
    "edit",
]


@dataclass
class RectRoi:
    x: int = 0
    y: int = 0
    w: int = 0
    h: int = 0

    def normalized(self) -> "RectRoi":
        x1 = self.x
        y1 = self.y
        x2 = self.x + self.w
        y2 = self.y + self.h
        left = min(x1, x2)
        top = min(y1, y2)
        right = max(x1, x2)
        bottom = max(y1, y2)
        return RectRoi(left, top, right - left, bottom - top)

    def is_valid(self) -> bool:
        n = self.normalized()
        return n.w > 0 and n.h > 0


@dataclass
class CircleRoi:
    cx: int = 0
    cy: int = 0
    r: int = 0

    def is_valid(self) -> bool:
        return self.r > 0


@dataclass
class MaskRect:
    x: int
    y: int
    w: int
    h: int
    enabled: bool = True

    def normalized(self) -> "MaskRect":
        x1 = self.x
        y1 = self.y
        x2 = self.x + self.w
        y2 = self.y + self.h
        left = min(x1, x2)
        top = min(y1, y2)
        right = max(x1, x2)
        bottom = max(y1, y2)
        return MaskRect(left, top, right - left, bottom - top, self.enabled)

    def is_valid(self) -> bool:
        n = self.normalized()
        return n.w > 0 and n.h > 0


@dataclass
class DetectParams:
    blur_type: str = "gaussian"
    blur_ksize: int = 5
    clahe_enable: bool = False
    clahe_clip: float = 2.0
    clahe_tile: int = 8
    normalize_enable: bool = False

    canny_low: int = 50
    canny_high: int = 120
    edge_dilate_size: int = 0
    edge_erode_size: int = 0

    radius_tolerance_pct: float = 5.0
    center_tolerance_px: int = 30
    min_contour_points: int = 80
    min_arc_length: float = 200.0
    min_area: float = 1000.0
    max_axis_ratio: float = 1.2

    min_edge_points: int = 120
    fit_band_width: int = 30
    use_robust_partial_fit: bool = True

    mask_dilate_px: int = 0


@dataclass
class AppConfig:
    image_path: str = ""
    crop_roi: RectRoi = field(default_factory=RectRoi)
    wafer_roi: CircleRoi = field(default_factory=CircleRoi)
    masks: list[MaskRect] = field(default_factory=list)
    params: DetectParams = field(default_factory=DetectParams)
    

    def to_dict(self) -> dict:
        return asdict(self)