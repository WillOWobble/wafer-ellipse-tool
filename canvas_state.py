from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from config_schema import AppConfig, RectRoi, CircleRoi, MaskRect, DrawMode


@dataclass
class DragInfo:
    start_x: int = 0
    start_y: int = 0
    last_x: int = 0
    last_y: int = 0
    active: bool = False


class CanvasState:
    def __init__(self) -> None:
        self.config = AppConfig()
        self.draw_mode: DrawMode = "pan"
        self.drag = DragInfo()
        self.temp_crop: Optional[RectRoi] = None
        self.temp_circle: Optional[CircleRoi] = None
        self.temp_mask: Optional[MaskRect] = None

    def set_mode(self, mode: DrawMode) -> None:
        self.draw_mode = mode
        self.clear_temp()

    def clear_temp(self) -> None:
        self.temp_crop = None
        self.temp_circle = None
        self.temp_mask = None
        self.drag.active = False

    def begin_drag(self, x: int, y: int) -> None:
        self.drag.start_x = x
        self.drag.start_y = y
        self.drag.last_x = x
        self.drag.last_y = y
        self.drag.active = True

    def update_drag(self, x: int, y: int) -> None:
        self.drag.last_x = x
        self.drag.last_y = y

        if self.draw_mode == "crop":
            self.temp_crop = RectRoi(
                x=self.drag.start_x,
                y=self.drag.start_y,
                w=x - self.drag.start_x,
                h=y - self.drag.start_y,
            )
        elif self.draw_mode == "mask_rect":
            self.temp_mask = MaskRect(
                x=self.drag.start_x,
                y=self.drag.start_y,
                w=x - self.drag.start_x,
                h=y - self.drag.start_y,
                enabled=True,
            )
        elif self.draw_mode == "wafer_circle":
            dx = x - self.drag.start_x
            dy = y - self.drag.start_y
            r = int((dx * dx + dy * dy) ** 0.5)
            self.temp_circle = CircleRoi(
                cx=self.drag.start_x,
                cy=self.drag.start_y,
                r=r,
            )

    def end_drag(self) -> None:
        if not self.drag.active:
            return

        if self.draw_mode == "crop" and self.temp_crop and self.temp_crop.is_valid():
            self.config.crop_roi = self.temp_crop.normalized()

        elif self.draw_mode == "mask_rect" and self.temp_mask and self.temp_mask.is_valid():
            self.config.masks.append(self.temp_mask.normalized())

        elif self.draw_mode == "wafer_circle" and self.temp_circle and self.temp_circle.is_valid():
            self.config.wafer_roi = self.temp_circle

        self.clear_temp()

    def clear_masks(self) -> None:
        self.config.masks.clear()

    def remove_last_mask(self) -> None:
        if self.config.masks:
            self.config.masks.pop()

    def clear_crop(self) -> None:
        self.config.crop_roi = RectRoi()

    def clear_circle(self) -> None:
        self.config.wafer_roi = CircleRoi()