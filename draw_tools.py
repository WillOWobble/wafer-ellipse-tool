from __future__ import annotations

import math
import tkinter as tk

from canvas_state import CanvasState
from config_schema import RectRoi, CircleRoi, MaskRect


class CanvasRenderer:
    def __init__(self, canvas: tk.Canvas, state: CanvasState) -> None:
        self.canvas = canvas
        self.state = state

        self.tk_image = None
        self.image_id: int | None = None

        self.image_w = 1
        self.image_h = 1

        self.view_scale = 1.0
        self.offset_x = 0
        self.offset_y = 0

        self.detect_result = None

    def set_detect_result(self, detect_result) -> None:
        self.detect_result = detect_result
        self.redraw_overlays()

    def set_image(self, tk_image, image_w: int, image_h: int, view_scale: float, offset_x: int, offset_y: int) -> None:
        self.tk_image = tk_image
        self.image_w = max(1, int(image_w))
        self.image_h = max(1, int(image_h))
        self.view_scale = float(view_scale)
        self.offset_x = int(offset_x)
        self.offset_y = int(offset_y)

        self.canvas.delete("all")
        self.image_id = self.canvas.create_image(
            self.offset_x,
            self.offset_y,
            image=self.tk_image,
            anchor="nw",
        )
        self.redraw_overlays()

    def redraw_overlays(self) -> None:
        self.canvas.delete("overlay")

        crop = self.state.config.crop_roi
        if crop.is_valid():
            self._draw_rect(crop, outline="#00ff00", width=2, dash=(6, 4))

        circle = self.state.config.wafer_roi
        if circle.is_valid():
            self._draw_circle(circle, outline="#ffff00", width=2)

        for idx, mask in enumerate(self.state.config.masks):
            color = "#ff4d4f" if mask.enabled else "#888888"
            self._draw_rect(mask, outline=color, width=2)
            n = mask.normalized()
            x1, y1 = self.image_to_canvas(n.x, n.y)
            self.canvas.create_text(
                x1 + 4,
                y1 + 4,
                text=f"M{idx + 1}",
                fill=color,
                anchor="nw",
                tag="overlay",
            )

        if self.state.temp_crop and self.state.temp_crop.is_valid():
            self._draw_rect(self.state.temp_crop, outline="#00ffaa", width=2, dash=(4, 2))

        if self.state.temp_mask and self.state.temp_mask.is_valid():
            self._draw_rect(self.state.temp_mask, outline="#ff8800", width=2, dash=(4, 2))

        if self.state.temp_circle and self.state.temp_circle.is_valid():
            self._draw_circle(self.state.temp_circle, outline="#00ccff", width=2)

        self._draw_detect_result()

    def _draw_detect_result(self) -> None:
        r = self.detect_result
        if r is None or not getattr(r, "found", False):
            return

        cx = float(r.center_x)
        cy = float(r.center_y)
        a = float(r.axis_a)
        b = float(r.axis_b)
        angle_deg = float(r.angle_deg)

        pts = []
        theta = math.radians(angle_deg)
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)

        for deg in range(0, 360, 4):
            t = math.radians(deg)
            ex = a * math.cos(t)
            ey = b * math.sin(t)

            rx = ex * cos_t - ey * sin_t
            ry = ex * sin_t + ey * cos_t

            px = cx + rx
            py = cy + ry
            cpx, cpy = self.image_to_canvas(px, py)
            pts.extend([cpx, cpy])

        if len(pts) >= 4:
            self.canvas.create_line(
                *pts,
                smooth=True,
                splinesteps=12,
                fill="#ff3333",
                width=2,
                tag="overlay",
            )
            x1, y1 = self.image_to_canvas(cx, cy)
            self.canvas.create_oval(
                x1 - 3, y1 - 3, x1 + 3, y1 + 3,
                fill="#00ffff",
                outline="#00ffff",
                tag="overlay",
            )

    def image_to_canvas(self, x: float, y: float) -> tuple[int, int]:
        cx = int(round(x * self.view_scale + self.offset_x))
        cy = int(round(y * self.view_scale + self.offset_y))
        return cx, cy

    def canvas_to_image(self, x: float, y: float) -> tuple[int, int]:
        ix = int(round((x - self.offset_x) / self.view_scale))
        iy = int(round((y - self.offset_y) / self.view_scale))
        ix = max(0, min(self.image_w - 1, ix))
        iy = max(0, min(self.image_h - 1, iy))
        return ix, iy

    def _draw_rect(self, rect: RectRoi | MaskRect, outline: str, width: int, dash=None) -> None:
        n = rect.normalized()
        x1, y1 = self.image_to_canvas(n.x, n.y)
        x2, y2 = self.image_to_canvas(n.x + n.w, n.y + n.h)
        self.canvas.create_rectangle(
            x1,
            y1,
            x2,
            y2,
            outline=outline,
            width=width,
            dash=dash,
            tag="overlay",
        )

    def _draw_circle(self, circle: CircleRoi, outline: str, width: int) -> None:
        x1, y1 = self.image_to_canvas(circle.cx - circle.r, circle.cy - circle.r)
        x2, y2 = self.image_to_canvas(circle.cx + circle.r, circle.cy + circle.r)

        self.canvas.create_oval(
            x1,
            y1,
            x2,
            y2,
            outline=outline,
            width=width,
            tag="overlay",
        )

        cx, cy = self.image_to_canvas(circle.cx, circle.cy)
        cross = max(4, int(round(8 * self.view_scale)))
        self.canvas.create_line(cx - cross, cy, cx + cross, cy, fill=outline, width=1, tag="overlay")
        self.canvas.create_line(cx, cy - cross, cx, cy + cross, fill=outline, width=1, tag="overlay")