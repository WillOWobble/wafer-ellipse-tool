from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, ttk, messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk

from canvas_state import CanvasState
from config_schema import DrawMode
from detector import run_detect
from draw_tools import CanvasRenderer
from io_utils import load_image_pil, save_config_json, load_config_json


class WaferToolApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Wafer Ellipse Tool")
        self.root.geometry("1880x960")

        self.state = CanvasState()

        self.main_renderer: CanvasRenderer | None = None
        self.preview_renderer: CanvasRenderer | None = None

        self.base_image_pil = None
        self.base_image_np_rgb: np.ndarray | None = None
        self.base_image_np_bgr: np.ndarray | None = None

        self.status_var = tk.StringVar(value="ready")
        self.mode_var = tk.StringVar(value="pan")
        self.preview_view_mode_var = tk.StringVar(value="result")

        self.blur_type_var = tk.StringVar(value="gaussian")
        self.blur_ksize_var = tk.IntVar(value=5)
        self.clahe_enable_var = tk.BooleanVar(value=False)
        self.clahe_clip_var = tk.DoubleVar(value=2.0)
        self.clahe_tile_var = tk.IntVar(value=8)
        self.normalize_enable_var = tk.BooleanVar(value=False)

        self.canny_low_var = tk.IntVar(value=50)
        self.canny_high_var = tk.IntVar(value=120)
        self.edge_dilate_var = tk.IntVar(value=0)
        self.edge_erode_var = tk.IntVar(value=0)

        self.radius_tol_var = tk.DoubleVar(value=5.0)
        self.center_tol_var = tk.IntVar(value=30)
        self.min_contour_points_var = tk.IntVar(value=80)
        self.min_arc_length_var = tk.DoubleVar(value=200.0)
        self.min_area_var = tk.DoubleVar(value=1000.0)
        self.max_axis_ratio_var = tk.DoubleVar(value=1.2)
        self.mask_dilate_var = tk.IntVar(value=0)

        self.result_text = None

        self.main_display_pil = None
        self.preview_display_pil = None

        self.main_tk_img = None
        self.preview_tk_img = None
        
        self.main_view_scale = 1.0
        self.main_offset_x = 0
        self.main_offset_y = 0

        self.last_detect_result = None
        self.preview_job = None
        
        self.min_edge_points_var = tk.IntVar(value=120)
        self.fit_band_width_var = tk.IntVar(value=30)
        self.use_robust_partial_fit_var = tk.BooleanVar(value=True)

        self._build_ui()
        self._bind_auto_preview()

    def run(self) -> None:
        self.root.mainloop()

    def _build_ui(self) -> None:
        self.root.rowconfigure(0, weight=1)
        self.root.columnconfigure(0, weight=1)

        main = ttk.Frame(self.root)
        main.grid(row=0, column=0, sticky="nsew")
        main.rowconfigure(0, weight=1)
        main.columnconfigure(0, weight=1)
        main.columnconfigure(1, weight=0)

        left = ttk.Frame(main)
        left.grid(row=0, column=0, sticky="nsew")
        left.rowconfigure(1, weight=1)
        left.columnconfigure(0, weight=1)

        toolbar = ttk.Frame(left)
        toolbar.grid(row=0, column=0, sticky="ew", padx=8, pady=8)

        ttk.Button(toolbar, text="Open Image", command=self.open_image).pack(side="left", padx=4)
        ttk.Button(toolbar, text="Load JSON", command=self.load_json).pack(side="left", padx=4)
        ttk.Button(toolbar, text="Save JSON", command=self.save_json).pack(side="left", padx=4)

        ttk.Separator(toolbar, orient="vertical").pack(side="left", fill="y", padx=8)

        for text, mode in [
            ("Pan", "pan"),
            ("Crop", "crop"),
            ("Wafer Circle", "wafer_circle"),
            ("Mask Rect", "mask_rect"),
            ("Edit", "edit"),
        ]:
            ttk.Radiobutton(
                toolbar,
                text=text,
                value=mode,
                variable=self.mode_var,
                command=self.on_mode_change,
            ).pack(side="left", padx=2)

        ttk.Separator(toolbar, orient="vertical").pack(side="left", fill="y", padx=8)

        ttk.Button(toolbar, text="Clear Crop", command=self.clear_crop).pack(side="left", padx=4)
        ttk.Button(toolbar, text="Clear Circle", command=self.clear_circle).pack(side="left", padx=4)
        ttk.Button(toolbar, text="Undo Mask", command=self.undo_mask).pack(side="left", padx=4)
        ttk.Button(toolbar, text="Clear Masks", command=self.clear_masks).pack(side="left", padx=4)

        canvas_wrap = ttk.Panedwindow(left, orient="horizontal")
        canvas_wrap.grid(row=1, column=0, sticky="nsew")

        main_canvas_frame = ttk.LabelFrame(canvas_wrap, text="Main View")
        preview_canvas_frame = ttk.LabelFrame(canvas_wrap, text="Preview View")

        canvas_wrap.add(main_canvas_frame, weight=10)
        canvas_wrap.add(preview_canvas_frame, weight=1)

        main_canvas_frame.rowconfigure(0, weight=1)
        main_canvas_frame.columnconfigure(0, weight=1)

        preview_canvas_frame.rowconfigure(1, weight=1)
        preview_canvas_frame.columnconfigure(0, weight=1)

        preview_toolbar = ttk.Frame(preview_canvas_frame)
        preview_toolbar.grid(row=0, column=0, sticky="ew", padx=6, pady=6)

        ttk.Label(preview_toolbar, text="Preview").pack(side="left", padx=(0, 8))
        for text, view_mode in [
            ("Result", "result"),
            ("Gray", "gray"),
            ("Mask", "mask"),
            ("Blur", "blur"),
            ("Edge", "edge"),
            ("Contour", "contour"),
            ("Raw", "raw"),
        ]:
            ttk.Radiobutton(
                preview_toolbar,
                text=text,
                value=view_mode,
                variable=self.preview_view_mode_var,
                command=self.refresh_preview_panel,
            ).pack(side="left", padx=2)

        self.main_canvas = tk.Canvas(main_canvas_frame, bg="#1e1e1e", highlightthickness=0)
        self.main_canvas.grid(row=0, column=0, sticky="nsew")

        self.preview_canvas = tk.Canvas(preview_canvas_frame, bg="#1e1e1e", highlightthickness=0)
        self.preview_canvas.grid(row=1, column=0, sticky="nsew")

        self.main_renderer = CanvasRenderer(self.main_canvas, self.state)
        self.preview_renderer = CanvasRenderer(self.preview_canvas, self.state)

        self.main_canvas.bind("<ButtonPress-1>", self.on_left_down)
        self.main_canvas.bind("<B1-Motion>", self.on_left_drag)
        self.main_canvas.bind("<ButtonRelease-1>", self.on_left_up)
        self.main_canvas.bind("<Configure>", self.on_main_canvas_resize)


        right = ttk.Frame(main, width=190)
        right.grid(row=0, column=1, sticky="ns", padx=(0, 8), pady=8)
        right.grid_propagate(False)

        param_card = ttk.LabelFrame(right, text="Params")
        param_card.pack(fill="x", pady=(0, 8))

        self._add_combo(param_card, "Blur Type", self.blur_type_var, ["none", "gaussian", "median"])
        self._add_spin(param_card, "Blur KSize", self.blur_ksize_var, 1, 31)
        self._add_check(param_card, "CLAHE", self.clahe_enable_var)
        self._add_double(param_card, "CLAHE Clip", self.clahe_clip_var, 0.1, 20.0, 0.1)
        self._add_spin(param_card, "CLAHE Tile", self.clahe_tile_var, 1, 64)
        self._add_check(param_card, "Normalize", self.normalize_enable_var)

        self._add_spin(param_card, "Canny Low", self.canny_low_var, 0, 255)
        self._add_spin(param_card, "Canny High", self.canny_high_var, 0, 255)
        self._add_spin(param_card, "Edge Dilate", self.edge_dilate_var, 0, 15)
        self._add_spin(param_card, "Edge Erode", self.edge_erode_var, 0, 15)

        self._add_double(param_card, "Radius Tol %", self.radius_tol_var, 0.0, 50.0, 0.5)
        self._add_spin(param_card, "Center Tol Px", self.center_tol_var, 0, 500)
        self._add_spin(param_card, "Min Cnt Points", self.min_contour_points_var, 5, 10000)
        self._add_double(param_card, "Min Arc Len", self.min_arc_length_var, 0.0, 100000.0, 10.0)
        self._add_double(param_card, "Min Area", self.min_area_var, 0.0, 10000000.0, 100.0)
        self._add_double(param_card, "Max Axis Ratio", self.max_axis_ratio_var, 1.0, 5.0, 0.01)
        self._add_spin(param_card, "Mask Dilate", self.mask_dilate_var, 0, 50)
        
        self._add_spin(param_card, "Min Edge Pts", self.min_edge_points_var, 20, 5000)
        self._add_spin(param_card, "Fit Band", self.fit_band_width_var, 1, 200)
        self._add_check(param_card, "Partial Fit", self.use_robust_partial_fit_var)

        action_card = ttk.LabelFrame(right, text="Actions")
        action_card.pack(fill="x", pady=(0, 8))
        ttk.Button(action_card, text="Apply Params", command=self.apply_params_from_ui).pack(fill="x", padx=8, pady=6)
        ttk.Button(action_card, text="Run Detect", command=self.run_detect_once).pack(fill="x", padx=8, pady=6)
        ttk.Button(action_card, text="Reset Main View", command=self.reset_main_view).pack(fill="x", padx=8, pady=6)

        result_card = ttk.LabelFrame(right, text="Result")
        result_card.pack(fill="both", expand=True)

        self.result_text = tk.Text(result_card, height=24, wrap="word")
        self.result_text.pack(fill="both", expand=True, padx=8, pady=8)
        self.result_text.insert("1.0", "No result")
        self.result_text.config(state="disabled")

        status = ttk.Label(self.root, textvariable=self.status_var, anchor="w")
        status.grid(row=1, column=0, sticky="ew", padx=8, pady=(0, 8))

    def _add_spin(self, parent, text, var, from_, to_):
        row = ttk.Frame(parent)
        row.pack(fill="x", padx=8, pady=4)
        ttk.Label(row, text=text, width=8).pack(side="left")
        w = ttk.Spinbox(row, from_=from_, to=to_, textvariable=var, width=12)
        w.pack(side="right")
        w.bind("<KeyRelease>", self.schedule_auto_preview)
        w.bind("<<Increment>>", self.schedule_auto_preview)
        w.bind("<<Decrement>>", self.schedule_auto_preview)

    def _add_double(self, parent, text, var, from_, to_, inc):
        row = ttk.Frame(parent)
        row.pack(fill="x", padx=8, pady=4)
        ttk.Label(row, text=text, width=14).pack(side="left")
        w = ttk.Spinbox(row, from_=from_, to=to_, increment=inc, textvariable=var, width=12)
        w.pack(side="right")
        w.bind("<KeyRelease>", self.schedule_auto_preview)
        w.bind("<<Increment>>", self.schedule_auto_preview)
        w.bind("<<Decrement>>", self.schedule_auto_preview)

    def _add_combo(self, parent, text, var, values):
        row = ttk.Frame(parent)
        row.pack(fill="x", padx=8, pady=4)
        ttk.Label(row, text=text, width=14).pack(side="left")
        w = ttk.Combobox(row, textvariable=var, values=values, state="readonly", width=10)
        w.pack(side="right")
        w.bind("<<ComboboxSelected>>", self.schedule_auto_preview)

    def _add_check(self, parent, text, var):
        row = ttk.Frame(parent)
        row.pack(fill="x", padx=8, pady=4)
        ttk.Label(row, text=text, width=14).pack(side="left")
        ttk.Checkbutton(row, variable=var, command=self.schedule_auto_preview).pack(side="right")

    def _bind_auto_preview(self) -> None:
        vars_to_watch = [
            self.blur_type_var,
            self.blur_ksize_var,
            self.clahe_enable_var,
            self.clahe_clip_var,
            self.clahe_tile_var,
            self.normalize_enable_var,
            self.canny_low_var,
            self.canny_high_var,
            self.edge_dilate_var,
            self.edge_erode_var,
            self.radius_tol_var,
            self.center_tol_var,
            self.min_contour_points_var,
            self.min_arc_length_var,
            self.min_area_var,
            self.max_axis_ratio_var,
            self.mask_dilate_var,
        ]
        for v in vars_to_watch:
            v.trace_add("write", self._trace_auto_preview)

    def _trace_auto_preview(self, *_args):
        self.schedule_auto_preview()

    def schedule_auto_preview(self, _event=None) -> None:
        if self.preview_job is not None:
            self.root.after_cancel(self.preview_job)
        self.preview_job = self.root.after(180, self.run_detect_once)

    def set_status(self, text: str) -> None:
        self.status_var.set(text)

    def on_mode_change(self) -> None:
        mode: DrawMode = self.mode_var.get()  # type: ignore[assignment]
        self.state.set_mode(mode)
        self.set_status(f"mode: {mode}")
        self.redraw_main()

    def open_image(self) -> None:
        path = filedialog.askopenfilename(
            title="Open Image",
            filetypes=[
                ("Image Files", "*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff"),
                ("All Files", "*.*"),
            ],
        )
        if not path:
            return

        self.state.config.image_path = path
        self.base_image_pil = load_image_pil(path)
        self.base_image_np_rgb = np.array(self.base_image_pil)
        self.base_image_np_bgr = cv2.cvtColor(self.base_image_np_rgb, cv2.COLOR_RGB2BGR)

        self.last_detect_result = None
        self.reset_main_view()
        if self.main_renderer is not None:
            self.main_renderer.set_detect_result(None)
        self.reset_main_view()
        self.refresh_preview_panel()
        self.set_status(f"opened: {path}")
        self.schedule_auto_preview()
        self.reset_main_view()

    def _set_main_canvas_image_from_pil(self, pil_img: Image.Image) -> None:
        self._render_main_image(pil_img)
    
    def _set_preview_canvas_image_from_pil(self, pil_img: Image.Image) -> None:
        max_w = 520
        max_h = 360

        w, h = pil_img.size
        show_w, show_h, _ = self._fit_size(w, h, max_w, max_h)

        resized = pil_img.resize((show_w, show_h), Image.Resampling.BILINEAR)

        self.preview_display_pil = resized
        self.preview_tk_img = ImageTk.PhotoImage(resized)

        self.preview_canvas.config(width=max_w, height=max_h)
        self.preview_canvas.delete("all")

        ox = max(0, (max_w - show_w) // 2)
        oy = max(0, (max_h - show_h) // 2)
        self.preview_canvas.create_image(ox, oy, image=self.preview_tk_img, anchor="nw")

    def reset_main_view(self) -> None:
        if self.base_image_pil is None:
            return
        self._set_main_canvas_image_from_pil(self.base_image_pil)
        if self.main_renderer is not None:
            self.main_renderer.set_detect_result(self.last_detect_result)
        self.redraw_main()

    def redraw_main(self) -> None:
        if self.main_renderer is not None:
            self.main_renderer.redraw_overlays()

    def on_left_down(self, event) -> None:
        if self.base_image_pil is None or self.main_renderer is None:
            return
        ix, iy = self.main_renderer.canvas_to_image(event.x, event.y)
        self.state.begin_drag(ix, iy)
        self.redraw_main()

    def on_left_drag(self, event) -> None:
        if self.base_image_pil is None or not self.state.drag.active or self.main_renderer is None:
            return
        ix, iy = self.main_renderer.canvas_to_image(event.x, event.y)
        self.state.update_drag(ix, iy)
        self.redraw_main()

    def on_left_up(self, event) -> None:
        if self.base_image_pil is None or self.main_renderer is None:
            return
        ix, iy = self.main_renderer.canvas_to_image(event.x, event.y)
        self.state.update_drag(ix, iy)
        self.state.end_drag()
        self.redraw_main()
        self.sync_result_text("annotation updated")
        self.schedule_auto_preview()

    def clear_crop(self) -> None:
        self.state.clear_crop()
        self.redraw_main()
        self.schedule_auto_preview()

    def clear_circle(self) -> None:
        self.state.clear_circle()
        self.redraw_main()
        self.schedule_auto_preview()

    def undo_mask(self) -> None:
        self.state.remove_last_mask()
        self.redraw_main()
        self.schedule_auto_preview()

    def clear_masks(self) -> None:
        self.state.clear_masks()
        self.redraw_main()
        self.schedule_auto_preview()

    def apply_params_from_ui(self) -> None:
        p = self.state.config.params
        p.blur_type = self.blur_type_var.get()
        p.blur_ksize = int(self.blur_ksize_var.get())
        p.clahe_enable = bool(self.clahe_enable_var.get())
        p.clahe_clip = float(self.clahe_clip_var.get())
        p.clahe_tile = int(self.clahe_tile_var.get())
        p.normalize_enable = bool(self.normalize_enable_var.get())

        p.canny_low = int(self.canny_low_var.get())
        p.canny_high = int(self.canny_high_var.get())
        p.edge_dilate_size = int(self.edge_dilate_var.get())
        p.edge_erode_size = int(self.edge_erode_var.get())

        p.radius_tolerance_pct = float(self.radius_tol_var.get())
        p.center_tolerance_px = int(self.center_tol_var.get())
        p.min_contour_points = int(self.min_contour_points_var.get())
        p.min_arc_length = float(self.min_arc_length_var.get())
        p.min_area = float(self.min_area_var.get())
        p.max_axis_ratio = float(self.max_axis_ratio_var.get())
        p.mask_dilate_px = int(self.mask_dilate_var.get())
        p.min_edge_points = int(self.min_edge_points_var.get())
        p.fit_band_width = int(self.fit_band_width_var.get())
        p.use_robust_partial_fit = bool(self.use_robust_partial_fit_var.get())

        self.set_status("params applied")

    def _bgr_to_pil(self, bgr: np.ndarray) -> Image.Image:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)

    def _gray_to_pil(self, gray: np.ndarray) -> Image.Image:
        return Image.fromarray(gray)

    def _select_preview_image(self, detect_result) -> Image.Image:
        mode = self.preview_view_mode_var.get()

        if mode == "gray" and getattr(detect_result, "gray", None) is not None:
            return self._gray_to_pil(detect_result.gray)

        if mode == "mask" and getattr(detect_result, "mask", None) is not None:
            return self._gray_to_pil(detect_result.mask)

        if mode == "blur" and getattr(detect_result, "blur", None) is not None:
            return self._gray_to_pil(detect_result.blur)

        if mode == "edge" and getattr(detect_result, "edge_bgr", None) is not None:
            return self._bgr_to_pil(detect_result.edge_bgr)

        if mode == "contour" and getattr(detect_result, "contour_bgr", None) is not None:
            return self._bgr_to_pil(detect_result.contour_bgr)

        if mode == "raw" or detect_result is None:
            return self.base_image_pil

        if getattr(detect_result, "debug_bgr", None) is not None:
            return self._bgr_to_pil(detect_result.debug_bgr)

        return self.base_image_pil

    def refresh_preview_panel(self) -> None:
        if self.base_image_pil is None:
            return
        pil_img = self._select_preview_image(self.last_detect_result)
        self._set_preview_canvas_image_from_pil(pil_img)

    def run_detect_once(self) -> None:
        self.preview_job = None

        if self.base_image_np_bgr is None:
            return

        self.apply_params_from_ui()
        result = run_detect(self.base_image_np_bgr, self.state.config)
        self.last_detect_result = result

        if self.main_renderer is not None:
            self.main_renderer.set_detect_result(result)

        self.refresh_preview_panel()

        msg = [
            f"found: {result.found}",
            f"message: {result.message}",
            f"center_x: {result.center_x}",
            f"center_y: {result.center_y}",
            f"axis_a: {result.axis_a:.2f}",
            f"axis_b: {result.axis_b:.2f}",
            f"angle_deg: {result.angle_deg:.2f}",
            f"score: {result.score:.4f}",
            "",
            f"crop: {self.state.config.crop_roi}",
            f"wafer_roi: {self.state.config.wafer_roi}",
            f"mask_count: {len(self.state.config.masks)}",
        ]
        self.sync_result_text("\n".join(msg))
        self.set_status("detect done")
        print("view_mode =", self.preview_view_mode_var.get(), "found =", result.found, "debug =", result.debug_bgr is not None)

    def sync_result_text(self, text: str) -> None:
        self.result_text.config(state="normal")
        self.result_text.delete("1.0", "end")
        self.result_text.insert("1.0", text)
        self.result_text.config(state="disabled")

    def save_json(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Save JSON",
            defaultextension=".json",
            filetypes=[("JSON Files", "*.json")],
        )
        if not path:
            return

        self.apply_params_from_ui()
        save_config_json(path, self.state.config)
        self.set_status(f"saved: {path}")

    def load_json(self) -> None:
        path = filedialog.askopenfilename(
            title="Load JSON",
            filetypes=[("JSON Files", "*.json")],
        )
        if not path:
            return

        cfg = load_config_json(path)
        self.state.config = cfg

        if cfg.image_path:
            try:
                self.base_image_pil = load_image_pil(cfg.image_path)
                self.base_image_np_rgb = np.array(self.base_image_pil)
                self.base_image_np_bgr = cv2.cvtColor(self.base_image_np_rgb, cv2.COLOR_RGB2BGR)
                self.reset_main_view()
            except Exception as exc:
                messagebox.showwarning("Warning", f"load image failed: {exc}")

        p = self.state.config.params
        self.blur_type_var.set(p.blur_type)
        self.blur_ksize_var.set(p.blur_ksize)
        self.clahe_enable_var.set(p.clahe_enable)
        self.clahe_clip_var.set(p.clahe_clip)
        self.clahe_tile_var.set(p.clahe_tile)
        self.normalize_enable_var.set(p.normalize_enable)

        self.canny_low_var.set(p.canny_low)
        self.canny_high_var.set(p.canny_high)
        self.edge_dilate_var.set(p.edge_dilate_size)
        self.edge_erode_var.set(p.edge_erode_size)

        self.radius_tol_var.set(p.radius_tolerance_pct)
        self.center_tol_var.set(p.center_tolerance_px)
        self.min_contour_points_var.set(p.min_contour_points)
        self.min_arc_length_var.set(p.min_arc_length)
        self.min_area_var.set(p.min_area)
        self.max_axis_ratio_var.set(p.max_axis_ratio)
        self.mask_dilate_var.set(p.mask_dilate_px)
        self.min_edge_points_var.set(p.min_edge_points)
        self.fit_band_width_var.set(p.fit_band_width)
        self.use_robust_partial_fit_var.set(p.use_robust_partial_fit)

        self.redraw_main()
        if self.main_renderer is not None:
            self.main_renderer.set_detect_result(self.last_detect_result)
        self.refresh_preview_panel()
        self.set_status(f"loaded: {path}")
        self.schedule_auto_preview()
        self.reset_main_view()

    def _fit_size(self, img_w: int, img_h: int, box_w: int, box_h: int) -> tuple[int, int, float]:
        if img_w <= 0 or img_h <= 0:
            return 1, 1, 1.0

        box_w = max(1, int(box_w))
        box_h = max(1, int(box_h))

        scale = min(box_w / img_w, box_h / img_h)
        show_w = max(1, int(round(img_w * scale)))
        show_h = max(1, int(round(img_h * scale)))
        return show_w, show_h, scale


    def _render_main_image(self, pil_img: Image.Image) -> None:
        canvas_w = max(1, self.main_canvas.winfo_width())
        canvas_h = max(1, self.main_canvas.winfo_height())

        img_w, img_h = pil_img.size
        show_w, show_h, scale = self._fit_size(img_w, img_h, canvas_w, canvas_h)

        resized = pil_img.resize((show_w, show_h), Image.Resampling.BILINEAR)

        self.main_display_pil = resized
        self.main_tk_img = ImageTk.PhotoImage(resized)

        self.main_view_scale = scale
        self.main_offset_x = max(0, (canvas_w - show_w) // 2)
        self.main_offset_y = max(0, (canvas_h - show_h) // 2)

        assert self.main_renderer is not None
        self.main_renderer.set_image(
            self.main_tk_img,
            image_w=img_w,
            image_h=img_h,
            view_scale=self.main_view_scale,
            offset_x=self.main_offset_x,
            offset_y=self.main_offset_y,
        )


    def on_main_canvas_resize(self, _event=None) -> None:
        if self.base_image_pil is None:
            return
        self._render_main_image(self.base_image_pil)