# Wafer Ellipse Tool

A lightweight interactive tool for tuning computer vision parameters and validating wafer detection.

This tool allows you to:
- Define ROI (region of interest)
- Draw wafer reference circle
- Add mask regions for occlusions
- Tune CV parameters in real-time
- Fit ellipse from partial edges (supports occlusion)
- Visualize intermediate processing steps

## Features

- 🔧 Interactive parameter tuning (real-time preview)
- 🟢 Crop ROI selection
- 🟡 Wafer reference circle
- 🔴 Mask drawing for fixed occlusions
- 🔍 Edge-based ellipse fitting
- 🧠 Robust fitting from partial edges (supports ~80% visible wafer)
- 📊 Multi-stage visualization:
  - Gray
  - Mask
  - Blur
  - Edge
  - Contour
  - Result
- 💾 Save / Load configuration (JSON)

## Installation

```bash
pip install -r requirements.txt
```


---

## Usage

```bash
python main.py
```