# SegFormer-Based Semantic Segmentation for Automated Walkability and Safety Assessment of Urban Environments

A tiny but mighty urban-vision project that blends semantic segmentation + instance segmentation to score how walkable and safe a street scene feels. Built for practical city planning with scalable computer vision workflows.

---

## Project Overview

Traditional in-person urban safety and walkability audits are expensive, subjective, and hard to scale. This project provides an end-to-end hybrid framework that computes quantitative walkability and safety scores directly from street-level imagery.

The system combines:
- **SegFormer** for high-fidelity **semantic segmentation** of static infrastructure (sidewalks, roads, barriers, greenery)
- **YOLOv8-seg** for **instance segmentation** of dynamic actors (vehicles, pedestrians, cyclists)

A custom Python analysis engine fuses both outputs to estimate:
- sidewalk quality (presence, continuity, width)
- dynamic risk (traffic density, vulnerable users in road space, crosswalk obstruction)

The result is a scalable, objective, and cost-effective tool for identifying urban infrastructure gaps and real-world safety risks.

---

## Why This Is Useful (and a little cute)

Think of the framework as two teammates:
- **SegFormer** draws the city map ("where things are")
- **YOLOv8-seg** tracks city actors ("who is doing what")

Then the analyzer turns that into planner-friendly numbers and flags.

---

## Core Pipeline

1. **Data preprocessing**
- Convert RGB masks to single-channel class-index masks for fast training and lower memory.
- Apply augmentation (flip, brightness/contrast jitter, Gaussian noise).

2. **Static scene understanding (SegFormer)**
- Fine-tune `segformer-b0` for Mapillary Vistas classes.
- Produce dense semantic masks for sidewalks, roads, barriers, etc.

3. **Dynamic actor understanding (YOLOv8-seg)**
- Detect and segment safety-critical instances (vehicle, vulnerable users, pedestrian zones, traffic controls, barriers, road).

4. **Fused scoring engine**
- Merge semantic + instance outputs.
- Compute walkability and safety scores.
- Emit actionable risk/infrastructure flags.

---

## Scoring Formulas

### Walkability Score

`S_walk = (0.25 * M_area) + (0.25 * M_width) + (0.30 * M_continuity) + (0.20 * M_obstacle)`

Where metrics represent sidewalk area, width quality, path continuity, and obstacle burden.

### Safety Score

`S_safety = (0.30 * M_barrier) + (0.30 * M_separation) + (0.20 * M_crosswalk) + (0.20 * M_open)`

Where metrics represent protective barriers, pedestrian-traffic separation, crosswalk availability, and open-space conditions.

---

## Actionable Flags (Examples)

- `NARROW_PATH_DETECTED`
- `PEDESTRIAN_IN_ROAD`
- `CROSSWALK_BLOCKED`
- `LOW_SIDEWALK_CONTINUITY`
- `INSUFFICIENT_BARRIER_PROTECTION`

These flags make outputs interpretable for urban planners and policy teams.

---

## Project Structure

```text
IVP_Project/
|-- trainingyolo.py
|-- SegFormerModel/
|   |-- config.json
|   `-- preprocessor_config.json
`-- README.md
```

---

## Quick Start

1. Create and activate a Python environment.
2. Install required dependencies for training and inference (PyTorch, Transformers, Ultralytics, Albumentations, NumPy, SciPy, etc.).
3. Train or load the SegFormer and YOLOv8-seg models.
4. Run inference and pass outputs to the scoring engine.

You can extend this section with exact command-line instructions after your training and inference scripts are finalized.

---

## Output Snapshot (Template)

- **Segmentation quality** summary using metrics like mIoU and pixel accuracy
- **Qualitative masks** for sidewalk/road/barrier delineation
- **Fused analysis** examples showing walkability + safety scores
- **Generated flags** for intervention-ready diagnostics

---

## Summary

This hybrid SegFormer + YOLOv8-seg framework moves urban assessment from manual audits toward scalable, objective, and context-aware analysis. It supports evidence-based planning by combining:
- static infrastructure quality
- dynamic behavioral risk

In short: better street intelligence for safer, more walkable cities.

---

## License

Add your preferred license here (for example: MIT, Apache-2.0, or institution-specific terms).

---

Made with care for human-friendly streets. (^-^)
