# Synthetic image pairs

Start with two directories of **clean, aligned** images. Run from the repository root with PyTorch, NumPy and Pillow (9.1 or later).

```bash
python -m synthesis --moving data/ir --fixed data/vi --output runs/msrs --mode ud --seed 42
```

The moving input is infrared for infrared–visible pairs and CT, PET or SPECT for medical pairs. The fixed input is visible or MRI, respectively. Generate each split separately and use a new or empty output directory.

| Mode | Shift scale (px) | Severity | Geometry |
| --- | ---: | ---: | --- |
| `ud` | 22 | 0.8 | Affine and elastic |
| `unaligned` | 22 | 0 | Affine and elastic |
| `medical` | 12 | 0.6 | Affine and elastic |
| `severe` | 32 | 1.0 | Affine and elastic |
| `aligned` | 0 | 0 | Identity |

Only the moving image is warped. The scale controls the sampling distribution, so individual displacements can exceed it. The three degraded modes add stripes, noise and optional blur to the moving image. The fixed image receives a gamma transform, signal-dependent noise and local defocus. Medical pairs use the same synthetic perturbations at lower severity.

## Outputs

- `ir/`, `vi/` contain the observed moving and fixed images as 8-bit grayscale PNGs.
- `ref_ir/`, `ref_vi/` contain the corresponding clean references.
- `vi_rgb/` carries the observed fixed luminance and the original fixed chrominance for RGB inputs.
- `gt_flow/` stores one float32 NumPy array of shape `(2, H, W)` per pair. At fixed pixel `(x, y)`, sample the moving image at `(x + dx, y + dy)`, using channels 0 and 1 respectively. Use bilinear interpolation with border extension and `align_corners=True`.
- `protocol.json` records the synthesis settings and the list of paired filenames.

## Reproducibility

Inputs are matched by filename stem and processed in lexicographic moving-file order. For datasets with different names in each directory, verify correspondence and use `--pairing sorted` to pair the independently sorted lists by index. Each pair uses the moving image size. Fixed images are resized bilinearly if needed. The exporter pads the bottom and right by reflection to multiples of eight during synthesis and crops back before saving.

Each run seeds the random stream once. Keep the complete split, ordering, image sizes, PyTorch version and device consistent for repeat runs. The default device is CUDA when available, otherwise CPU. Select explicitly with `--device cuda` or `--device cpu`. CPU and CUDA generate different random sequences for a given seed. The separate thin-plate spline example is outside these presets.

The severe stress test uses floating-point observations before PNG quantization. Use `observe` from `synthesis.__main__` with two `(1, 1, H, W)` float32 tensors in `[0, 1]` and mode `"severe"` to retain those intensities.
