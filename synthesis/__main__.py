"""Export a benchmark split from clean, registered image pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .transforms import (
    generate_smooth_deformation_field,
    synthesize_ir_degradation,
    synthesize_vis_degradation,
    warp_with_flow,
)

# Each pair specifies S_max in pixels and the degradation severity.
PRESETS = {
    "ud": (22.0, 0.8),
    "unaligned": (22.0, 0.0),
    "aligned": (0.0, 0.0),
    "medical": (12.0, 0.6),
    "severe": (32.0, 1.0),
}
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def image_files(directory):
    files = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if len({p.stem.casefold() for p in files}) != len(files):
        raise ValueError(f"Duplicate image stems in {directory}")
    return files


def paired_files(moving, fixed, pairing):
    a, b = image_files(moving), image_files(fixed)
    if not a or len(a) != len(b):
        raise ValueError(f"Expected two nonempty lists of equal length, got {len(a)} and {len(b)}")
    if pairing == "stem":
        by_stem = {p.stem: p for p in b}
        if {p.stem for p in a} != set(by_stem):
            raise ValueError("Image stems differ. Check the files before using --pairing sorted.")
        b = [by_stem[p.stem] for p in a]
    return list(zip(a, b))


def tensor(image, device):
    array = np.array(image, dtype=np.uint8)
    return torch.from_numpy(array)[None, None].float().div(255).to(device)


def gray_image(x):
    # Match the exporter's 8-bit quantization by truncating after scaling.
    return Image.fromarray((x[0, 0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))


def color_image(original, gray):
    if original.mode != "RGB":
        return gray.convert("RGB")
    if original.size != gray.size:
        original = original.resize(gray.size, Image.Resampling.BILINEAR)
    _, cb, cr = original.convert("YCbCr").split()
    return Image.merge("YCbCr", (gray, cb, cr)).convert("RGB")


@torch.no_grad()
def observe(a, b, mode):
    shift, severity = PRESETS[mode]
    h, w = a.shape[-2:]
    if not shift:
        return a, b, a.new_zeros((1, 2, h, w))
    if min(h, w) < 5:
        raise ValueError("Reflection padding requires dimensions of at least 5 pixels.")
    padding = (0, -w % 8, 0, -h % 8)
    if any(padding):
        a, b = [F.pad(x, padding, mode="reflect") for x in (a, b)]
    forward, target = generate_smooth_deformation_field(
        1, *a.shape[-2:], max_shift_px=shift, device=a.device, dtype=a.dtype
    )
    a = warp_with_flow(a, forward)
    if severity:
        # The original paired sampler draws a gate even at probability 1.
        # Consume that draw to preserve all subsequent noise and displacement samples.
        torch.rand((1, 1, 1, 1), device=a.device, dtype=a.dtype)
        a = synthesize_ir_degradation(a, severity)
        b = synthesize_vis_degradation(b, severity)
    return a[..., :h, :w], b[..., :h, :w], target[..., :h, :w]


def export(args):
    pairs = paired_files(args.moving, args.fixed, args.pairing)
    root = args.output
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise ValueError("Please choose a new or empty output directory.")
    for folder in ("ir", "vi", "vi_rgb", "ref_ir", "ref_vi", "gt_flow"):
        (root / folder).mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    shift, severity = PRESETS[args.mode]
    records = []
    for moving, fixed in pairs:
        with Image.open(moving) as im:
            ref_a = im.convert("L")
        with Image.open(fixed) as im:
            ref_b = im.convert("L")
            if ref_b.size != ref_a.size:
                ref_b = ref_b.resize(ref_a.size, Image.Resampling.BILINEAR)
            a, b, flow = observe(tensor(ref_a, args.device), tensor(ref_b, args.device), args.mode)
            obs_b = gray_image(b)
            name = moving.stem + ".png"
            color_image(im, obs_b).save(root / "vi_rgb" / name)

        ref_a.save(root / "ref_ir" / name)
        ref_b.save(root / "ref_vi" / name)
        gray_image(a).save(root / "ir" / name)
        obs_b.save(root / "vi" / name)
        np.save(root / "gt_flow" / (moving.stem + ".npy"), flow[0].cpu().numpy())
        records.append({
            "moving": moving.name, "fixed": fixed.name, "output": name,
        })

    protocol = {
        "mode": args.mode, "max_shift_px": shift, "severity": severity,
        "seed": args.seed, "device": args.device, "torch_version": str(torch.__version__),
        "pairing": args.pairing, "pairs": records,
    }
    (root / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(records)} pairs to {root}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--moving", type=Path, required=True, help="Moving images (IR, CT, PET or SPECT)")
    parser.add_argument("--fixed", type=Path, required=True, help="Reference images (visible or MRI)")
    parser.add_argument("--output", type=Path, required=True, help="New or empty split directory")
    parser.add_argument("--mode", choices=PRESETS, default="ud")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--pairing", choices=("stem", "sorted"), default="stem")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu.")
    try:
        export(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
