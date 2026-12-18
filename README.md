# CSRFlow: A Unified Flow Model for Coupled Registration and Restoration in Multimodal Image Fusion

![CSRFlow framework showing the interaction between registration and restoration before fusion](assets/csrflow.png)

CSRFlow refines alignment and restores both source images in alternating steps. Recovered structures help correct the next displacement estimate, and matching confidence guides the transfer of detail between images.

## Data synthesis

This release contains the [data synthesis code](synthesis/) for generating misaligned and degraded image pairs from clean, aligned inputs.

Place the infrared and visible images in `data/ir/` and `data/vi/` with matching filenames, such as `0001.png` in both directories. From the repository root, run

```bash
python -m pip install -r requirements.txt
python -m synthesis --moving data/ir --fixed data/vi --output runs/msrs --mode ud --seed 42
```

The command writes the perturbed images, clean references, ground-truth displacement fields and generation settings to `runs/msrs/`. Choose a new or empty output directory for each run.

See the [synthesis guide](synthesis/README.md) for medical image pairs, all five presets and the displacement field convention.
