# CTCropper

Desktop tool for cropping and masking arbitrary profiles from CT volumetric data in `.tom` file format.

Python port of [Amanda Ghassaei's CTCropper](https://github.com/amandaghassaei/CTCropper).

## Setup (Miniconda)

```bash
conda create -n ct-cropper python=3.14
conda activate ct-cropper
pip install -r requirements.txt
```

If PyQt6 wheels are not yet available for Python 3.14 on your platform, use `python=3.13` or `3.12` instead.

## Run

```bash
python -m ct_cropper
```

## Usage

1. **Select File** — open a `.tom` volume (int8 voxels; XYZ dimensions in the first 6 header bytes).
2. Scrub **layers** with the slider or spin box.
3. **Add Boundary** — place control points on the current slice; drag handles to shape the mask.
4. Move to another layer and adjust the boundary to create additional **profiles** (interpolated between layers).
5. Set **Z bounds** for the cropped depth range.
6. **Save Cropped .tom As…** — export the masked bounding volume.

Save the current slice as PNG anytime via **Save Current Layer as PNG**.
