"""Load and save CT volumetric data in .tom format."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_HEADER_LENGTH = 512
DATA_DTYPE = np.int8


@dataclass
class TomVolume:
    """In-memory .tom volume (int8 voxels + header bytes)."""

    path: Path | None
    header: bytes
    data: np.ndarray  # shape (z, y, x), int8

    @property
    def size(self) -> tuple[int, int, int]:
        z, y, x = self.data.shape
        return x, y, z

    @property
    def header_length(self) -> int:
        return len(self.header)

    @property
    def file_size(self) -> int:
        return self.header_length + self.data.nbytes

    def layer(self, index: int) -> np.ndarray:
        """Return a single z-slice as (y, x) uint8 array."""
        return np.asarray(self.data[index], dtype=np.uint8)

    @classmethod
    def from_path(cls, path: Path, header_length: int = DEFAULT_HEADER_LENGTH) -> TomVolume:
        raw = path.read_bytes()
        if len(raw) < header_length + 6:
            raise ValueError("File is too small to be a valid .tom volume")

        header = raw[:header_length]
        dims = np.frombuffer(header[:6], dtype="<i2")
        x, y, z = int(dims[0]), int(dims[1]), int(dims[2])
        if min(x, y, z) <= 0:
            raise ValueError(f"Invalid dimensions in header: ({x}, {y}, {z})")

        expected = header_length + x * y * z
        if len(raw) < expected:
            raise ValueError(
                f"File size {len(raw)} is smaller than expected {expected} bytes "
                f"for volume {x}x{y}x{z}"
            )

        voxels = np.frombuffer(raw, dtype=DATA_DTYPE, count=x * y * z, offset=header_length)
        data = voxels.reshape(z, y, x).copy()
        return cls(path=path, header=bytearray(header), data=data)

    def write_header_dimensions(self, dimensions: tuple[int, int, int]) -> None:
        x, y, z = dimensions
        header = bytearray(self.header)
        while len(header) < 6:
            header.append(0)
        header[0] = x & 255
        header[1] = (x >> 8) & 255
        header[2] = y & 255
        header[3] = (y >> 8) & 255
        header[4] = z & 255
        header[5] = (z >> 8) & 255
        self.header = bytes(header)

    def save_cropped(
        self,
        path: Path,
        cropped_layers: list[np.ndarray],
        dimensions: tuple[int, int, int],
    ) -> None:
        """Write header + stacked cropped layers (each y,x int8)."""
        self.write_header_dimensions(dimensions)
        out_x, out_y, out_z = dimensions
        body = np.stack(cropped_layers, axis=0).astype(DATA_DTYPE)
        if body.shape != (out_z, out_y, out_x):
            raise ValueError(f"Cropped data shape {body.shape} != ({out_z}, {out_y}, {out_x})")
        path.write_bytes(self.header + body.tobytes())
