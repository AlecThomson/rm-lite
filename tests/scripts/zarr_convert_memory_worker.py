"""Measures a `convert_to_zarr` conversion's peak against its `target_chunk_mb`.

Sizes the store the way `rmsynth_3d_from_fits` does, so the number is the one a
real run pays.

Prints the `tracemalloc` peak in kB. RSS is no good here: glibc keeps freed
buffers, so it climbs with the number of chunks.
"""

from __future__ import annotations

import logging
import sys
import tempfile
import tracemalloc
from pathlib import Path

import dask
import numpy as np

from rm_lite.tools_3d.rmsynth import _convert_cubes_to_zarr, fdf_spatial_chunk

logging.disable(logging.CRITICAL)


def main() -> None:
    fits_file = Path(sys.argv[1])
    target_chunk_mb = float(sys.argv[2])
    n_freq, ny, nx = (int(arg) for arg in sys.argv[3:6])

    # Synchronous, so the peak is one write task rather than however many a
    # threaded scheduler happened to overlap.
    dask.config.set(scheduler="synchronous")

    budget = fdf_spatial_chunk(
        2 * n_freq, np.dtype(np.complex64), target_chunk_mb, ny, nx
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        # The store is written beside its cube
        cube = Path(tmpdir) / "cube.fits"
        cube.symlink_to(fits_file)
        tracemalloc.start()
        _convert_cubes_to_zarr({"q": cube}, budget, target_chunk_mb)
        peak_bytes = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()

    print(peak_bytes // 1024)


if __name__ == "__main__":
    main()
