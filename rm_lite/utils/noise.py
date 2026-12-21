"""Per-channel noise estimates from chunked cubes."""

from __future__ import annotations

import time

import dask.array as da
import numpy as np
from astropy.stats import mad_std
from dask.base import compute
from numpy.typing import NDArray

from rm_lite.utils.logging import logger


def mad_std_on_chan_block(block: NDArray[np.floating]) -> NDArray[np.floating]:
    """MAD std of each channel plane in a (n_chan, ny, nx) block."""
    # One plane at a time rather than one `mad_std(..., axis=1)` over the whole
    # block: `nanmedian` copies its input, so the vectorised form peaked at
    # ~2x the block where this peaks at ~2x a single plane, for the same
    # result and the same wall-clock.
    return np.array([mad_std(plane, ignore_nan=True) for plane in block])


def da_channel_mad(cube: da.Array) -> da.Array:
    """Lazy per-channel MAD std over every pixel of a cube, (n_freq,).

    A median cannot be combined across spatial chunks, so each channel plane must
    be one block, and spatially chunked cubes are gathered first.
    """
    if len(cube.chunks[1]) > 1 or len(cube.chunks[2]) > 1:
        # The rechunk is all-to-all: every input block feeds every output
        # channel plane, so dask pins the whole cube for the duration. There
        # is no bounded way to do this from spatially chunked blocks.
        logger.warning(
            "Estimating per-channel noise from a spatially chunked cube forces "
            f"a gather of the whole {cube.nbytes / 1024**3:.2g} GiB cube into one "
            "task. Read the cube in whole image planes (or use "
            "`rmsynth_3d_from_fits`, which does) to keep this bounded."
        )
        cube = cube.rechunk({1: -1, 2: -1})
    return da.map_blocks(
        mad_std_on_chan_block,
        cube,
        dtype=np.float64,
        drop_axis=(1, 2),  # each block collapses to one scalar per channel
        chunks=(cube.chunks[0],),
    )


def estimate_single_stokes_channel_noise(stokes_i: da.Array) -> NDArray[np.floating]:
    """Robust per-channel noise of one cube, as `estimate_channel_noise_mad`.

    Useful as `rmsynth_3d`'s `stokes_i_error` when there is no Stokes I error cube.

    Args:
        stokes_i (da.Array): Stokes I, (n_freq, ny, nx), chunked in frequency.

    Returns:
        NDArray[np.floating]: Noise per channel, (n_freq,), computed.
    """
    tick = time.time()
    (noise,) = compute(da_channel_mad(stokes_i))
    tock = time.time()
    logger.info(f"Per-channel noise estimation completed in {tock - tick:.3g} seconds.")
    return np.asarray(noise)


def estimate_channel_noise_mad(
    stokes_q: da.Array,
    stokes_u: da.Array,
) -> NDArray[np.floating]:
    """Robust per-channel noise from Stokes Q/U cubes.

    `astropy.stats.mad_std` over each channel plane, Q and U combined as
    `compute_rmsynth_params` does. Pass cubes chunked in frequency: spatially
    chunked ones are gathered into one task, with a warning. `1 / noise**2` is a
    weight array for `rmsynth_3d`.

    Args:
        stokes_q (da.Array): Stokes Q, (n_freq, ny, nx), chunked in frequency.
        stokes_u (da.Array): Stokes U, shaped like `stokes_q`.

    Returns:
        NDArray[np.floating]: Noise per channel, (n_freq,), computed.
    """
    if stokes_q.shape != stokes_u.shape:
        msg = f"Stokes Q and U must have the same shape. Got {stokes_q.shape} and {stokes_u.shape}."
        raise ValueError(msg)

    tick = time.time()
    # One compute so the Q and U reductions share scheduling.
    q_noise, u_noise = compute(da_channel_mad(stokes_q), da_channel_mad(stokes_u))
    tock = time.time()
    logger.info(f"Per-channel noise estimation completed in {tock - tick:.3g} seconds.")
    noise: NDArray[np.floating] = np.abs(q_noise + u_noise) / 2.0
    return noise
