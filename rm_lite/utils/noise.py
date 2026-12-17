"""Per-channel noise estimates from chunked cubes."""

from __future__ import annotations

import time

import dask.array as da
import numpy as np
from astropy.stats import mad_std
from dask.base import compute
from numpy.typing import NDArray

from rm_lite.utils.logging import logger


def mad_std_on_chan_block(block: NDArray[np.float64]) -> NDArray[np.float64]:
    """MAD std of each channel plane in a (n_chan, ny, nx) block."""
    # One plane at a time rather than one `mad_std(..., axis=1)` over the whole
    # block: `nanmedian` copies its input, so the vectorised form peaked at
    # ~2x the block where this peaks at ~2x a single plane, for the same
    # result and the same wall-clock.
    return np.array([mad_std(plane, ignore_nan=True) for plane in block])


def da_channel_mad(cube: da.Array) -> da.Array:
    """Lazy per-channel MAD std over every spatial pixel of a cube.

    Returns one value per channel, shape (n_freq,). Needs every pixel of a
    channel in one block (a robust median can't be combined incrementally
    across separate spatial chunks), so a spatially chunked cube has to be
    gathered first. Not computed, so several cubes can be reduced in one
    `compute` call.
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


def estimate_single_stokes_channel_noise(stokes_i: da.Array) -> NDArray[np.float64]:
    """Robust per-channel noise from a single Stokes I cube.

    Same MAD-based per-channel estimator as `estimate_channel_noise_mad`, but
    for one cube (no Q/U combination). Useful as the `stokes_i_error` fed to
    `rm_lite.tools_3d.rmsynth.rmsynth_3d`'s per-pixel Stokes I fit when the I
    cube carries no separate error cube.

    Args:
        stokes_i (da.Array): Stokes I dask array, shape (n_freq, ny, nx),
            chunked along frequency, see `estimate_channel_noise_mad`.

    Returns:
        NDArray[np.float64]: Per-channel noise estimate, shape (n_freq,). A
        plain numpy array, not lazy.
    """
    tick = time.time()
    (noise,) = compute(da_channel_mad(stokes_i))
    tock = time.time()
    logger.info(f"Per-channel noise estimation completed in {tock - tick:.3g} seconds.")
    return np.asarray(noise)


def estimate_channel_noise_mad(
    stokes_q: da.Array,
    stokes_u: da.Array,
) -> NDArray[np.float64]:
    """Robust per-channel noise from Stokes Q/U cubes, for auto-masking/thresholding.

    Computes `astropy.stats.mad_std` over every spatial pixel in each channel
    plane, then combines the Q and U estimates the same way
    `rm_lite.utils.synthesis.compute_rmsynth_params` combines a per-channel
    complex error into `real_qu_error` (`abs(real + imag) / 2`).

    Needs each channel's full spatial plane in one block: a robust statistic
    like the median can't be combined incrementally across separate spatial
    chunks the way a sum or mean can. Pass cubes chunked along frequency, not
    spatially chunked ones as used for RM-synth/CLEAN: gathering those costs
    one whole cube in a single task, and is warned about rather than done
    silently.

    The per-channel noise this returns can be turned into a weight array
    (`weight_arr = 1 / noise**2`) for `rm_lite.tools_3d.rmsynth.rmsynth_3d`,
    and from there `rm_lite.utils.synthesis.compute_theoretical_noise` gives
    the FDF-domain noise used to set `rm_lite.tools_3d.rmclean.run_rmclean`'s
    `mask`/`threshold` (mirroring the 1D `run_rmclean_from_synth` auto-mask/
    auto-threshold convention).

    Args:
        stokes_q (da.Array): Stokes Q dask array, shape (n_freq, ny, nx),
            chunked along frequency.
        stokes_u (da.Array): Stokes U dask array, same shape as `stokes_q`.

    Returns:
        NDArray[np.float64]: Per-channel noise estimate, shape (n_freq,). A
        plain numpy array, not lazy; computed once, explicitly, here.
    """
    if stokes_q.shape != stokes_u.shape:
        msg = f"Stokes Q and U must have the same shape. Got {stokes_q.shape} and {stokes_u.shape}."
        raise ValueError(msg)

    tick = time.time()
    # One compute so the Q and U reductions share scheduling.
    q_noise, u_noise = compute(da_channel_mad(stokes_q), da_channel_mad(stokes_u))
    tock = time.time()
    logger.info(f"Per-channel noise estimation completed in {tock - tick:.3g} seconds.")
    noise: NDArray[np.float64] = np.abs(q_noise + u_noise) / 2.0
    return noise
