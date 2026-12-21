"""RM-synthesis on chunked 3D Stokes Q/U cubes via dask, from arrays or files."""

from __future__ import annotations

import importlib.util
import logging
import math
import time
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, cast, get_args

import astropy.units as u
import dask.array as da
import numpy as np
from astropy.wcs import WCS
from dask.base import compute
from numpy.typing import NDArray

from rm_lite.utils.arrays import (
    broadcast_over_channels,
    complex_dtype,
    divide_quiet,
    error_from_weight_cube,
    real_dtype,
    zero_nonfinite,
)
from rm_lite.utils.fitting import (
    ModelErrorType,
    RobustLoss,
    StokesIFitOptions,
    alpha_from_model_block,
    coefficient_names,
    field_spectral_index,
    fit_stokes_cube,
    ref_flux_from_block,
)
from rm_lite.utils.logging import logger, quiet_logs
from rm_lite.utils.noise import (
    estimate_channel_noise_mad,
    estimate_single_stokes_channel_noise,
)
from rm_lite.utils.synthesis import (
    FDFOptions,
    LamSq0Mode,
    NoiseWeightType,
    RMSynthParams,
    StokesIWeighting,
    TheoreticalNoise,
    WeightType,
    apply_weight_type,
    compute_phi_grid,
    compute_rmsynth_params,
    compute_theoretical_noise,
    derotate_to,
    error_from_weight,
    get_rmsf_nufft,
    lam_sq_0_per_pixel,
    lambda2_to_freq,
    make_double_phi_arr,
    rmsynth_nufft,
    stokes_i_template,
)

if TYPE_CHECKING:
    from astropy.io import fits
    from dafits.chunks import ChunkSpec

DEFAULT_TARGET_CHUNK_MB = 256


class RMSynth3DResults(NamedTuple):
    """Results of chunked 3D RM-synthesis."""

    fdf_dirty_cube: da.Array
    """Dirty FDF cube, lazy dask array of shape (n_phi, ny, nx)."""
    rmsf_arr: NDArray[np.complexfloating]
    """The RMSF every pixel shares, shape (n_phi_double,), built from the
    per-channel weights. A pixel's RMSF depends only on which channels it has
    flagged, and flagging is per-channel rather than per-pixel, so one spectrum
    describes the whole cube. Per-pixel blanking that `weight_arr` does not carry
    is the exception: `per_pixel_rmsf=True` gets the exact cube for that."""
    phi_arr_radm2: NDArray[np.float64]
    """Faraday depth values in rad/m^2."""
    phi_double_arr_radm2: NDArray[np.float64]
    """Double-length Faraday depth values in rad/m^2, for the RMSF."""
    fwhm_rmsf_radm2: float
    """RMSF FWHM, one value for the cube: analytic, or fitted to `rmsf_arr` with
    `do_fit_rmsf`."""
    lambda_sq_arr_m2: NDArray[np.float64]
    """Channel wavelength^2 values in m^2."""
    lam_sq_0_m2: float
    """Reference wavelength^2 in m^2 the FDF is derotated to. With
    `lam_sq_0_m2="per_pixel"` this is the cube-wide value, a common reference to
    move to via `lam_sq_0_map`; the per-pixel references actually used are in
    that map."""
    lam_sq_0_map: da.Array
    """Per-pixel reference wavelength^2, shape (ny, nx), lazy. Constant at
    `lam_sq_0_m2` unless `lam_sq_0_m2="per_pixel"`. Returned in every mode: it is
    what lets an FDF be moved between references afterwards
    (`rm_lite.utils.synthesis.derotate_to`, Brentjens & de Bruyn 2005 eq. 33)."""
    theoretical_noise: TheoreticalNoise
    """Theoretical FDF-domain noise, a lazy per-pixel map: it follows the weights
    each pixel's FDF is really normalised by, so a pixel the band only partly
    covers gets the noise it actually has (see `noise_weights`). Uniform only
    where every pixel shares both its weights and its flagging."""
    stokes_i_model_cube: da.Array | None = None
    """Per-pixel Stokes I model cube, lazy, shape (n_freq, ny, nx). None unless a
    Stokes I cube or model was supplied to `rmsynth_3d`."""
    stokes_i_model_error_cube: da.Array | None = None
    """Per-pixel Stokes I model 1-sigma error cube, shape (n_freq, ny, nx). None
    unless `model_error` is set (computed in the same per-pixel fit pass)."""
    stokes_i_ref_flux_map: da.Array | None = None
    """Stokes I model at the reference frequency (`lambda2_to_freq(lam_sq_0_m2)`),
    shape (ny, nx). This is the factor the fractional FDF was multiplied by to
    reach flux units. A 2D map, like the moment maps. NaN where a pixel was not
    fitted, so nothing divides by a mean of noise. None unless a Stokes I cube or
    model was supplied."""
    stokes_i_alpha_map: da.Array | None = None
    """Stokes I spectral index (d ln I / d ln nu) at the reference frequency,
    shape (ny, nx). A 2D map, like the moment maps. NaN where a pixel was not
    fitted (below the SNR cut). None unless a Stokes I cube or model was
    supplied."""
    stokes_i_alpha_error_map: da.Array | None = None
    """Per-pixel 1-sigma uncertainty on `stokes_i_alpha_map`, shape (ny, nx),
    propagated from the fit covariance as `stokes_i_model_error_cube` is. None
    unless `model_error` is set and a Stokes I cube was fitted (a supplied model
    has no covariance, so no alpha error). NaN where a pixel was not fitted."""
    stokes_i_model_order_map: da.Array | None = None
    """Per-pixel fitted polynomial order of the Stokes I model (`len(popt) - 1`),
    shape (ny, nx). With a negative `fit_order` this is the AIC-chosen order per
    pixel; with a fixed order it is uniform on fitted pixels. NaN where a pixel
    was not fitted (below the SNR cut or an unusable model). None unless a Stokes I
    cube was fitted (a supplied model has no fitted order)."""
    stokes_i_coeff_cube: da.Array | None = None
    """Fitted Stokes I model terms, shape (n_coeff, ny, nx) with
    `n_coeff = abs(fit_order) + 1`, in `popt` order and named plane by plane in
    `stokes_i_coeff_names`. Together with `stokes_i_ref_freq_hz` these are the
    whole model, so it can be evaluated at any frequency without the model cube.
    A pixel the AIC gave fewer terms than `n_coeff` has zeros in the rest, since
    a dropped term contributes nothing (`stokes_i_model_order_map` says how many
    were fitted). NaN where a pixel was not fitted. None unless a Stokes I cube
    was fitted (a supplied model has no terms to report)."""
    stokes_i_coeff_error_cube: da.Array | None = None
    """1-sigma marginal error on each term, `sqrt(diag(pcov))`, shaped like
    `stokes_i_coeff_cube`. Marginal, so it ignores the correlations between
    terms, which are strong; use `model_error` to propagate the model
    itself. None on the same terms as `stokes_i_coeff_cube`."""
    stokes_i_coeff_names: tuple[str, ...] | None = None
    """Name of each plane of `stokes_i_coeff_cube`: ("flux", "alpha", "beta", ...)
    for `fit_function="log"`, ("c0", "c1", ...) for "linear". None on the same
    terms as `stokes_i_coeff_cube`."""
    stokes_i_ref_freq_hz: float | da.Array | None = None
    """Frequency the Stokes I model terms are defined at, in Hz: the FDF's own
    reference frequency, `lambda2_to_freq` of the reference lambda^2, so the flux
    and phase references are the same by construction. A per-pixel map when
    `lam_sq_0_m2="per_pixel"`, and then the terms are each pixel's own -- compare
    alpha across the image by re-evaluating to a common frequency first. With `fit_function="log"`
    the model is `flux * 10**(alpha*log10(nu/nu_ref) + beta*log10(nu/nu_ref)**2
    + ...)`; with "linear" it is `sum(c_i * (nu/nu_ref)**i)`. None unless a Stokes
    I cube or model was supplied."""
    rmsf_cube: da.Array | None = None
    """Per-pixel RMSF cube, lazy, shape (n_phi_double, ny, nx). None unless
    `per_pixel_rmsf=True`, since it is `2 * n_phi_double / n_phi` times the FDF
    cube and holds `rmsf_arr` in every pixel whenever flagging is per-channel.

    RM-CLEAN does not read this: it builds each block's RMSF itself from
    `per_pixel_rmsf`, so asking for both computes the transforms twice."""
    per_pixel_rmsf: PerPixelRMSF | None = None
    """How RM-CLEAN rebuilds the RMSF per block. Set with `rmsf_cube`."""
    stokes_i_weighting: StokesIWeighting | None = None
    """How the weights followed the Stokes I division; None if they did not."""
    stokes_i_weight_alpha: float | None = None
    """Spectral index of the field-wide power law the weights used; None if the
    weights did not follow the Stokes I division."""


def _compute_global_params(
    freq_arr_hz: NDArray[np.float64],
    weight_summary: WeightSummary,
    fdf_options: FDFOptions,
) -> RMSynthParams:
    """Compute phi_arr/lam_sq_0_m2/weight_arr, once for the whole cube.

    `compute_rmsynth_params` is written for a single per-pixel spectrum, but
    its weight-array derivation round-trips exactly from a per-channel error
    spectrum (`weight = 1/error**2`), so a synthetic, fully-finite spectrum
    with `error = 1/sqrt(weight_arr)` reuses it unmodified for a per-channel
    (not per-pixel) weight array shared by every spatial chunk.
    """
    # The globals take the summed channel profile, not the whole array: exact
    # for a weighted mean (the pixel sums factor out) and far cheaper. Per-pixel
    # weights are applied per chunk, in `_weight_arr_for_block`.
    complex_pol_error = error_from_weight(weight_summary.channel_profile)
    complex_pol_arr = np.ones_like(freq_arr_hz, dtype=np.complex128)

    return compute_rmsynth_params(
        freq_arr_hz=freq_arr_hz,
        complex_pol_arr=complex_pol_arr,
        complex_pol_error=complex_pol_error,
        fdf_options=fdf_options,
    )


class NoiseWeights(NamedTuple):
    """What the theoretical FDF noise follows from, in argument order."""

    complex_pol_error: NDArray[np.complexfloating] | da.Array
    """Per-channel Q/U error the natural weights imply, shaped to broadcast
    over the cube."""
    effective_weight: da.Array
    """Per-pixel weights the FDF is really normalised by, shape (n_freq, ny, nx)."""


def noise_weights(
    weight_arr: NDArray[np.float64] | da.Array,
    pol_cube: da.Array,
    rmsynth_params: RMSynthParams,
    fdf_options: FDFOptions,
    noise_weight_arr: NDArray[np.float64] | da.Array | None = None,
) -> NoiseWeights:
    """The error and weights the FDF noise follows from, aligned to `pol_cube`.

    `noise_weight_arr` is the Q/U inverse variance, when the transform weights
    `weight_arr` are something else. Lazy, so nothing is read until the noise is
    asked for.
    """
    aligned = _weight_arr_map_blocks_args(weight_arr, pol_cube)
    noise_source = weight_arr if noise_weight_arr is None else noise_weight_arr
    noise_aligned = _weight_arr_map_blocks_args(noise_source, pol_cube)
    complex_pol_error = error_from_weight(
        noise_aligned[0] if noise_aligned else noise_source
    )
    if np.ndim(complex_pol_error) == 1:
        # Spatial axes too, or it will not broadcast against the weight cube.
        complex_pol_error = broadcast_over_channels(complex_pol_error, pol_cube)
    return NoiseWeights(
        complex_pol_error=complex_pol_error,
        effective_weight=da.map_blocks(
            _effective_weight_on_block,
            pol_cube,
            *aligned,
            dtype=real_dtype(pol_cube.dtype),
            rmsynth_params=rmsynth_params,
            fdf_options=fdf_options,
        ),
    )


def fractional_theoretical_noise(
    weights: NoiseWeights,
    stokes_i_model_cube: da.Array,
    ref_flux_map: da.Array,
) -> TheoreticalNoise:
    """Per-pixel FDF noise once Q/U have been divided by a Stokes I model.

    Scales each channel's error by `ref_flux / model`, as the signal is. Reads
    the model cube, so compute it with the FDF or the fit runs twice.
    """
    scaled_error = weights.complex_pol_error * (
        ref_flux_map[np.newaxis, :, :] / stokes_i_model_cube
    )
    return compute_theoretical_noise(
        complex_pol_error=scaled_error, weight_arr=weights.effective_weight
    )


class WeightSummary(NamedTuple):
    """A weight array reduced to its channel weighting and whether pixels share it."""

    channel_profile: NDArray[np.float64]
    """The cube's aggregate per-channel weights, shape (n_freq,)."""
    pixels_proportional: bool
    """Whether every pixel weights the channels in the same proportions."""


def _summarise_weight(
    weight_arr: NDArray[Any] | da.Array, rtol: float = 1e-8
) -> WeightSummary:
    """The two things the globals need from a weight array, in one pass.

    The channel profile sets the Faraday depth grid and `lam_sq_0_m2`; summing
    over the image is exact for a weighted mean over the cube, since the pixel
    sums factor out.

    Proportionality decides whether one RMSF describes the cube: the RMSF is
    normalised by the weight sum, so pixels whose weights are scalar multiples
    of each other share one exactly. That covers noise varying spatially but not
    with frequency; a per-pixel noise *spectrum* fails it and needs its own RMSF.
    """
    if np.ndim(weight_arr) == 1:
        # Passed through in its own dtype: upcasting a float32 weight here would
        # quietly shift every downstream number for the per-channel path.
        return WeightSummary(np.asarray(weight_arr), True)

    # Blanks are no weight, not poison. A mosaic blanks the top of the band at
    # the field edge; summing that through would make every partially blanked
    # channel NaN, dropping it from `lam_sq_0_m2` altogether.
    weight_arr = zero_nonfinite(weight_arr)
    profile = np.sum(weight_arr, axis=(1, 2))
    pixel_totals = np.sum(weight_arr, axis=0)
    grand_total = np.sum(profile)
    with np.errstate(divide="ignore", invalid="ignore"):
        # What each pixel would hold if every pixel shared the cube's spectrum,
        # rescaled to that pixel's own total.
        expected = profile[:, np.newaxis, np.newaxis] * (pixel_totals / grand_total)
    channel_profile, deviation, scale = compute(
        profile, np.max(np.abs(weight_arr - expected)), np.max(np.abs(weight_arr))
    )
    proportional = bool(np.isfinite(deviation) and deviation <= rtol * scale)
    return WeightSummary(np.asarray(channel_profile), proportional)


def _shared_rmsf(
    rmsynth_params: RMSynthParams,
    fdf_options: FDFOptions,
    nthreads: int,
    log_level: int,
    dtype: np.dtype[np.complexfloating],
) -> tuple[NDArray[np.complexfloating], float]:
    """The single RMSF the whole cube shares, from the per-channel weights, and its FWHM.

    Every pixel whose flagged channels are the cube's flagged channels has this
    RMSF, and for the noise-based `weight_type`s a channel blank across the cube
    already carries a zero weight here. It is one spectrum, so it is computed up
    front rather than lazily per chunk.
    """
    with quiet_logs(log_level):
        rmsf_result = get_rmsf_nufft(
            lambda_sq_arr_m2=rmsynth_params.lambda_sq_arr_m2,
            phi_arr_radm2=rmsynth_params.phi_arr_radm2,
            weight_arr=np.asarray(rmsynth_params.weight_arr).astype(
                real_dtype(dtype), copy=False
            ),
            lam_sq_0_m2=rmsynth_params.lam_sq_0_m2,
            do_fit_rmsf=fdf_options.do_fit_rmsf,
            rmsf_fitting_size=fdf_options.rmsf_fitting_size,
            nthreads=nthreads,
        )
    # RMSFResults.rmsf_cube is annotated NDArray[np.float64] but is complex at
    # runtime (built from a finufft complex output).
    return (
        np.asarray(rmsf_result.rmsf_cube, dtype=dtype),
        float(rmsf_result.fwhm_rmsf_arr),
    )


def target_chunk_mb_for_worker(
    worker_memory_mb: float,
    threads_per_worker: int = 1,
    *,
    per_pixel_rmsf: bool = False,
    debias: bool = False,
) -> float:
    """The `target_chunk_mb` a worker of this size can afford.

    One task peaks at a multiple of the target, and a worker runs one task per
    thread.
    """
    # MB of peak per MB of target, measured by the budget test in
    # tests/test_tools_3d_memory.py and rounded up from 1.9 / 3.0 / 7.8.
    factors = {"base": 2.5, "per_pixel_rmsf": 3.6, "debias": 9.0}
    factor = (
        factors["debias"]
        if debias
        else factors["per_pixel_rmsf"]
        if per_pixel_rmsf
        else factors["base"]
    )
    return worker_memory_mb / (threads_per_worker * factor)


def fdf_spatial_chunk(
    n_phi_double: int,
    fdf_dtype: np.dtype[np.complexfloating],
    target_chunk_mb: float,
    cy: int,
    cx: int,
) -> tuple[int, int]:
    """Spatial chunk keeping one FDF chunk within `target_chunk_mb`.

    Rows are given up first, since a chunk spanning the full image width is one
    contiguous read; the width is split only when a single row is already over
    budget. Never larger than the `(cy, cx)` it is given, so pass the image
    shape to size a read from scratch.
    """
    bytes_per_pixel = n_phi_double * np.dtype(fdf_dtype).itemsize
    pixels_per_chunk = max(1, int(target_chunk_mb * 1024**2) // bytes_per_pixel)
    if pixels_per_chunk < cx:
        return 1, pixels_per_chunk
    return min(cy, max(1, pixels_per_chunk // cx)), cx


def _match_chunks_to_fdf(
    stokes_q: da.Array,
    stokes_u: da.Array,
    n_phi_double: int,
    fdf_dtype: np.dtype[np.complexfloating],
    target_chunk_mb: float,
) -> tuple[da.Array, da.Array]:
    """Resize spatial chunks so an FDF chunk fits `target_chunk_mb`.

    A chunk's output axis is `n_phi_double` long, not `n_freq`, and complex
    rather than real, so an FDF chunk is many times the size of the input chunk
    it came from. Peak memory follows the output, so the chunks are sized
    against the output here rather than against the read.

    Rows go first, since a chunk spanning the full image width is one
    contiguous read. Where a single row of output is already over budget the
    image width is split as well; the read stays full-width either way, as this
    only splits blocks that have already been read.

    Only ever shrinks, so a caller who chunked coarsely on purpose keeps their
    chunks when the FDF is no larger than the input.
    """
    cy, cx = stokes_q.chunksize[1], stokes_q.chunksize[2]
    new_cy, new_cx = fdf_spatial_chunk(n_phi_double, fdf_dtype, target_chunk_mb, cy, cx)
    bytes_per_pixel = n_phi_double * np.dtype(fdf_dtype).itemsize

    if (new_cy, new_cx) == (cy, cx):
        return stokes_q, stokes_u

    width = "" if new_cx == cx else f" x {new_cx} pixels wide"
    logger.info(
        f"Chunking the FDF {new_cy} rows{width} at a time, down from {cy} rows "
        f"x {cx}: {n_phi_double} Faraday depths in {np.dtype(fdf_dtype).name} "
        f"costs {bytes_per_pixel} bytes a pixel, against a {target_chunk_mb:g} "
        "MB target."
    )
    chunks = {1: new_cy, 2: new_cx}
    return stokes_q.rechunk(chunks), stokes_u.rechunk(chunks)


def _weight_arr_for_block(
    block: NDArray[np.complexfloating],
    weight_block: NDArray[np.float64] | None,
    rmsynth_params: RMSynthParams,
    fdf_options: FDFOptions,
) -> NDArray[np.float64]:
    """This chunk's weights, of the requested weight type.

    Applied per chunk rather than cube-wide: the grid weightings cost memory per
    pixel weighted at once, and each pixel's own flagging can shape its weights.
    A per-channel weight array was already weighted globally and is used as-is.
    """
    # The weights carry the precision into the transforms, so they follow the
    # block rather than staying double.
    dtype = real_dtype(block.dtype)
    if weight_block is None:
        return np.asarray(rmsynth_params.weight_arr).astype(dtype, copy=False)
    weight_arr = apply_weight_type(
        lambda_sq_arr_m2=rmsynth_params.lambda_sq_arr_m2,
        real_qu_error=np.asarray(error_from_weight(weight_block).real),
        channel_mask=~np.isfinite(block),
        fdf_options=fdf_options,
        cell_m2=rmsynth_params.cell_m2,
    )
    return weight_arr.astype(dtype, copy=False)


def _effective_weight_on_block(
    block: NDArray[np.complexfloating],
    weight_block: NDArray[np.float64] | None = None,
    *,
    rmsynth_params: RMSynthParams,
    fdf_options: FDFOptions,
) -> NDArray[np.float64]:
    """The weights each pixel of this chunk is actually weighted by.

    `_weight_arr_for_block` of the requested type, broadcast over the block and
    zeroed on the channels a pixel has no data in. `rmsynth_nufft` divides every
    pixel by the sum of exactly these, so anything derived from the weights has
    to use them rather than the cube's weight spectrum: a pixel only a few
    sub-bands cover is nothing like one the whole band covers.
    """
    weight_arr = _weight_arr_for_block(block, weight_block, rmsynth_params, fdf_options)
    if np.ndim(weight_arr) == 1:
        weight_arr = np.broadcast_to(weight_arr[:, np.newaxis, np.newaxis], block.shape)
    return np.where(np.isfinite(block), weight_arr, 0.0)


def _lam_sq_0_on_block(
    block: NDArray[np.complexfloating],
    weight_block: NDArray[np.float64] | None = None,
    *,
    rmsynth_params: RMSynthParams,
    fdf_options: FDFOptions,
) -> NDArray[np.float64]:
    """This chunk's per-pixel reference lambda^2, from its own weights."""
    # A channel the pixel does not have cannot pull its reference; this matches
    # the weights `rmsynth_nufft` builds the pixel's own RMSF from.
    weight_arr = _effective_weight_on_block(
        block, weight_block, rmsynth_params=rmsynth_params, fdf_options=fdf_options
    )
    return lam_sq_0_per_pixel(weight_arr, rmsynth_params.lambda_sq_arr_m2)


def _lam_sq_0_map(
    weight_arr: NDArray[np.float64] | da.Array,
    pol_cube: da.Array,
    rmsynth_params: RMSynthParams,
    fdf_options: FDFOptions,
) -> da.Array:
    """Lazy (ny, nx) map of the reference lambda^2 each pixel is derotated to.

    Constant for a shared reference. Returned in every mode: it is what lets an
    FDF be moved between references later (`derotate_to`).
    """
    if fdf_options.lam_sq_0_m2 != "per_pixel":
        return da.full(
            pol_cube.shape[1:],
            rmsynth_params.lam_sq_0_m2,
            chunks=pol_cube.chunks[1:],
            dtype=np.float64,
        )
    return da.map_blocks(
        _lam_sq_0_on_block,
        pol_cube,
        *_weight_arr_map_blocks_args(weight_arr, pol_cube),
        drop_axis=0,
        dtype=np.float64,
        rmsynth_params=rmsynth_params,
        fdf_options=fdf_options,
    )


def _ref_freq_from_lam_sq_0(
    lam_sq_0_map: da.Array, lam_sq_0_m2: float, per_pixel: bool
) -> float | da.Array:
    """The Stokes I reference frequency implied by the reference lambda^2.

    Derived here and nowhere else, so the flux and phase references cannot drift.
    """
    if not per_pixel:
        return float(lambda2_to_freq(lam_sq_0_m2))
    return cast("da.Array", lambda2_to_freq(lam_sq_0_map))


def _rmsynth_on_block(
    block: NDArray[np.complexfloating],
    weight_block: NDArray[np.float64] | None = None,
    *,
    rmsynth_params: RMSynthParams,
    fdf_options: FDFOptions,
    n_phi: int,
    log_level: int,
    nufft_nthreads: int = 1,
) -> NDArray[np.complexfloating]:
    _, cy, cx = block.shape
    weight_arr = _weight_arr_for_block(block, weight_block, rmsynth_params, fdf_options)
    with quiet_logs(log_level):
        fdf = rmsynth_nufft(
            complex_pol_arr=block,
            lambda_sq_arr_m2=rmsynth_params.lambda_sq_arr_m2,
            phi_arr_radm2=rmsynth_params.phi_arr_radm2,
            weight_arr=weight_arr,
            lam_sq_0_m2=rmsynth_params.lam_sq_0_m2,
            nthreads=nufft_nthreads,
        )
    # rmsynth_nufft squeezes size-1 spatial axes; restore the block shape.
    return fdf.reshape(n_phi, cy, cx)


def _rmsf_on_block(
    block: NDArray[np.complexfloating],
    weight_block: NDArray[np.float64] | None = None,
    *,
    rmsynth_params: RMSynthParams,
    fdf_options: FDFOptions,
    n_phi_double: int,
    log_level: int,
    nufft_nthreads: int = 1,
) -> NDArray[np.complexfloating]:
    _, cy, cx = block.shape
    weight_arr = _weight_arr_for_block(block, weight_block, rmsynth_params, fdf_options)
    with quiet_logs(log_level):
        rmsf_result = get_rmsf_nufft(
            lambda_sq_arr_m2=rmsynth_params.lambda_sq_arr_m2,
            phi_arr_radm2=rmsynth_params.phi_arr_radm2,
            weight_arr=weight_arr,
            lam_sq_0_m2=rmsynth_params.lam_sq_0_m2,
            mask_arr=~np.isfinite(block),
            do_fit_rmsf=False,
            nthreads=nufft_nthreads,
        )
    return rmsf_result.rmsf_cube.reshape(n_phi_double, cy, cx)  # type: ignore[return-value]


class PerPixelRMSF(NamedTuple):
    """What an RM-CLEAN block needs to build its own per-pixel RMSF.

    The RMSF cube is the largest array in the pipeline and RM-CLEAN is its only
    consumer, so handing CLEAN the recipe rather than the cube keeps it out of
    the graph: the scheduler cannot run the transforms ahead of CLEAN and sit on
    a pile of finished RMSF blocks.
    """

    pol_cube: da.Array
    """Q + iU, chunked as the FDF is."""
    weight_cube: da.Array | None
    """Per-pixel weights aligned to `pol_cube`, None when every pixel shares one
    weight array."""
    lam_sq_0_map: da.Array | None
    """Per-pixel reference lambda^2, set only when each pixel has its own, since
    the RMSF must then be derotated to match the FDF."""
    rmsynth_params: RMSynthParams
    fdf_options: FDFOptions
    phi_double_arr_radm2: NDArray[np.float64]
    n_phi_double: int
    nufft_nthreads: int
    log_level: int


def rmsf_block_for_clean(
    pol_block: NDArray[np.complexfloating],
    weight_block: NDArray[np.float64] | None,
    lam_sq_0_block: NDArray[np.float64] | None,
    recipe: PerPixelRMSF,
) -> NDArray[np.complexfloating]:
    """One block's per-pixel RMSF, on the same reference the FDF is on."""
    rmsf = _rmsf_on_block(
        pol_block,
        weight_block,
        rmsynth_params=recipe.rmsynth_params,
        fdf_options=recipe.fdf_options,
        n_phi_double=recipe.n_phi_double,
        log_level=recipe.log_level,
        nufft_nthreads=recipe.nufft_nthreads,
    )
    if lam_sq_0_block is None:
        return rmsf
    return derotate_to(
        rmsf,
        recipe.phi_double_arr_radm2,
        recipe.rmsynth_params.lam_sq_0_m2,
        lam_sq_0_block,
    )


def _weight_arr_map_blocks_args(
    weight_arr: NDArray[np.float64] | da.Array,
    target: da.Array,
) -> tuple[da.Array, ...]:
    """Positional map_blocks args for `weight_arr`, if it needs one.

    A 3D weight_arr varies per pixel, so it must be rechunked to match
    `target`'s spatial chunks and passed as a real map_blocks array argument
    -- otherwise every block's task would receive the whole, unsliced array
    instead of its own pixels' weights. This applies whether weight_arr is
    already a dask array or a plain numpy array (map_blocks does not
    auto-chunk a numpy positional argument to match other array arguments,
    so a numpy 3D weight_arr needs wrapping in `da.from_array` first).

    A 1D (per-channel, shared) weight_arr needs no slicing and can stay a
    closed-over kwarg on rmsynth_params, so this returns an empty tuple for
    that case.
    """
    if weight_arr.ndim != 3:
        return ()
    weight_da = (
        weight_arr if isinstance(weight_arr, da.Array) else da.from_array(weight_arr)
    )
    return (weight_da.rechunk({0: -1, 1: target.chunks[1], 2: target.chunks[2]}),)


def _scale_channels(
    weight_arr: NDArray[Any] | da.Array, factor: NDArray[np.float64]
) -> NDArray[Any] | da.Array:
    """`weight_arr` times a per-channel factor, in its own dtype."""
    if weight_arr.ndim == 3:
        factor = factor[:, np.newaxis, np.newaxis]
    return (weight_arr * factor).astype(weight_arr.dtype)


def _per_pixel_weights(
    noise_weight_arr: NDArray[Any] | da.Array,
    model_cube: da.Array,
    ref_flux_map: da.Array,
) -> da.Array:
    """Inverse variance of Q/U once divided by each pixel's own model.

    Dividing by `model / ref_flux` scales the error by its inverse, so the
    weight gains its square.
    """
    shape = model_cube / ref_flux_map[np.newaxis].astype(model_cube.dtype)
    if np.ndim(noise_weight_arr) == 1:
        noise = np.asarray(noise_weight_arr)[:, np.newaxis, np.newaxis]
        return cast("da.Array", noise * shape**2)
    return da.asarray(noise_weight_arr).rechunk(model_cube.chunks) * shape**2


def _stokes_i_weight_alpha(
    fdf_options: FDFOptions,
    stokes_i: da.Array,
    stokes_i_error: NDArray[np.float64] | da.Array | None,
    freq_arr_hz: NDArray[np.float64],
    fit_options: StokesIFitOptions,
) -> float:
    """The field-wide spectral index, pinned or fitted to the summed Stokes I."""
    if fdf_options.stokes_i_weight_alpha != "auto":
        return float(fdf_options.stokes_i_weight_alpha)
    return field_spectral_index(stokes_i, stokes_i_error, freq_arr_hz, fit_options)


def rmsynth_3d(
    stokes_q: da.Array,
    stokes_u: da.Array,
    freq_arr_hz: NDArray[np.float64],
    weight_arr: NDArray[np.float64] | da.Array | None = None,
    lam_sq_0_m2: float | LamSq0Mode = "auto",
    phi_max_radm2: float | None = None,
    d_phi_radm2: float | None = None,
    n_samples: float | None = 10.0,
    weight_type: WeightType = "variance",
    robust: float | None = None,
    stokes_i: da.Array | None = None,
    stokes_i_error: NDArray[np.float64] | da.Array | None = None,
    stokes_i_model: da.Array | None = None,
    estimate_stokes_i_noise: bool = False,
    fit_order: int = 2,
    fit_function: Literal["log", "linear"] = "log",
    stokes_i_snr_cut: float | None = 5.0,
    stokes_i_model_floor_sigma: float = 0.01,
    stokes_i_robust_loss: RobustLoss = "cauchy",
    stokes_i_f_scale: float = 3.0,
    stokes_i_weighting: StokesIWeighting | None = "global",
    stokes_i_weight_alpha: float | Literal["auto"] = "auto",
    model_error: ModelErrorType | None = None,
    n_error_samples: int = 1000,
    per_pixel_rmsf: bool = False,
    do_fit_rmsf: bool = False,
    rmsf_fitting_size: float = 1.25,
    nufft_nthreads: int = 1,
    target_chunk_mb: float = DEFAULT_TARGET_CHUNK_MB,
    log_level: int = logging.WARNING,
) -> RMSynth3DResults:
    """Run RM-synthesis on chunked Stokes Q/U cubes.

    Given a Stokes I cube or model, Q/U are divided by a per-pixel Stokes I model
    (fitted or supplied) and the FDF is rescaled to flux at the reference
    frequency; otherwise the FDF stays in Q/U flux.

    Args:
        stokes_q (da.Array): Stokes Q cube (n_freq, ny, nx), chunked spatially
            only. Its dtype sets the FDF's precision: float32 gives a
            complex64 FDF, float64 a complex128 one.
        stokes_u (da.Array): Stokes U cube, same shape/chunks as `stokes_q`.
        freq_arr_hz (NDArray[np.float64]): Frequency array in Hz.
        weight_arr (NDArray[np.float64] | None, optional): Weight array,
            per-channel (n_freq,) if shared by every pixel, or per-channel
            per-pixel (n_freq, ny, nx) if weights vary spatially. Defaults to
            uniform.
        phi_max_radm2 (float | None, optional): Maximum Faraday depth. Defaults to None.
        d_phi_radm2 (float | None, optional): Faraday depth resolution. Defaults to None.
        n_samples (float | None, optional): Samples across the RMSF. Defaults to 10.0.
        weight_type (WeightType, optional): 'variance'/'natural' (1/sigma^2), 'uniform' (equal per channel), 'uniform_lsq' (equal per lambda^2, narrows the RMSF), 'briggs' (robust). Defaults to "variance".
        robust (float | None, optional): Briggs robust parameter, required for weight_type='briggs'. Defaults to None.
        stokes_i (da.Array | None, optional): Stokes I cube to fit per pixel for
            the fractional correction. Ignored if `stokes_i_model` is given.
            Defaults to None (FDF stays in Q/U flux).
        stokes_i_error (NDArray[np.float64] | da.Array | None, optional): Stokes I
            error, per-channel (n_freq,) or per-pixel cube (n_freq, ny, nx), to
            weight the fit, and to measure SNR against for `stokes_i_snr_cut`.
            Defaults to None (unweighted, or estimated if
            `estimate_stokes_i_noise`).
        stokes_i_model (da.Array | None, optional): Pre-computed Stokes I model
            cube, used directly (no fitting). Takes precedence over `stokes_i`.
            Defaults to None.
        estimate_stokes_i_noise (bool, optional): Derive a per-channel error from
            `stokes_i` when no `stokes_i_error` is given. Defaults to False.
        fit_order (int, optional): Stokes I fit order; negative iterates orders and
            picks the best by AIC. Defaults to 2.
        fit_function ("log", "linear", optional): "log" = power law, "linear" =
            polynomial. Defaults to "log".
        stokes_i_snr_cut (float | None, optional): Below this frequency-averaged
            Stokes I SNR a pixel is not fitted, and its FDF is NaN rather than
            left uncorrected beside corrected pixels. None fits every pixel.
            Fit path only.
            Needs a Stokes I error to measure SNR against, so raises unless one
            of `stokes_i_error` / `estimate_stokes_i_noise` is given.
            Defaults to 5.0.
        stokes_i_model_floor_sigma (float, optional): Reject a fitted model
            dipping this many sigma below the pixel's band-averaged Stokes I
            noise, blanking the pixel as below the SNR cut. 0 disables.
            Defaults to 0.01.
        stokes_i_robust_loss (RobustLoss, optional): Downweight channels far from
            the Stokes I model, so one bad channel cannot drag the fit. "cauchy"
            (default), "soft_l1" or "huber"; "linear" is plain least squares.
            Needs an error to measure against, else it reverts to "linear". Fit
            path only. Defaults to "cauchy".
        stokes_i_f_scale (float, optional): How far out, in sigma, before a
            channel is downweighted. Flat from 1 to 10. Defaults to 3.0.
        stokes_i_weighting ("global", "per_pixel", None, optional): Dividing Q/U
            by a Stokes I model divides their error too, so the inverse-variance
            weights gain a factor of the model shape squared. "global" uses one
            field-wide power law for every pixel: one RMSF and one reference
            frequency for the whole map. "per_pixel" uses each pixel's own
            model: the most sensitive, but the RMSF then varies with the
            spectral index. None keeps 1/sigma^2. No effect without Stokes I or
            with weight_type="uniform". Defaults to "global".
        stokes_i_weight_alpha (float | "auto", optional): Spectral index of the
            field-wide power law, or "auto" to fit it to the Stokes I (or model)
            averaged over the field. Pin it to share one RMSF between fields.
            Defaults to "auto".
        model_error ("monte_carlo" | "linear" | None, optional): Also compute a
            per-pixel model error cube and alpha error map from the fit
            covariance, in the same fit pass. "monte_carlo" draws
            `n_error_samples` parameter sets, "linear" uses the model's Jacobian.
            Logs a warning about the compute coupling when set. Defaults to None.
        n_error_samples (int, optional): Monte-Carlo samples per pixel for
            `model_error="monte_carlo"`. Defaults to 1000.
        per_pixel_rmsf (bool, optional): Also return the per-pixel RMSF cube
            (`rmsf_cube`) alongside the shared `rmsf_arr`. Only worth it when
            pixels within the cube have different channels flagged and the
            per-channel `weight_arr` does not already say so; otherwise every
            pixel of it holds `rmsf_arr` at `2 * n_phi_double / n_phi` times the
            cost of the FDF cube. Defaults to False.
        do_fit_rmsf (bool, optional): Take `fwhm_rmsf_radm2` from a Gaussian fit
            to the main lobe of `rmsf_arr` rather than the analytic
            3.8 / (lambda^2 range). One fit for the cube, per-pixel RMSFs or not.
            Defaults to False.
        rmsf_fitting_size (float, optional): Fit window in analytic FWHMs, cut
            at the main lobe's first minimum. Defaults to 1.25.
        nufft_nthreads (int, optional): finufft OpenMP threads per chunk. Defaults
            to 1 so dask parallelises across chunks without oversubscribing finufft's
            own threads (the fast config on many chunks). Set to 0 (finufft default,
            all cores) only when computing with few chunks on the synchronous scheduler.
        target_chunk_mb (float, optional): Target size of one FDF chunk in MB.
            Spatial chunks are shrunk to meet it. Defaults to 256.
        log_level (int, optional): `rm_lite` logger level while chunks run;
            defaults to WARNING to silence per-chunk noise.

    Returns:
        RMSynth3DResults: Lazy FDF cube, the shared RMSF, and parameters. With a
            Stokes I model, also the model cube, the 2D reference-flux and
            spectral-index maps, and the fitted model terms.
    """
    if stokes_q.shape != stokes_u.shape:
        msg = f"Stokes Q and U must have the same shape. Got {stokes_q.shape} and {stokes_u.shape}."
        raise ValueError(msg)
    if stokes_q.chunks != stokes_u.chunks:
        msg = "Stokes Q and U must have identical chunking."
        raise ValueError(msg)

    n_freq = int(stokes_q.shape[0])
    if weight_arr is None:
        weight_arr = np.ones(n_freq, dtype=np.float64)

    fdf_options = FDFOptions(
        phi_max_radm2=phi_max_radm2,
        d_phi_radm2=d_phi_radm2,
        n_samples=n_samples,
        weight_type=weight_type,
        robust=robust,
        lam_sq_0_m2=lam_sq_0_m2,
        do_fit_rmsf=do_fit_rmsf,
        rmsf_fitting_size=rmsf_fitting_size,
        stokes_i_weighting=stokes_i_weighting,
        stokes_i_weight_alpha=stokes_i_weight_alpha,
    )
    fit_options = StokesIFitOptions(
        fit_order=fit_order,
        fit_function=fit_function,
        snr_cut=stokes_i_snr_cut,
        model_floor_sigma=stokes_i_model_floor_sigma,
        robust_loss=stokes_i_robust_loss,
        f_scale=stokes_i_f_scale,
        model_error=model_error,
        n_error_samples=n_error_samples,
    )

    if weight_arr is None:
        weight_arr = np.ones_like(freq_arr_hz)
    stokes_i_source = stokes_i_model if stokes_i_model is not None else stokes_i
    weighting = (
        fdf_options.stokes_i_weighting
        if stokes_i_source is not None and weight_type in get_args(NoiseWeightType)
        else None
    )
    noise_weight_arr = weight_arr
    weight_alpha: float | None = None
    if stokes_i_source is not None and weighting is not None:
        weight_alpha = _stokes_i_weight_alpha(
            fdf_options,
            stokes_i_source,
            stokes_i_error if stokes_i_model is None else None,
            freq_arr_hz,
            fit_options,
        )
        # The field-wide shape sets the weights up to the fit, so lam_sq_0_m2 and
        # the Stokes I reference frequency follow them in either mode.
        weight_arr = _scale_channels(
            weight_arr, stokes_i_template(freq_arr_hz, weight_alpha) ** 2
        )
    if weighting == "per_pixel" and not per_pixel_rmsf:
        logger.info(
            "stokes_i_weighting='per_pixel' weights each pixel by its own Stokes I "
            "model, so the RMSF differs pixel to pixel; computing the per-pixel "
            "RMSF cube, which RM-CLEAN needs to match the FDF it is cleaning."
        )
        per_pixel_rmsf = True
    weight_summary = _summarise_weight(weight_arr)
    if fdf_options.lam_sq_0_m2 == "per_pixel" and not per_pixel_rmsf:
        logger.info(
            "lam_sq_0_m2='per_pixel' derotates each pixel to its own reference, "
            "so the RMSF differs pixel to pixel too; computing the per-pixel "
            "RMSF cube, which RM-CLEAN needs to match the FDF it is cleaning."
        )
        per_pixel_rmsf = True
    if not weight_summary.pixels_proportional and not per_pixel_rmsf:
        logger.info(
            "Pixels weight the channels differently, so they do not share one "
            "RMSF; computing the per-pixel RMSF cube. Pass per_pixel_rmsf=True "
            "to ask for it explicitly, or use a weight array whose spectrum is "
            "the same in every pixel to keep the shared one."
        )
        per_pixel_rmsf = True
    if not per_pixel_rmsf:
        # Not checked against the data, which would cost a pass over the cube
        # to answer. Cheap to say, and easy to miss otherwise.
        logger.warning(
            "Every pixel will be cleaned with the one shared RMSF, which is "
            "only its own if it has the cube's flagged channels. Pass "
            "per_pixel_rmsf=True where that does not hold -- a partly blanked "
            "mosaic, whose edge pixels only some sub-bands cover."
        )
    rmsynth_params = _compute_global_params(
        freq_arr_hz=freq_arr_hz,
        weight_summary=weight_summary,
        fdf_options=fdf_options,
    )
    n_phi = rmsynth_params.phi_arr_radm2.shape[0]
    phi_double_arr_radm2 = make_double_phi_arr(rmsynth_params.phi_arr_radm2)
    n_phi_double = phi_double_arr_radm2.shape[0]
    fdf_dtype = complex_dtype(np.result_type(stokes_q.dtype, stokes_u.dtype))
    rmsf_arr, fwhm_rmsf_radm2 = _shared_rmsf(
        rmsynth_params, fdf_options, nufft_nthreads, log_level, fdf_dtype
    )

    stokes_q, stokes_u = _match_chunks_to_fdf(
        stokes_q, stokes_u, n_phi_double, fdf_dtype, target_chunk_mb
    )

    pol_cube = stokes_q + 1j * stokes_u

    # Optional per-pixel Stokes I fractional-polarization correction. Either a
    # model cube is supplied directly, or one is fitted per pixel; Q/U are then
    # divided by it and the FDF is rescaled to absolute flux by the per-pixel
    # reference-frequency Stokes I flux (see module docstring).
    # One reference, resolved once; the Stokes I frequency is derived from it
    # below and nowhere else, so the phase and flux references cannot drift.
    lam_sq_0_map = _lam_sq_0_map(
        weight_arr=weight_arr,
        pol_cube=pol_cube,
        rmsynth_params=rmsynth_params,
        fdf_options=fdf_options,
    )
    per_pixel_ref = fdf_options.lam_sq_0_m2 == "per_pixel"
    ref_freq_hz = _ref_freq_from_lam_sq_0(
        lam_sq_0_map, rmsynth_params.lam_sq_0_m2, per_pixel_ref
    )
    stokes_i_model_cube: da.Array | None = None
    stokes_i_model_error_cube: da.Array | None = None
    ref_flux_map: da.Array | None = None
    alpha_map: da.Array | None = None
    alpha_error_map: da.Array | None = None
    order_map: da.Array | None = None
    coeff_cube: da.Array | None = None
    coeff_error_cube: da.Array | None = None
    coeff_names: tuple[str, ...] | None = None
    if stokes_i_model is not None:
        stokes_i_model_cube = stokes_i_model.rechunk(stokes_q.chunks)
        alpha_map = da.map_blocks(
            alpha_from_model_block,
            stokes_i_model_cube,
            drop_axis=0,
            dtype=np.float64,
            freq_arr_hz=freq_arr_hz,
            ref_freq_hz=ref_freq_hz,
        )
    elif stokes_i is not None:
        stokes_i = cast(da.Array, stokes_i.rechunk(stokes_q.chunks))
        if stokes_i_error is None and estimate_stokes_i_noise:
            stokes_i_error = estimate_single_stokes_channel_noise(stokes_i)
        if model_error is not None:
            logger.warning(
                f"model_error={model_error!r}: the model-error cube shares one dask "
                "task with the model cube, so computing the FDF also runs the "
                "error propagation. Compute the error cube together with the "
                "model/FDF in one pass to avoid recomputing the fit."
            )
        fit_cubes = fit_stokes_cube(
            stokes_i=stokes_i,
            stokes_i_error=stokes_i_error,
            freq_arr_hz=freq_arr_hz,
            ref_freq_hz=ref_freq_hz,
            fit_options=fit_options,
            log_level=log_level,
        )
        stokes_i_model_cube = fit_cubes.model_cube
        alpha_map = fit_cubes.alpha_map
        order_map = fit_cubes.order_map
        coeff_cube = fit_cubes.coeff_cube
        coeff_error_cube = fit_cubes.coeff_error_cube
        coeff_names = coefficient_names(int(coeff_cube.shape[0]), fit_function)
        stokes_i_model_error_cube = fit_cubes.model_error_cube
        alpha_error_map = fit_cubes.alpha_error_map

    if stokes_i_model_cube is not None:
        # The fit runs in double precision; only what it hands back follows the
        # cube's, so dividing Q/U by it cannot quietly promote the FDF.
        model_dtype = real_dtype(fdf_dtype)
        stokes_i_model_cube = stokes_i_model_cube.astype(model_dtype)
        if stokes_i_model_error_cube is not None:
            stokes_i_model_error_cube = stokes_i_model_error_cube.astype(model_dtype)
        pol_cube = divide_quiet(pol_cube, stokes_i_model_cube)
        ref_flux_map = da.map_blocks(
            ref_flux_from_block,
            stokes_i_model_cube,
            drop_axis=0,
            dtype=np.float64,
            freq_arr_hz=freq_arr_hz,
            ref_freq_hz=ref_freq_hz,
        )

    if (
        weighting == "per_pixel"
        and stokes_i_model_cube is not None
        and ref_flux_map is not None
    ):
        weight_arr = _per_pixel_weights(
            noise_weight_arr, stokes_i_model_cube, ref_flux_map
        )

    # After any Stokes I division, so the blanking folded in is the blanking the
    # FDF is actually built from.
    weights = noise_weights(
        weight_arr, pol_cube, rmsynth_params, fdf_options, noise_weight_arr
    )
    if stokes_i_model_cube is not None and ref_flux_map is not None:
        theoretical_noise = fractional_theoretical_noise(
            weights=weights,
            stokes_i_model_cube=stokes_i_model_cube,
            ref_flux_map=ref_flux_map,
        )
    else:
        theoretical_noise = compute_theoretical_noise(*weights)

    fdf_dirty_cube = da.map_blocks(
        _rmsynth_on_block,
        pol_cube,
        *_weight_arr_map_blocks_args(weight_arr, pol_cube),
        chunks=((n_phi,), pol_cube.chunks[1], pol_cube.chunks[2]),
        dtype=fdf_dtype,
        rmsynth_params=rmsynth_params,
        fdf_options=fdf_options,
        n_phi=n_phi,
        log_level=log_level,
        nufft_nthreads=nufft_nthreads,
    )

    if ref_flux_map is not None:
        # Rescale fractional FDF to absolute polarised flux per pixel.
        fdf_dirty_cube = fdf_dirty_cube * ref_flux_map[np.newaxis, :, :].astype(
            real_dtype(fdf_dtype)
        )

    if per_pixel_ref:
        # Synthesised at the cube's reference, then moved to each pixel's own.
        # Exact, and a phase ramp rather than a transform per pixel.
        fdf_dirty_cube = derotate_to(
            fdf_dirty_cube,
            rmsynth_params.phi_arr_radm2,
            rmsynth_params.lam_sq_0_m2,
            lam_sq_0_map,
        )

    rmsf_cube: da.Array | None = None
    rmsf_recipe: PerPixelRMSF | None = None
    if per_pixel_rmsf:
        weight_args = _weight_arr_map_blocks_args(weight_arr, pol_cube)
        rmsf_recipe = PerPixelRMSF(
            pol_cube=pol_cube,
            weight_cube=weight_args[0] if weight_args else None,
            lam_sq_0_map=lam_sq_0_map if per_pixel_ref else None,
            rmsynth_params=rmsynth_params,
            fdf_options=fdf_options,
            phi_double_arr_radm2=phi_double_arr_radm2,
            n_phi_double=n_phi_double,
            nufft_nthreads=nufft_nthreads,
            log_level=log_level,
        )
        rmsf_cube = da.map_blocks(
            _rmsf_on_block,
            pol_cube,
            *_weight_arr_map_blocks_args(weight_arr, pol_cube),
            chunks=((n_phi_double,), pol_cube.chunks[1], pol_cube.chunks[2]),
            dtype=fdf_dtype,
            rmsynth_params=rmsynth_params,
            fdf_options=fdf_options,
            n_phi_double=n_phi_double,
            log_level=log_level,
            nufft_nthreads=nufft_nthreads,
        )
        if per_pixel_ref:
            # Same reference as the FDF, or CLEAN subtracts a rotated response.
            rmsf_cube = derotate_to(
                rmsf_cube,
                phi_double_arr_radm2,
                rmsynth_params.lam_sq_0_m2,
                lam_sq_0_map,
            )

    return RMSynth3DResults(
        fdf_dirty_cube=fdf_dirty_cube,
        rmsf_arr=rmsf_arr,
        phi_arr_radm2=rmsynth_params.phi_arr_radm2,
        phi_double_arr_radm2=phi_double_arr_radm2,
        fwhm_rmsf_radm2=fwhm_rmsf_radm2,
        lambda_sq_arr_m2=rmsynth_params.lambda_sq_arr_m2,
        lam_sq_0_m2=rmsynth_params.lam_sq_0_m2,
        lam_sq_0_map=lam_sq_0_map,
        theoretical_noise=theoretical_noise,
        stokes_i_model_cube=stokes_i_model_cube,
        stokes_i_model_error_cube=stokes_i_model_error_cube,
        stokes_i_ref_flux_map=ref_flux_map,
        stokes_i_alpha_map=alpha_map,
        stokes_i_alpha_error_map=alpha_error_map,
        stokes_i_model_order_map=order_map,
        stokes_i_coeff_cube=coeff_cube,
        stokes_i_coeff_error_cube=coeff_error_cube,
        stokes_i_coeff_names=coeff_names,
        stokes_i_ref_freq_hz=(ref_freq_hz if stokes_i_model_cube is not None else None),
        rmsf_cube=rmsf_cube,
        per_pixel_rmsf=rmsf_recipe,
        stokes_i_weighting=weighting,
        stokes_i_weight_alpha=weight_alpha,
    )


def _read_image(
    path: str | Path, chunks: ChunkSpec = "auto"
) -> tuple[da.Array, fits.Header]:
    """A FITS image, or a zarr store at its stored chunks, with its header."""
    import dafits.zarr  # noqa: PLC0415

    if Path(path).suffix == ".zarr":
        data, stored_header = dafits.zarr.read_zarr(path)
        if stored_header is None:
            msg = (
                f"{path} carries no FITS header, so its frequency axis is unknown. "
                "Write it with `dafits.zarr.fits_to_zarr`."
            )
            raise ValueError(msg)
        return data, stored_header
    image, header = dafits.getdata(path, header=True, chunks=chunks)
    if not isinstance(image, da.Array):
        msg = f"{path} holds a table, not an image."
        raise TypeError(msg)
    return image, header


def _drop_length_one_axes(image: da.Array, path: str | Path) -> da.Array:
    """The (freq, y, x) cube left once length-1 axes, such as Stokes, are dropped."""
    if sum(size != 1 for size in image.shape) != 3:
        msg = (
            "Expected a 3D (freq, y, x) cube after dropping length-1 axes, "
            f"got shape {image.shape} from {path}."
        )
        raise ValueError(msg)
    return image[tuple(0 if size == 1 else slice(None) for size in image.shape)]


def _read_cube(path: str | Path, cube_chunks: tuple[int, int, int]) -> da.Array:
    """A (freq, y, x) cube chunked `cube_chunks`, or as stored for zarr."""
    image, _ = _read_image(path)
    sizes = iter(cube_chunks)
    chunks = tuple(1 if size == 1 else next(sizes) for size in image.shape)
    image, _ = _read_image(path, chunks)
    return _drop_length_one_axes(image, path)


def _read_channel_planes(path: str | Path, target_chunk_mb: float) -> da.Array:
    """A (freq, y, x) cube chunked in whole image planes, or as stored for zarr."""
    from dafits.chunks import choose_chunks  # noqa: PLC0415

    image, _ = _read_image(path)
    spatial_axes = [axis for axis, size in enumerate(image.shape) if size != 1][-2:]
    chunks = choose_chunks(
        image.shape, image.dtype, int(target_chunk_mb * 1024**2), spatial_axes
    )
    image, _ = _read_image(path, chunks)
    return _drop_length_one_axes(image, path)


def _freq_arr_hz(header: fits.Header, n_freq: int) -> NDArray[np.float64]:
    """Frequencies in Hz from a header's spectral WCS."""
    spectral_wcs = WCS(header).spectral
    # `pixel_to_world_values` rather than `pixel_to_world`: the latter builds a
    # `SpectralCoord`, which raises without a `SPECSYS`, common in ASKAP/RACS
    # cutouts. The pixel-to-frequency transform needs no observer frame.
    freq_values = spectral_wcs.pixel_to_world_values(np.arange(n_freq))
    freq_unit = u.Unit(spectral_wcs.world_axis_units[0])
    freq_quantity = freq_values * freq_unit
    return freq_quantity.to(u.Hz, equivalencies=u.spectral()).value


def _weight_arr_from_files(
    stokes_q_file: str | Path,
    stokes_u_file: str | Path,
    stokes_q_error_file: str | Path | None,
    stokes_u_error_file: str | Path | None,
    read_cube: partial[da.Array],
    target_chunk_mb: float,
    noise_files_are_weight: bool,
) -> NDArray[np.float64] | da.Array:
    """The weight array for `rmsynth_3d`, from error cubes or from Q/U themselves.

    Error cubes give a lazy per-pixel (n_freq, ny, nx) weight array; without
    them, the noise of each channel of Q/U gives a computed (n_freq,) one.
    `noise_files_are_weight` takes the error cubes as weights directly.
    """
    if stokes_q_error_file is None and stokes_u_error_file is None:
        # Per-channel noise needs whole image planes, so it gets its own read
        noise_arr = estimate_channel_noise_mad(
            _read_channel_planes(stokes_q_file, target_chunk_mb),
            _read_channel_planes(stokes_u_file, target_chunk_mb),
        )
        return 1.0 / noise_arr**2

    if stokes_q_error_file is None or stokes_u_error_file is None:
        msg = f"Must pass both Q and U error file! Got {stokes_q_error_file=} {stokes_u_error_file=}"
        raise ValueError(msg)
    noise_cube = (read_cube(stokes_q_error_file) + read_cube(stokes_u_error_file)) / 2
    if noise_files_are_weight:
        logger.warning(
            "Interpreting Q and U error files directly as weights! Will not invert and square"
        )
        return noise_cube
    return 1.0 / noise_cube**2


def _require_io_extra() -> None:
    """Raise if dafits or zarr, which the `io` extra installs, is missing."""
    missing = [
        name for name in ("dafits", "zarr") if importlib.util.find_spec(name) is None
    ]
    if missing:
        msg = f"Reading cubes from disk needs {' and '.join(missing)}: pip install 'rm-lite[io]'"
        raise ModuleNotFoundError(msg)


def _convert_cubes_to_zarr(
    cube_files: dict[str, str | Path | None],
    chunk_budget: tuple[int, int],
    target_chunk_mb: float,
) -> tuple[dict[str, Path | None], tuple[int, int]]:
    """Copy each cube to a zarr store beside it, chunked for the FDF.

    `cube.fits` gives `cube.zarr`, so a store is always named after the cube it
    came from and two cubes can never land on the same one.

    Rewritten every run rather than reused: a store that no longer matches its
    cube would be used without anyone noticing. Convert once with
    `dafits.zarr.fits_to_zarr` and pass the stores in directly to keep them
    between runs.

    Returns:
        tuple[dict[str, Path | None], tuple[int, int]]: The stores, and the
        `(cy, cx)` of their chunks.
    """
    import dafits.zarr  # noqa: PLC0415
    from zarr.codecs import BloscCodec, BloscShuffle  # noqa: PLC0415

    converted: dict[str, Path | None] = {}
    spatial_chunk = chunk_budget
    # One at a time, so each logs its own time. Batching them into one graph
    # gains nothing: a cube already has far more bands than there are workers.
    for name, path in cube_files.items():
        if path is None or Path(path).suffix == ".zarr":
            converted[name] = None if path is None else Path(path)
            continue
        image, _ = _read_image(path)
        freq_axis = next(axis for axis, size in enumerate(image.shape) if size != 1)
        # A zarr chunk is its own object, so the full-width rule the budget was
        # sized under does not apply: the same area as a tile reads a region
        # for the cost of the tile. One task owns a whole shard and holds it
        # about three times over: the read, zarr's encode buffer, and a copy.
        chunks, shards = dafits.zarr.choose_store_layout(
            image.shape,
            image.dtype,
            chunk_bytes=math.prod(chunk_budget)
            * image.shape[freq_axis]
            * image.dtype.itemsize,
            shard_bytes=int(target_chunk_mb * 1024**2 / 3),
            whole_axes=[freq_axis],
        )
        store = Path(path).with_suffix(".zarr")
        tick = time.time()
        dafits.zarr.fits_to_zarr(
            path,
            store,
            chunks=chunks,
            shards=shards,
            # Reads back several times faster than zarr's own zstd, for the same size
            compressors=(
                BloscCodec(cname="lz4", clevel=5, shuffle=BloscShuffle.shuffle),
            ),
            overwrite=True,
        )
        logger.info(
            f"Wrote {path} to {store} in {time.time() - tick:.3g} seconds, "
            f"chunked {chunks} in shards of {shards}."
        )
        converted[name] = store
        spatial_chunk = (chunks[-2], chunks[-1])
    return converted, spatial_chunk


def rmsynth_3d_from_fits(
    stokes_q_file: str | Path,
    stokes_u_file: str | Path,
    stokes_q_error_file: str | Path | None = None,
    stokes_u_error_file: str | Path | None = None,
    noise_files_are_weight: bool = False,
    weight_arr: NDArray[np.float64] | da.Array | None = None,
    lam_sq_0_m2: float | LamSq0Mode = "auto",
    phi_max_radm2: float | None = None,
    d_phi_radm2: float | None = None,
    n_samples: float | None = 10.0,
    weight_type: WeightType = "variance",
    robust: float | None = None,
    stokes_i_file: str | Path | None = None,
    stokes_i_error_file: str | Path | None = None,
    stokes_i_model_file: str | Path | None = None,
    estimate_stokes_i_noise: bool = False,
    fit_order: int = 2,
    fit_function: Literal["log", "linear"] = "log",
    stokes_i_snr_cut: float | None = 5.0,
    stokes_i_model_floor_sigma: float = 0.01,
    stokes_i_robust_loss: RobustLoss = "cauchy",
    stokes_i_f_scale: float = 3.0,
    stokes_i_weighting: StokesIWeighting | None = "global",
    stokes_i_weight_alpha: float | Literal["auto"] = "auto",
    model_error: ModelErrorType | None = None,
    n_error_samples: int = 1000,
    per_pixel_rmsf: bool = False,
    do_fit_rmsf: bool = False,
    rmsf_fitting_size: float = 1.25,
    nufft_nthreads: int = 1,
    target_chunk_mb: float = DEFAULT_TARGET_CHUNK_MB,
    convert_to_zarr: bool = False,
    log_level: int = logging.WARNING,
) -> RMSynth3DResults:
    """Run RM-synthesis directly on Stokes Q/U cubes on disk.

    Needs the `io` extra. Reads FITS cubes, or zarr stores written by `dafits.zarr.fits_to_zarr`, with
    dafits, and passes them to `rmsynth_3d`. Length-1 axes, such as a Stokes
    axis, are dropped. The frequencies come from the Stokes Q header's spectral
    WCS, and, if `weight_arr` is not given, so does the per-channel weight array
    (via `rm_lite.utils.noise.estimate_channel_noise_mad`).

    FITS cubes are read straight into the chunks the FDF needs. A zarr store is
    read at the chunks it was written with, which is the point of writing one:
    a FITS block narrower than the image still costs a full-width read. Write
    the stores with `convert_to_zarr`, or size their chunks with
    `fdf_spatial_chunk`.

    Args:
        stokes_q_file (str | Path): Path to the Stokes Q cube.
        stokes_u_file (str | Path): Path to the Stokes U cube.
        stokes_q_error_file (str | Path | None, optional): Path to the Stokes Q error cube.
        stokes_u_error_file (str | Path | None, optional): Path to the Stokes U error cube.
        noise_files_are_weight (bool): Interpret 'error' files directly as weights.
        weight_arr (NDArray[np.float64] | da.Array | None, optional): Weight
            array. Defaults to an estimate from the cube noise.
        lam_sq_0_m2 (float | LamSq0Mode, optional): See `rmsynth_3d`. Defaults to "auto".
        phi_max_radm2 (float | None, optional): Maximum Faraday depth. Defaults to None.
        d_phi_radm2 (float | None, optional): Faraday depth resolution. Defaults to None.
        n_samples (float | None, optional): Number of samples across the RMSF. Defaults to 10.0.
        weight_type (WeightType, optional): See `rmsynth_3d`. Defaults to "variance".
        robust (float | None, optional): Briggs robust parameter, required for weight_type='briggs'. Defaults to None.
        stokes_i_file (str | Path | None, optional): Path to a Stokes I cube
            (measurements) to fit per pixel for fractional-polarization
            correction. See `rmsynth_3d`. Defaults to None.
        stokes_i_error_file (str | Path | None, optional): Path to a Stokes I
            error cube used to weight the per-pixel fit. Defaults to None.
        stokes_i_model_file (str | Path | None, optional): Path to a pre-computed
            Stokes I model cube, used directly (no fitting). Takes precedence
            over `stokes_i_file`. Defaults to None.
        estimate_stokes_i_noise (bool, optional): See `rmsynth_3d`. Defaults to False.
        fit_order (int, optional): See `rmsynth_3d`. Defaults to 2.
        fit_function ("log", "linear", optional): See `rmsynth_3d`. Defaults to "log".
        stokes_i_snr_cut (float | None, optional): See `rmsynth_3d`. Defaults to 5.0.
        stokes_i_model_floor_sigma (float, optional): See `rmsynth_3d`. Defaults to 0.01.
        stokes_i_robust_loss (RobustLoss, optional): See `rmsynth_3d`. Defaults to "cauchy".
        stokes_i_f_scale (float, optional): See `rmsynth_3d`. Defaults to 3.0.
        stokes_i_weighting ("global", "per_pixel", None, optional): See `rmsynth_3d`. Defaults to "global".
        stokes_i_weight_alpha (float | "auto", optional): See `rmsynth_3d`. Defaults to "auto".
        model_error ("monte_carlo" | "linear" | None, optional): See `rmsynth_3d`.
            Defaults to None.
        n_error_samples (int, optional): See `rmsynth_3d`. Defaults to 1000.
        per_pixel_rmsf (bool, optional): See `rmsynth_3d`. Defaults to False.
        do_fit_rmsf (bool, optional): See `rmsynth_3d`. Defaults to False.
        rmsf_fitting_size (float, optional): See `rmsynth_3d`. Defaults to 1.25.
        nufft_nthreads (int, optional): See `rmsynth_3d`. Defaults to 1.
        target_chunk_mb (float, optional): Target memory footprint of one FDF
            chunk in MB. Defaults to 256.
        convert_to_zarr (bool, optional): Copy each cube to a zarr store
            beside it before reading, chunked as the FDF needs: `cube.fits`
            gives `cube.zarr`. Worth it for a cube wide enough that the
            chunking has to split the image width, since a FITS block narrower
            than the image still costs a full-width read where a zarr chunk
            costs itself. Defaults to False, reading the cubes where they are.
        log_level (int, optional): See `rmsynth_3d`. Defaults to `logging.WARNING`.

    Returns:
        RMSynth3DResults: Lazy dirty FDF cube, the shared RMSF, and associated
            parameters.

    Raises:
        ModuleNotFoundError: If dafits or zarr is not installed.
    """
    _require_io_extra()
    image_q, header_q = _read_image(stokes_q_file)
    n_freq, ny, nx = _drop_length_one_axes(image_q, stokes_q_file).shape
    freq_arr_hz = _freq_arr_hz(header_q, n_freq)

    # The Faraday depth grid follows from the frequencies and options alone, so
    # the chunking the FDF needs is known before any cube is read. Reading
    # straight into it leaves nothing to rechunk afterwards.
    phi_arr_radm2 = compute_phi_grid(
        freq_arr_hz,
        FDFOptions(
            phi_max_radm2=phi_max_radm2,
            d_phi_radm2=d_phi_radm2,
            n_samples=n_samples,
        ),
    ).phi_arr_radm2
    cy, cx = fdf_spatial_chunk(
        make_double_phi_arr(phi_arr_radm2).size,
        complex_dtype(image_q.dtype),
        target_chunk_mb,
        ny,
        nx,
    )
    spatial_q_file: str | Path = stokes_q_file
    spatial_u_file: str | Path = stokes_u_file
    spatial_i_file: str | Path | None = stokes_i_file
    if convert_to_zarr:
        converted, (cy, cx) = _convert_cubes_to_zarr(
            {
                "q": stokes_q_file,
                "u": stokes_u_file,
                "q_error": stokes_q_error_file,
                "u_error": stokes_u_error_file,
                "i": stokes_i_file,
                "i_error": stokes_i_error_file,
                "i_model": stokes_i_model_file,
            },
            (cy, cx),
            target_chunk_mb,
        )
        # Only the spatial reads move to the stores. The per-channel noise
        # estimates want whole planes, which a spatially chunked store can only
        # give by gathering the cube, so those keep reading the FITS.
        spatial_q_file = converted["q"] or stokes_q_file
        spatial_u_file = converted["u"] or stokes_u_file
        stokes_q_error_file = converted["q_error"]
        stokes_u_error_file = converted["u_error"]
        spatial_i_file = converted["i"]
        stokes_i_error_file = converted["i_error"]
        stokes_i_model_file = converted["i_model"]
    read_cube = partial(_read_cube, cube_chunks=(n_freq, cy, cx))

    stokes_q = read_cube(spatial_q_file)
    stokes_u = read_cube(spatial_u_file)

    # Noise-based types use 1/sigma^2 as their base (uniform_lsq/briggs then apply
    # the geometric lambda^2 factor); per-channel `uniform` deliberately ignores noise.
    if weight_arr is None and weight_type in get_args(NoiseWeightType):
        weight_arr = _weight_arr_from_files(
            stokes_q_file,
            stokes_u_file,
            stokes_q_error_file,
            stokes_u_error_file,
            read_cube,
            target_chunk_mb,
            noise_files_are_weight,
        )

    stokes_i = None
    stokes_i_model = None
    stokes_i_error: NDArray[np.float64] | da.Array | None = None
    if stokes_i_model_file is not None:
        stokes_i_model = read_cube(stokes_i_model_file)
    elif stokes_i_file is not None:
        stokes_i = read_cube(spatial_i_file or stokes_i_file)
        if stokes_i_error_file is not None:
            stokes_i_error = read_cube(stokes_i_error_file)
            if noise_files_are_weight:
                logger.warning(
                    "Interpreting Stokes I error file as weight! Will sqrt & invert"
                )
                stokes_i_error = error_from_weight_cube(stokes_i_error)
        elif estimate_stokes_i_noise:
            # Same reason as the Q/U noise: a read in whole image planes.
            stokes_i_error = estimate_single_stokes_channel_noise(
                _read_channel_planes(stokes_i_file, target_chunk_mb)
            )

    return rmsynth_3d(
        stokes_q=stokes_q,
        stokes_u=stokes_u,
        freq_arr_hz=freq_arr_hz,
        weight_arr=weight_arr,
        lam_sq_0_m2=lam_sq_0_m2,
        phi_max_radm2=phi_max_radm2,
        d_phi_radm2=d_phi_radm2,
        n_samples=n_samples,
        weight_type=weight_type,
        robust=robust,
        stokes_i=stokes_i,
        stokes_i_error=stokes_i_error,
        stokes_i_model=stokes_i_model,
        estimate_stokes_i_noise=estimate_stokes_i_noise,
        fit_order=fit_order,
        fit_function=fit_function,
        stokes_i_snr_cut=stokes_i_snr_cut,
        stokes_i_model_floor_sigma=stokes_i_model_floor_sigma,
        stokes_i_robust_loss=stokes_i_robust_loss,
        stokes_i_f_scale=stokes_i_f_scale,
        stokes_i_weighting=stokes_i_weighting,
        stokes_i_weight_alpha=stokes_i_weight_alpha,
        model_error=model_error,
        n_error_samples=n_error_samples,
        per_pixel_rmsf=per_pixel_rmsf,
        do_fit_rmsf=do_fit_rmsf,
        rmsf_fitting_size=rmsf_fitting_size,
        nufft_nthreads=nufft_nthreads,
        target_chunk_mb=target_chunk_mb,
        log_level=log_level,
    )
