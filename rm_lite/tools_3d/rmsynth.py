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
    FieldSpectrum,
    ModelErrorType,
    RobustLoss,
    StokesIFitOptions,
    alpha_from_model_block,
    coefficient_names,
    field_spectrum,
    finite_error,
    fit_stokes_cube,
    flux_from_terms,
    index_of_field_spectrum,
    pixel_power_law_indices,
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
    WeightAlphaMode,
    WeightType,
    apply_weight_type,
    compute_phi_grid,
    compute_rmsynth_params,
    compute_theoretical_noise,
    derotate_to,
    enough_channels,
    error_from_weight,
    fit_rmsf_widths,
    fwhm_rmsf_of_channels,
    get_fwhm_rmsf,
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


class RMSynth3DResults(NamedTuple):
    """Results of chunked 3D RM-synthesis."""

    fdf_dirty_cube: da.Array
    """Dirty FDF, lazy, (n_phi, ny, nx)"""
    rmsf_arr: NDArray[np.complexfloating]
    """RMSF shared by every pixel, (n_phi_double,)"""
    phi_arr_radm2: NDArray[np.floating]
    """Faraday depths in rad/m^2"""
    phi_double_arr_radm2: NDArray[np.floating]
    """Faraday depths of the RMSF in rad/m^2"""
    fwhm_rmsf_radm2: float
    """RMSF FWHM in rad/m^2, analytic or fitted with `do_fit_rmsf`"""
    fwhm_rmsf_map: da.Array | None
    """Per-pixel RMSF FWHM, (ny, nx), lazy, with `per_pixel_rmsf`: fitted with
    `do_fit_rmsf`, or analytic from `channels_used`. None otherwise"""
    lambda_sq_arr_m2: NDArray[np.floating]
    """Channel lambda^2 in m^2"""
    lam_sq_0_m2: float
    """Reference lambda^2 in m^2; the cube-wide value when per-pixel"""
    lam_sq_0_map: da.Array
    """Reference lambda^2 each pixel was derotated to, (ny, nx)"""
    theoretical_noise: TheoreticalNoise
    """Theoretical FDF noise, a lazy per-pixel map"""
    stokes_i_model_cube: da.Array | None = None
    """Stokes I model, (n_freq, ny, nx); None without Stokes I"""
    stokes_i_model_error_cube: da.Array | None = None
    """1-sigma error on the Stokes I model; None without `model_error`"""
    stokes_i_ref_flux_map: da.Array | None = None
    """Stokes I model at the reference frequency, (ny, nx); NaN where unfitted"""
    stokes_i_alpha_map: da.Array | None = None
    """Stokes I spectral index at the reference frequency, (ny, nx)"""
    stokes_i_alpha_error_map: da.Array | None = None
    """1-sigma error on `stokes_i_alpha_map`; None without `model_error` and a fit"""
    stokes_i_model_order_map: da.Array | None = None
    """Fitted Stokes I polynomial order, (ny, nx); None for a supplied model"""
    stokes_i_coeff_cube: da.Array | None = None
    """Fitted Stokes I terms, (n_coeff, ny, nx), zero past each pixel's order"""
    stokes_i_coeff_error_cube: da.Array | None = None
    """Marginal 1-sigma error on each term, shaped like `stokes_i_coeff_cube`"""
    stokes_i_coeff_names: tuple[str, ...] | None = None
    """Name of each term, see `rm_lite.utils.fitting.coefficient_names`"""
    stokes_i_ref_freq_hz: float | da.Array | None = None
    """Frequency the Stokes I terms are defined at in Hz, a map when per-pixel"""
    rmsf_cube: da.Array | None = None
    """Per-pixel RMSF, (n_phi_double, ny, nx); None without `per_pixel_rmsf`"""
    per_pixel_rmsf: PerPixelRMSF | None = None
    """How RM-CLEAN rebuilds the RMSF per block; set with `rmsf_cube`"""
    stokes_i_weighting: StokesIWeighting | None = None
    """How the weights followed the Stokes I division; None if they did not"""
    stokes_i_weight_alpha: float | NDArray[np.floating] | None = None
    """Spectral index of the weighting power law, a map when per-pixel; None if unused"""
    channels_used: NDArray[np.bool_] | da.Array | None = None
    """Channels the errors count: those with Stokes I in any pixel, (n_freq,), or
    each pixel's, (n_freq, ny, nx), with `per_pixel_rmsf`. None without Stokes I"""


def _compute_global_params(
    freq_arr_hz: NDArray[np.floating],
    weight_summary: WeightSummary,
    fdf_options: FDFOptions,
    channel_mask: NDArray[np.bool_],
) -> RMSynthParams:
    """The Faraday depth grid, lam_sq_0_m2 and weights for the whole cube, from the
    per-channel weights, zero outside `channel_mask`.
    """
    # The globals take the summed channel profile, not the whole array: exact
    # for a weighted mean (the pixel sums factor out) and far cheaper. Per-pixel
    # weights are applied per chunk, in `_weight_arr_for_block`.
    complex_pol_error = error_from_weight(weight_summary.channel_profile)
    complex_pol_arr = np.where(channel_mask, 1.0 + 0.0j, np.nan)

    return compute_rmsynth_params(
        freq_arr_hz=freq_arr_hz,
        complex_pol_arr=complex_pol_arr,
        complex_pol_error=complex_pol_error,
        fdf_options=fdf_options,
    )


class NoiseWeights(NamedTuple):
    """What the theoretical FDF noise follows from, in argument order."""

    complex_pol_error: NDArray[np.complexfloating] | da.Array
    """Q/U error the natural weights imply, broadcastable over the cube"""
    effective_weight: da.Array
    """Per-pixel weights the FDF is really normalised by, shape (n_freq, ny, nx)."""


def noise_weights(
    weight_arr: NDArray[np.floating] | da.Array,
    pol_cube: da.Array,
    rmsynth_params: RMSynthParams,
    fdf_options: FDFOptions,
    noise_weight_arr: NDArray[np.floating] | da.Array | None = None,
    complex_pol_error: NDArray[np.complexfloating] | da.Array | None = None,
) -> NoiseWeights:
    """The error and weights the FDF noise follows from, aligned to `pol_cube`, lazily.

    `noise_weight_arr` is the Q/U inverse variance, when `weight_arr` is not.
    `complex_pol_error`, if given, is the Q/U error itself, Q and U apart.
    """
    aligned = _weight_arr_map_blocks_args(weight_arr, pol_cube)
    if complex_pol_error is None:
        noise_source = weight_arr if noise_weight_arr is None else noise_weight_arr
        noise_aligned = _weight_arr_map_blocks_args(noise_source, pol_cube)
        complex_pol_error = error_from_weight(
            noise_aligned[0] if noise_aligned else noise_source
        )
    else:
        error_aligned = _weight_arr_map_blocks_args(complex_pol_error, pol_cube)
        if error_aligned:
            complex_pol_error = error_aligned[0]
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
    pol_cube: da.Array | None = None,
    stokes_i_model_error_cube: da.Array | None = None,
) -> TheoreticalNoise:
    """Per-pixel FDF noise once Q/U have been divided by a Stokes I model.

    Scales each channel's error by `ref_flux / model`, as the signal is. With a
    model error, the division adds it to the Q/U error (Q/U taken from the
    undivided `pol_cube`), as the 1D tools do. Reads the model cube, so compute
    it with the FDF or the fit runs twice.
    """
    error = weights.complex_pol_error
    if stokes_i_model_error_cube is not None and pol_cube is not None:
        relative = stokes_i_model_error_cube / stokes_i_model_cube
        error = np.hypot(error.real, pol_cube.real * relative) + 1j * np.hypot(
            error.imag, pol_cube.imag * relative
        )
    scaled_error = error * (ref_flux_map[np.newaxis, :, :] / stokes_i_model_cube)
    return compute_theoretical_noise(
        complex_pol_error=scaled_error, weight_arr=weights.effective_weight
    )


class WeightSummary(NamedTuple):
    """A weight array reduced to its channel weighting and whether pixels share it."""

    channel_profile: NDArray[np.floating]
    """The cube's aggregate per-channel weights, shape (n_freq,)."""
    pixels_proportional: bool
    """Whether every pixel weights the channels in the same proportions."""


def _summarise_weight(
    weight_arr: NDArray[Any] | da.Array, rtol: float = 1e-8
) -> WeightSummary:
    """The channel profile of a weight array, and whether its pixels are proportional.

    Proportional weights, such as noise varying across the image but not in
    frequency, give every pixel the same RMSF.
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
    channel_mask: NDArray[np.bool_],
) -> tuple[NDArray[np.complexfloating], float]:
    """The RMSF the whole cube shares, from the per-channel weights of the channels
    in `channel_mask`, and its FWHM."""
    with quiet_logs(log_level):
        rmsf_result = get_rmsf_nufft(
            lambda_sq_arr_m2=rmsynth_params.lambda_sq_arr_m2[channel_mask],
            phi_arr_radm2=rmsynth_params.phi_arr_radm2,
            weight_arr=np.asarray(rmsynth_params.weight_arr)[channel_mask].astype(
                real_dtype(dtype), copy=False
            ),
            lam_sq_0_m2=rmsynth_params.lam_sq_0_m2,
            do_fit_rmsf=fdf_options.do_fit_rmsf,
            do_fit_rmsf_real=fdf_options.do_fit_rmsf_real,
            rmsf_fitting_size=fdf_options.rmsf_fitting_size,
            nthreads=nthreads,
        )
    # RMSFResults.rmsf_cube is annotated NDArray[np.floating] but is complex at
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

    Rows go first, as a full-width chunk is one contiguous read. Never larger than
    the `(cy, cx)` given, so pass the image shape to size a read from scratch.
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
    """Shrink spatial chunks so an FDF chunk fits `target_chunk_mb`.

    An FDF chunk is many times its input chunk, being `n_phi_double` long and
    complex. Rows go first; width is split only where one row is over budget.
    Never grows the chunks.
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
    weight_block: NDArray[np.floating] | None,
    rmsynth_params: RMSynthParams,
    fdf_options: FDFOptions,
) -> NDArray[np.floating]:
    """This chunk's weights, of the requested type. Per-channel weights are used as is."""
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
    weight_block: NDArray[np.floating] | None = None,
    *,
    rmsynth_params: RMSynthParams,
    fdf_options: FDFOptions,
) -> NDArray[np.floating]:
    """The weights each pixel of this chunk is normalised by.

    `_weight_arr_for_block`, zeroed where a pixel has no data, as `rmsynth_nufft`
    uses them. Anything derived from the weights must use these.
    """
    weight_arr = _weight_arr_for_block(block, weight_block, rmsynth_params, fdf_options)
    if np.ndim(weight_arr) == 1:
        weight_arr = np.broadcast_to(weight_arr[:, np.newaxis, np.newaxis], block.shape)
    return np.where(np.isfinite(block), weight_arr, 0.0)


def _lam_sq_0_on_block(
    block: NDArray[np.complexfloating],
    weight_block: NDArray[np.floating] | None = None,
    *,
    rmsynth_params: RMSynthParams,
    fdf_options: FDFOptions,
) -> NDArray[np.floating]:
    """This chunk's per-pixel reference lambda^2, from its own weights."""
    # A channel the pixel does not have cannot pull its reference; this matches
    # the weights `rmsynth_nufft` builds the pixel's own RMSF from.
    weight_arr = _effective_weight_on_block(
        block, weight_block, rmsynth_params=rmsynth_params, fdf_options=fdf_options
    )
    return lam_sq_0_per_pixel(weight_arr, rmsynth_params.lambda_sq_arr_m2)


def _lam_sq_0_map(
    weight_arr: NDArray[np.floating] | da.Array,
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
    weight_block: NDArray[np.floating] | None = None,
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
    weight_block: NDArray[np.floating] | None = None,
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


def _fwhm_rmsf_on_block(
    channel_block: NDArray[np.bool_],
    *,
    lambda_sq_arr_m2: NDArray[np.floating],
    default_radm2: float,
) -> NDArray[np.float64]:
    """Each pixel's analytic RMSF FWHM for one block, from the channels it uses."""
    return fwhm_rmsf_of_channels(lambda_sq_arr_m2, channel_block, default_radm2)


def _fit_rmsf_widths_on_block(
    rmsf_block: NDArray[np.complexfloating],
    fwhm_block: NDArray[np.floating] | None = None,
    *,
    phi_double_arr_radm2: NDArray[np.floating],
    fwhm_rmsf_radm2: float,
    fdf_options: FDFOptions,
    log_level: int,
) -> NDArray[np.float64]:
    """Each pixel's fitted RMSF FWHM for one block, as `get_rmsf_nufft` fits
    one spectrum's, from its own analytic width if given."""
    with quiet_logs(log_level):
        fwhm_arr, _ = fit_rmsf_widths(
            rmsf_block,
            phi_double_arr_radm2=phi_double_arr_radm2,
            fwhm_rmsf_radm2=fwhm_rmsf_radm2 if fwhm_block is None else fwhm_block,
            fitting_size=fdf_options.rmsf_fitting_size,
            fit_real=fdf_options.do_fit_rmsf_real,
        )
    return fwhm_arr


class PerPixelRMSF(NamedTuple):
    """What an RM-CLEAN block needs to build its own RMSF, so the RMSF cube is never held."""

    pol_cube: da.Array
    """Q + iU, chunked as the FDF is."""
    weight_cube: da.Array | None
    """Per-pixel weights aligned to `pol_cube`; None when shared"""
    lam_sq_0_map: da.Array | None
    """Per-pixel reference lambda^2; None unless each pixel has its own"""
    rmsynth_params: RMSynthParams
    fdf_options: FDFOptions
    phi_double_arr_radm2: NDArray[np.floating]
    n_phi_double: int
    nufft_nthreads: int
    log_level: int


def rmsf_block_for_clean(
    pol_block: NDArray[np.complexfloating],
    weight_block: NDArray[np.floating] | None,
    lam_sq_0_block: NDArray[np.floating] | None,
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
    weight_arr: NDArray[np.floating] | da.Array,
    target: da.Array,
) -> tuple[da.Array, ...]:
    """`weight_arr` as a map_blocks argument aligned to `target`, or () for per-channel weights.

    A per-pixel array must be rechunked, as a dask array, so each task gets only
    its own pixels.
    """
    if weight_arr.ndim != 3:
        return ()
    weight_da = (
        weight_arr if isinstance(weight_arr, da.Array) else da.from_array(weight_arr)
    )
    return (weight_da.rechunk({0: -1, 1: target.chunks[1], 2: target.chunks[2]}),)


def _scale_channels(
    weight_arr: NDArray[Any] | da.Array, factor: NDArray[np.floating]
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
    field: FieldSpectrum,
    stokes_i: da.Array,
    stokes_i_error: NDArray[np.floating] | da.Array | None,
    freq_arr_hz: NDArray[np.floating],
    fit_options: StokesIFitOptions,
) -> float | NDArray[np.floating]:
    """The spectral index for the weights: pinned, fitted to the summed Stokes I,
    or fitted to each pixel's, as a (ny, nx) map."""
    if fdf_options.stokes_i_weight_alpha == "per_pixel":
        return pixel_power_law_indices(
            stokes_i, stokes_i_error, freq_arr_hz, fit_options
        )
    if fdf_options.stokes_i_weight_alpha != "auto":
        return float(fdf_options.stokes_i_weight_alpha)
    return index_of_field_spectrum(field, freq_arr_hz, fit_options)


def _scale_by_power_law(
    weight_arr: NDArray[Any] | da.Array,
    freq_arr_hz: NDArray[np.floating],
    alpha: float | NDArray[np.floating],
    chunks: tuple[tuple[int, ...], ...],
) -> NDArray[Any] | da.Array:
    """`weight_arr` times the squared power law, in its own dtype; a lazy cube
    when each pixel has its own index."""
    if np.ndim(alpha) == 0:
        return _scale_channels(
            weight_arr, stokes_i_template(freq_arr_hz, float(alpha)) ** 2
        )
    alpha_map = da.from_array(np.asarray(alpha), chunks=chunks[1:])
    # nu over the band's log-centre, as `stokes_i_template`
    ratio = stokes_i_template(freq_arr_hz, 1.0)[:, np.newaxis, np.newaxis]
    if weight_arr.ndim == 1:
        weight_arr = np.asarray(weight_arr)[:, np.newaxis, np.newaxis]
    return (weight_arr * ratio ** (2 * alpha_map[np.newaxis])).astype(weight_arr.dtype)


def _warn_of_dropped_planes(
    has_stokes_i: NDArray[np.bool_], channel_profile: NDArray[np.floating]
) -> None:
    """Warn of weighted channels in which no pixel has Stokes I."""
    n_dropped = int((~has_stokes_i & (channel_profile > 0)).sum())
    if n_dropped:
        logger.warning(
            f"Dropped {n_dropped} of {has_stokes_i.size} channels, without finite "
            "Stokes I in any pixel."
        )


def rmsynth_3d(
    stokes_q: da.Array,
    stokes_u: da.Array,
    freq_arr_hz: NDArray[np.floating],
    weight_arr: NDArray[np.floating] | da.Array | None = None,
    lam_sq_0_m2: float | LamSq0Mode = "auto",
    phi_max_radm2: float | None = None,
    d_phi_radm2: float | None = None,
    n_samples: float | None = 10.0,
    weight_type: WeightType = "variance",
    robust: float | None = None,
    complex_pol_error: NDArray[np.complexfloating] | da.Array | None = None,
    stokes_i: da.Array | None = None,
    stokes_i_error: NDArray[np.floating] | da.Array | None = None,
    stokes_i_model: da.Array | None = None,
    stokes_i_model_error: NDArray[np.floating] | da.Array | None = None,
    estimate_stokes_i_noise: bool = False,
    fit_order: int = 2,
    fit_function: Literal["log", "linear"] = "log",
    stokes_i_snr_cut: float | None = 5.0,
    stokes_i_model_floor_sigma: float = 0.01,
    stokes_i_robust_loss: RobustLoss = "cauchy",
    stokes_i_f_scale: float = 3.0,
    stokes_i_weighting: StokesIWeighting | None = "global",
    stokes_i_weight_alpha: float | WeightAlphaMode = "auto",
    model_error: ModelErrorType | None = None,
    n_error_samples: int = 1000,
    per_pixel_rmsf: bool = False,
    do_fit_rmsf: bool = False,
    do_fit_rmsf_real: bool = False,
    rmsf_fitting_size: float = 1.25,
    nufft_nthreads: int = 1,
    target_chunk_mb: float = 256,
    log_level: int = logging.WARNING,
) -> RMSynth3DResults:
    """Run RM-synthesis on chunked Stokes Q/U cubes.

    With a Stokes I cube or model, Q/U are divided by a per-pixel Stokes I model
    and the FDF is scaled to flux at the reference frequency; otherwise it stays
    in Q/U flux.

    Each pixel's Q/U channels without finite Stokes I and error, or a finite
    supplied model, are dropped. A channel no pixel has Stokes I in is left out of
    the shared reference and RMSF too, with a warning. Where only some pixels lack
    it, treat it as different flagging: see `per_pixel_rmsf`.

    Args:
        stokes_q (da.Array): Stokes Q, (n_freq, ny, nx), chunked spatially only.
            Its dtype sets the precision: float32 gives a complex64 FDF.
        stokes_u (da.Array): Stokes U, shaped and chunked like `stokes_q`.
        freq_arr_hz (NDArray[np.floating]): Frequencies in Hz.
        weight_arr (NDArray[np.floating] | da.Array | None, optional): Weights,
            (n_freq,) or (n_freq, ny, nx). Defaults to uniform.
        lam_sq_0_m2 (float | LamSq0Mode, optional): Reference lambda^2 in m^2, or
            "auto" for the weighted mean, or "per_pixel" for each pixel's own.
            Defaults to "auto".
        phi_max_radm2 (float | None, optional): Maximum Faraday depth. Defaults to None.
        d_phi_radm2 (float | None, optional): Faraday depth spacing. Defaults to None.
        n_samples (float | None, optional): Samples across the RMSF. Defaults to 10.0.
        weight_type (WeightType, optional): "variance" (1/sigma^2), "uniform",
            "uniform_lsq" (equal per lambda^2, narrows the RMSF) or "briggs".
            Defaults to "variance".
        robust (float | None, optional): Briggs robust parameter, for "briggs".
            Defaults to None.
        complex_pol_error (NDArray[np.complexfloating] | da.Array | None, optional):
            Q + iU error, (n_freq,) or (n_freq, ny, nx), for the theoretical noise,
            keeping Q and U apart. Defaults to the error `weight_arr` implies.
        stokes_i (da.Array | None, optional): Stokes I cube to fit per pixel.
            Channels without it are dropped. Defaults to None.
        stokes_i_error (NDArray[np.floating] | da.Array | None, optional): Stokes I
            error, (n_freq,) or (n_freq, ny, nx), to weight the fit and measure
            SNR. Defaults to None.
        stokes_i_model (da.Array | None, optional): Stokes I model cube, used as
            given in place of `stokes_i`. Defaults to None.
        stokes_i_model_error (NDArray[np.floating] | da.Array | None, optional):
            Error on `stokes_i_model`, (n_freq,) or (n_freq, ny, nx), added to the
            Q/U errors. Defaults to None.
        estimate_stokes_i_noise (bool, optional): Estimate a per-channel error from
            `stokes_i` when none is given. Defaults to False.
        fit_order (int, optional): Stokes I fit order; negative picks the best
            order up to it by AIC. Defaults to 2.
        fit_function ("log", "linear", optional): Power law or polynomial.
            Defaults to "log".
        stokes_i_snr_cut (float | None, optional): Pixels below this band-averaged
            Stokes I SNR are not fitted and their FDF is NaN. Needs a Stokes I
            error. None fits every pixel. Defaults to 5.0.
        stokes_i_model_floor_sigma (float, optional): Blank a pixel whose model
            dips this many sigma below its Stokes I noise. 0 disables.
            Defaults to 0.01.
        stokes_i_robust_loss (RobustLoss, optional): "cauchy" to downweight
            channels far from the model; "linear" for plain least squares, which
            is used anyway without an error. Defaults to "cauchy".
        stokes_i_f_scale (float, optional): Sigma beyond which a channel is
            downweighted. Defaults to 3.0.
        stokes_i_weighting ("global", "per_pixel", None, optional): Dividing by
            Stokes I scales the Q/U errors, so the weights follow it. "global" uses
            one power law for the field, giving one RMSF; "per_pixel" uses each
            pixel's model, most sensitive but with an RMSF that varies with
            spectral index; None keeps 1/sigma^2. Defaults to "global".
        stokes_i_weight_alpha (float | WeightAlphaMode, optional): Spectral index
            the weights start from, "auto" to fit the field-averaged Stokes I, or
            "per_pixel" to fit each pixel above `stokes_i_snr_cut`, which gives
            each its own RMSF. Pin it to share one RMSF between fields.
            Defaults to "auto".
        model_error ("monte_carlo" | "linear" | None, optional): Also propagate the
            fit covariance to a model error cube and alpha error map.
            Defaults to None.
        n_error_samples (int, optional): Draws for "monte_carlo". Defaults to 1000.
        per_pixel_rmsf (bool, optional): Also return a per-pixel RMSF cube. Only
            needed when pixels have different channels flagged, or without Stokes I,
            that `weight_arr` does not show; it costs `2 * n_phi_double / n_phi`
            times the FDF cube. RM-CLEAN builds its own. Defaults to False.
        do_fit_rmsf (bool, optional): Fit the RMSF main lobe for
            `fwhm_rmsf_radm2`, rather than the analytic 3.8 / (lambda^2 range).
            With `per_pixel_rmsf`, each pixel's is fitted too, into
            `fwhm_rmsf_map`. Defaults to False.
        do_fit_rmsf_real (bool, optional): Fit only the real part of the RMSF.
            Defaults to False.
        rmsf_fitting_size (float, optional): Fit window in analytic FWHMs.
            Defaults to 1.25.
        nufft_nthreads (int, optional): finufft threads per chunk. Leave at 1 so
            dask runs chunks in parallel; 0 uses every core. Defaults to 1.
        target_chunk_mb (float, optional): Target size of one FDF chunk in MB.
            Defaults to 256.
        log_level (int, optional): `rm_lite` log level while chunks run.
            Defaults to WARNING.

    Returns:
        RMSynth3DResults: The lazy FDF cube, the shared RMSF and parameters, and
            with Stokes I its model, maps and terms.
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
        do_fit_rmsf_real=do_fit_rmsf_real,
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
    weight_alpha: float | NDArray[np.floating] | None = None
    has_stokes_i = np.ones(n_freq, dtype=bool)
    if stokes_i_source is not None:
        if (
            weighting is not None
            and fdf_options.stokes_i_weight_alpha == "per_pixel"
            and stokes_i_model is None
            and stokes_i_error is None
            and estimate_stokes_i_noise
        ):
            # The per-pixel index needs the noise for its SNR cut
            stokes_i_error = estimate_single_stokes_channel_noise(
                cast(da.Array, stokes_i_source.rechunk(stokes_q.chunks))
            )
        field = field_spectrum(
            stokes_i_source, stokes_i_error if stokes_i_model is None else None
        )
        has_stokes_i = np.isfinite(field.mean)
    if stokes_i_source is not None and weighting is not None:
        weight_alpha = _stokes_i_weight_alpha(
            fdf_options,
            field,
            stokes_i_source,
            stokes_i_error if stokes_i_model is None else None,
            freq_arr_hz,
            fit_options,
        )
        # The field-wide shape sets the weights up to the fit, so lam_sq_0_m2 and
        # the Stokes I reference frequency follow them in either mode.
        weight_arr = _scale_by_power_law(
            weight_arr, freq_arr_hz, weight_alpha, stokes_q.chunks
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
            "per_pixel_rmsf=True where that does not hold, as in a partly blanked "
            "mosaic, whose edge pixels only some sub-bands cover."
        )
    _warn_of_dropped_planes(has_stokes_i, weight_summary.channel_profile)
    has_stokes_i = enough_channels(has_stokes_i)
    rmsynth_params = _compute_global_params(
        freq_arr_hz=freq_arr_hz,
        weight_summary=weight_summary,
        fdf_options=fdf_options,
        channel_mask=has_stokes_i,
    )
    n_phi = rmsynth_params.phi_arr_radm2.shape[0]
    phi_double_arr_radm2 = make_double_phi_arr(rmsynth_params.phi_arr_radm2)
    n_phi_double = phi_double_arr_radm2.shape[0]
    fdf_dtype = complex_dtype(np.result_type(stokes_q.dtype, stokes_u.dtype))
    rmsf_arr, fwhm_rmsf_radm2 = _shared_rmsf(
        rmsynth_params,
        fdf_options,
        nufft_nthreads,
        log_level,
        fdf_dtype,
        has_stokes_i,
    )

    stokes_q, stokes_u = _match_chunks_to_fdf(
        stokes_q, stokes_u, n_phi_double, fdf_dtype, target_chunk_mb
    )

    pol_cube = stokes_q + 1j * stokes_u
    channels_used: NDArray[np.bool_] | da.Array | None = None
    if stokes_i_source is not None:
        stokes_i_source = cast(da.Array, stokes_i_source.rechunk(stokes_q.chunks))
        pixel_has_stokes_i = da.isfinite(stokes_i_source)
        if stokes_i_model is None and stokes_i_error is not None:
            if np.ndim(stokes_i_error) == 3:
                stokes_i_error = da.asarray(stokes_i_error).rechunk(stokes_q.chunks)
            pixel_has_stokes_i = pixel_has_stokes_i & finite_error(stokes_i_error)
        # Before the reference is taken, so it follows the channels that are left
        pol_cube = da.where(pixel_has_stokes_i, pol_cube, np.nan).astype(pol_cube.dtype)
        if not per_pixel_rmsf:
            channels_used = has_stokes_i
        elif stokes_i_model is not None:
            channels_used = pixel_has_stokes_i
        else:
            channels_used = da.isfinite(pol_cube)
    data_pol_cube = pol_cube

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
        stokes_i_model_cube = cast(da.Array, stokes_i_source)
        if stokes_i_model_error is not None:
            given_error = da.asarray(stokes_i_model_error)
            if given_error.ndim == 1:
                given_error = given_error[:, np.newaxis, np.newaxis]
            stokes_i_model_error_cube = da.broadcast_to(
                given_error, stokes_i_model_cube.shape
            ).rechunk(stokes_q.chunks)
        alpha_map = da.map_blocks(
            alpha_from_model_block,
            stokes_i_model_cube,
            drop_axis=0,
            dtype=np.float64,
            freq_arr_hz=freq_arr_hz,
            ref_freq_hz=ref_freq_hz,
        )
        ref_flux_map = da.map_blocks(
            ref_flux_from_block,
            stokes_i_model_cube,
            drop_axis=0,
            dtype=np.float64,
            freq_arr_hz=freq_arr_hz,
            ref_freq_hz=ref_freq_hz,
        )
    elif stokes_i is not None:
        stokes_i = cast(da.Array, stokes_i_source)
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
        ref_flux_map = flux_from_terms(coeff_cube, fit_function)

    if stokes_i_model_cube is not None:
        # The fit runs in double precision; only what it hands back follows the
        # cube's, so dividing Q/U by it cannot quietly promote the FDF.
        model_dtype = real_dtype(fdf_dtype)
        stokes_i_model_cube = stokes_i_model_cube.astype(model_dtype)
        if stokes_i_model_error_cube is not None:
            stokes_i_model_error_cube = stokes_i_model_error_cube.astype(model_dtype)
        pol_cube = divide_quiet(pol_cube, stokes_i_model_cube)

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
        weight_arr,
        pol_cube,
        rmsynth_params,
        fdf_options,
        noise_weight_arr,
        complex_pol_error,
    )
    if stokes_i_model_cube is not None and ref_flux_map is not None:
        theoretical_noise = fractional_theoretical_noise(
            weights=weights,
            stokes_i_model_cube=stokes_i_model_cube,
            ref_flux_map=ref_flux_map,
            pol_cube=data_pol_cube,
            stokes_i_model_error_cube=stokes_i_model_error_cube,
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
    fwhm_rmsf_map: da.Array | None = None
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
        analytic_radm2 = get_fwhm_rmsf(rmsynth_params.lambda_sq_arr_m2)[0]
        if channels_used is not None:
            fwhm_rmsf_map = da.map_blocks(
                _fwhm_rmsf_on_block,
                channels_used,
                drop_axis=0,
                dtype=np.float64,
                lambda_sq_arr_m2=rmsynth_params.lambda_sq_arr_m2,
                default_radm2=analytic_radm2,
            )
        if do_fit_rmsf:
            # Each pixel's RMSF at its own reference, as 1D fits each spectrum's,
            # from the same analytic first guess
            fwhm_rmsf_map = da.map_blocks(
                _fit_rmsf_widths_on_block,
                rmsf_cube,
                *(() if fwhm_rmsf_map is None else (fwhm_rmsf_map,)),
                drop_axis=0,
                dtype=np.float64,
                phi_double_arr_radm2=phi_double_arr_radm2,
                fwhm_rmsf_radm2=analytic_radm2,
                fdf_options=fdf_options,
                log_level=log_level,
            )

    return RMSynth3DResults(
        fdf_dirty_cube=fdf_dirty_cube,
        rmsf_arr=rmsf_arr,
        phi_arr_radm2=rmsynth_params.phi_arr_radm2,
        phi_double_arr_radm2=phi_double_arr_radm2,
        fwhm_rmsf_radm2=fwhm_rmsf_radm2,
        fwhm_rmsf_map=fwhm_rmsf_map,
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
        channels_used=channels_used,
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


def _freq_arr_hz(header: fits.Header, n_freq: int) -> NDArray[np.floating]:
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
) -> NDArray[np.floating] | da.Array:
    """`rmsynth_3d`'s weights: per-pixel from error cubes, or per-channel from the
    Q/U noise. `noise_files_are_weight` takes the cubes as weights.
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
    """Copy each cube to a zarr store beside it, `cube.fits` to `cube.zarr`, chunked for the FDF.

    Rewritten every run, so a store never goes stale. To keep stores, convert with
    `dafits.zarr.fits_to_zarr` and pass them in.

    Returns:
        tuple[dict[str, Path | None], tuple[int, int]]: The stores, and their
        `(cy, cx)` chunks.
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
    weight_arr: NDArray[np.floating] | da.Array | None = None,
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
    stokes_i_weight_alpha: float | WeightAlphaMode = "auto",
    model_error: ModelErrorType | None = None,
    n_error_samples: int = 1000,
    per_pixel_rmsf: bool = False,
    do_fit_rmsf: bool = False,
    do_fit_rmsf_real: bool = False,
    rmsf_fitting_size: float = 1.25,
    nufft_nthreads: int = 1,
    target_chunk_mb: float = 256,
    convert_to_zarr: bool = False,
    log_level: int = logging.WARNING,
) -> RMSynth3DResults:
    """Run `rmsynth_3d` on Stokes Q/U cubes on disk.

    Needs the `io` extra. Reads FITS cubes, or zarr stores from
    `dafits.zarr.fits_to_zarr`, dropping length-1 axes. Frequencies come from the
    Stokes Q header, and without `weight_arr` the weights from the cube noise
    (`rm_lite.utils.noise.estimate_channel_noise_mad`). A zarr store is read at
    its own chunks, so it avoids FITS's full-width reads on a wide cube.

    Args:
        stokes_q_file (str | Path): Stokes Q cube.
        stokes_u_file (str | Path): Stokes U cube.
        stokes_q_error_file (str | Path | None, optional): Stokes Q error cube.
        stokes_u_error_file (str | Path | None, optional): Stokes U error cube.
        noise_files_are_weight (bool): Take the error cubes as weights.
        weight_arr (NDArray[np.floating] | da.Array | None, optional): Weights.
            Defaults to an estimate from the cube noise.
        stokes_i_file (str | Path | None, optional): Stokes I cube to fit.
            Defaults to None.
        stokes_i_error_file (str | Path | None, optional): Stokes I error cube.
            Defaults to None.
        stokes_i_model_file (str | Path | None, optional): Stokes I model cube,
            used in place of `stokes_i_file`. Defaults to None.
        convert_to_zarr (bool, optional): Copy each cube to a zarr store beside
            it first, `cube.fits` to `cube.zarr`. Worth it when the chunks split
            the image width. Defaults to False.
        lam_sq_0_m2, phi_max_radm2, d_phi_radm2, n_samples, weight_type, robust,
            estimate_stokes_i_noise, fit_order, fit_function, stokes_i_snr_cut,
            stokes_i_model_floor_sigma, stokes_i_robust_loss, stokes_i_f_scale,
            stokes_i_weighting, stokes_i_weight_alpha, model_error,
            n_error_samples, per_pixel_rmsf, do_fit_rmsf, do_fit_rmsf_real,
            rmsf_fitting_size, nufft_nthreads, target_chunk_mb, log_level: See `rmsynth_3d`.

    Returns:
        RMSynth3DResults: As `rmsynth_3d`.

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
    stokes_i_error: NDArray[np.floating] | da.Array | None = None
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
        do_fit_rmsf_real=do_fit_rmsf_real,
        rmsf_fitting_size=rmsf_fitting_size,
        nufft_nthreads=nufft_nthreads,
        target_chunk_mb=target_chunk_mb,
        log_level=log_level,
    )
