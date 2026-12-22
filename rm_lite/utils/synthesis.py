"""RM-synthesis utils"""

from __future__ import annotations

import logging
import time
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import (
    Any,
    Literal,
    NamedTuple,
    TypeAlias,
    TypeVar,
    cast,
    get_args,
)

import dask.array as da
import finufft
import numpy as np
import polars as pl
from astropy.constants import c as speed_of_light
from astropy.stats import mad_std
from numpy.typing import NDArray
from scipy import ndimage
from tqdm.auto import trange

from rm_lite.utils.arrays import (
    arange,
    broadcast_over_channels,
    complex_dtype,
    float_if_scalar,
    interp_rows,
    nd_to_two_d,
    real_dtype,
    two_d_to_nd,
    zero_nonfinite,
)
from rm_lite.utils.fitting import (
    FitResult,
    StokesIFitOptions,
    check_snr_cut_has_error,
    fit_rmsf,
    fit_sampled_peak,
    fit_stokes_i_model,
    flat_fit_result,
    flat_model_value,
    gaussian_integrand,
    model_is_usable,
    model_noise_floor,
    stokes_i_model_error,
)
from rm_lite.utils.logging import TqdmToLogger, logger
from rm_lite.utils.spectra import faraday_simple_spectrum


class FWHM(NamedTuple):
    fwhm_rmsf_radm2: float
    """The FWHM of the RMSF main lobe"""
    d_lambda_sq_rms_m2: float
    """The RMS spacing between lambda^2 samples"""
    lambda_sq_range_m2: float
    """The range of lambda^2 values"""


class RMsynthResults(NamedTuple):
    """Results of the RM-synthesis calculation"""

    fdf_dirty_cube: NDArray[np.floating]
    """The Faraday dispersion function cube"""
    lam_sq_0_m2: float
    """The reference lambda^2 value"""


class RMSFResults(NamedTuple):
    """Results of the RMSF calculation"""

    rmsf_cube: NDArray[np.floating]
    """The RMSF cube"""
    phi_double_arr_radm2: NDArray[np.floating]
    """The (double length) Faraday depth array"""
    fwhm_rmsf_arr: NDArray[np.floating]
    """The FWHM of the RMSF main lobe"""
    fit_status_arr: NDArray[np.floating]
    """The status of the RMSF fit"""


class StokesData(NamedTuple):
    """Stokes parameters and errors"""

    complex_pol_arr: NDArray[np.complexfloating]
    """ Stokes Q and U array """
    complex_pol_error: NDArray[np.complexfloating]
    """ Stokes Q and U error array """
    freq_arr_hz: NDArray[np.floating]
    """ Frequency array in Hz """
    stokes_i_arr: NDArray[np.floating] | None = None
    """ Stokes I array """
    stokes_i_error_arr: NDArray[np.floating] | None = None
    """ Stokes I error array """
    stokes_i_model_arr: NDArray[np.floating] | None = None
    """ Stokes I model array """
    stokes_i_model_error: NDArray[np.floating] | None = None
    """ Stokes I model error array """


class FractionalSpectra(NamedTuple):
    stokes_data: StokesData
    fit_result: FitResult | None
    no_nan_idx: NDArray[np.bool_]


class TheoreticalNoise(NamedTuple):
    """Theoretical noise of the FDF.

    A float per field for a per-channel weight array; an (ny, nx) map, possibly
    lazy, when the weights vary per pixel.
    """

    fdf_error_noise: float | NDArray[np.floating] | da.Array
    """Theoretical noise of the FDF"""
    fdf_q_noise: float | NDArray[np.floating] | da.Array
    """Theoretical noise of the real FDF"""
    fdf_u_noise: float | NDArray[np.floating] | da.Array
    """Theoretical noise of the imaginary FDF"""


LamSq0Mode: TypeAlias = Literal["auto", "per_pixel"]
""" How to pick the reference lambda^2: one weighted mean for the whole dataset,
or each pixel's own (B&dB 2005 eq. 32, whose criterion is per pixel whenever the
weights are). """

FDFUnits: TypeAlias = Literal["per_rmsf", "integrated"]
"""Amplitude units of an FDF: RM-synthesis output is per RMSF, a CLEAN component
model is already integrated (each component is a flux)."""

NoiseWeightType: TypeAlias = Literal["variance", "natural", "uniform_lsq", "briggs"]
""" Weight types built on the Q/U noise, so the only ones the Stokes I
weighting can change. """

WeightType: TypeAlias = Literal[NoiseWeightType, "uniform"]
""" RM-synthesis weighting: `variance`/`natural` (1/sigma^2, equivalent),
`uniform` (equal per channel), `uniform_lsq` (equal per lambda^2 interval,
narrows the RMSF), `briggs` (robust interpolation between natural and
uniform_lsq, needs `robust`). """

StokesIWeighting: TypeAlias = Literal["global", "per_pixel"]
""" How the noise-based weights follow the Stokes I division: `global` scales
every pixel's weights by one field-wide spectrum, `per_pixel` by each pixel's own
model. """

WeightAlphaMode: TypeAlias = Literal["auto", "per_pixel"]
""" How to pick the power-law index the Stokes I weights start from: one fitted
to the field's mean Stokes I, or one fitted to each pixel's own. """


@dataclass(frozen=True, kw_only=True, slots=True)
class FDFOptions:
    """Options for RM-synthesis, shared by the 1D and 3D tools"""

    phi_max_radm2: float | None = None
    """ Maximum Faraday depth """
    d_phi_radm2: float | None = None
    """ Faraday depth resolution """
    n_samples: float | None = 10.0
    """ Number of samples """
    weight_type: WeightType = "variance"
    """ Weight type """
    robust: float | None = None
    """ Briggs robust parameter (required for weight_type='briggs') """
    do_fit_rmsf: bool = False
    """ Fit RMSF """
    do_fit_rmsf_real: bool = False
    """ Fit real part of the RMSF """
    rmsf_fitting_size: float = 1.25
    """ Width of the RMSF fit window in analytic FWHMs, cut at the main lobe """
    lam_sq_0_m2: float | LamSq0Mode = "auto"
    """Reference lambda^2 in m^2, or "auto"/"per_pixel" to derive one"""
    stokes_i_weighting: StokesIWeighting | None = "global"
    """How weights follow the Stokes I division; None keeps 1/sigma^2"""
    stokes_i_weight_alpha: float | WeightAlphaMode = "auto"
    """Spectral index the Stokes I weights start from, or "auto"/"per_pixel" to fit it"""

    def __post_init__(self) -> None:
        if isinstance(self.lam_sq_0_m2, str):
            if self.lam_sq_0_m2 not in get_args(LamSq0Mode):
                msg = (
                    "lam_sq_0_m2 must be a value in m^2 or one of "
                    f"{get_args(LamSq0Mode)}, got {self.lam_sq_0_m2!r}."
                )
                raise ValueError(msg)
        elif not np.isfinite(self.lam_sq_0_m2) or self.lam_sq_0_m2 <= 0:
            msg = f"A given lam_sq_0_m2 must be finite and > 0, got {self.lam_sq_0_m2}."
            raise ValueError(msg)
        if self.weight_type not in get_args(WeightType):
            msg = (
                f"weight_type must be one of {get_args(WeightType)}, "
                f"got {self.weight_type!r}."
            )
            raise ValueError(msg)
        if self.weight_type == "briggs" and self.robust is None:
            msg = "weight_type='briggs' requires a `robust` parameter."
            raise ValueError(msg)
        if self.stokes_i_weighting not in (*get_args(StokesIWeighting), None):
            msg = (
                f"stokes_i_weighting must be one of {get_args(StokesIWeighting)} "
                f"or None, got {self.stokes_i_weighting!r}."
            )
            raise ValueError(msg)
        if (
            self.stokes_i_weighting == "per_pixel"
            and self.lam_sq_0_m2 == "per_pixel"
            and self.stokes_i_weight_alpha != "per_pixel"
        ):
            # A per-pixel reference is taken from the weights before the Stokes I
            # fit, so it could not follow weights that come from the fit. With
            # each pixel's own power law it follows that, as in 1D.
            msg = (
                "stokes_i_weighting='per_pixel' and lam_sq_0_m2='per_pixel' need "
                "stokes_i_weight_alpha='per_pixel'."
            )
            raise ValueError(msg)
        alpha = self.stokes_i_weight_alpha
        bad_alpha = (
            alpha not in get_args(WeightAlphaMode)
            if isinstance(alpha, str)
            else not np.isfinite(alpha)
        )
        if bad_alpha:
            msg = (
                f"stokes_i_weight_alpha must be one of {get_args(WeightAlphaMode)} "
                f"or a finite value, got {self.stokes_i_weight_alpha!r}."
            )
            raise ValueError(msg)
        if self.d_phi_radm2 is None and self.n_samples is None:
            msg = "Either d_phi_radm2 or n_samples must be provided."
            raise ValueError(msg)
        for name in ("phi_max_radm2", "d_phi_radm2", "n_samples", "rmsf_fitting_size"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                msg = f"{name} must be positive, got {value}."
                raise ValueError(msg)


def calc_mom2_fdf(
    complex_fdf_arr: NDArray[np.complexfloating], phi_arr_radm2: NDArray[np.floating]
) -> float:
    """
    Calculate the 2nd moment of the polarised intensity FDF. Can be applied to
    a clean component spectrum or a standard FDF
    """

    phi_weights = np.sum(np.abs(complex_fdf_arr))
    phi_mean = np.sum(phi_arr_radm2 * np.abs(complex_fdf_arr)) / phi_weights
    return float(
        np.sqrt(
            np.sum(np.power((phi_arr_radm2 - phi_mean), 2.0) * np.abs(complex_fdf_arr))
            / phi_weights
        )
    )


def validate_phi_arr(
    complex_fdf_arr: NDArray[np.complexfloating] | NDArray[np.floating],
    phi_arr_radm2: NDArray[np.floating],
    axis: int,
) -> NDArray[np.floating]:
    """`phi_arr_radm2` as float64, checked against the FDF's Faraday depth axis."""
    phi_arr_radm2 = np.asarray(phi_arr_radm2, dtype=np.float64)
    if phi_arr_radm2.ndim != 1 or phi_arr_radm2.shape[0] < 2:
        msg = "`phi_arr_radm2` must be 1D with at least two samples."
        raise ValueError(msg)
    if complex_fdf_arr.shape[axis] != phi_arr_radm2.shape[0]:
        msg = (
            f"Axis {axis} of the FDF has length {complex_fdf_arr.shape[axis]}, "
            f"but `phi_arr_radm2` has length {phi_arr_radm2.shape[0]}."
        )
        raise ValueError(msg)
    return phi_arr_radm2


class FaradayMoments(NamedTuple):
    """Moments of the Faraday depth spectrum, with errors.

    Every field is shaped like the input FDF with the Faraday depth axis
    reduced away: a scalar for one sightline, a map for a cube.
    """

    mom0: NDArray[np.floating]
    """Zeroth moment, total polarised intensity in flux units"""
    mom0_debias: NDArray[np.floating]
    """`mom0` less the noise's own contribution; NaN without `fdf_error`"""
    mom0_error: NDArray[np.floating]
    """1-sigma error on `mom0`; NaN without `fdf_error`"""
    mom1: NDArray[np.floating]
    """First moment: intensity-weighted mean Faraday depth in rad/m^2"""
    mom1_error: NDArray[np.floating]
    """1-sigma error on `mom1` in rad/m^2; NaN without `fdf_error`"""
    mom2: NDArray[np.floating]
    """Second moment: intensity-weighted Faraday depth dispersion in rad/m^2"""
    mom2_error: NDArray[np.floating]
    """1-sigma error on `mom2` in rad/m^2; NaN without `fdf_error`"""
    pi_lam_sq_0: NDArray[np.floating]
    """`|sum(FDF)|` on the `mom0` scale; NaN for real input"""
    pi_lam_sq_0_debias: NDArray[np.floating]
    """`pi_lam_sq_0` corrected for polarisation bias; NaN without `fdf_error`"""
    pi_lam_sq_0_error: NDArray[np.floating]
    """1-sigma error on `pi_lam_sq_0`; NaN without `fdf_error`"""
    pa_lam_sq_0: NDArray[np.floating]
    """Polarisation angle of `pi_lam_sq_0` in degrees. NaN for real input"""
    pa_lam_sq_0_error: NDArray[np.floating]
    """1-sigma error on `pa_lam_sq_0` in degrees; NaN without `fdf_error`"""


def _require_single_chunk_on_axis(arr: Any, axis: int, reason: str) -> None:
    """Raise if `arr` is a dask array with more than one chunk along `axis`.

    A median reduction across the Faraday depth axis is not supported by dask.
    """
    if hasattr(arr, "chunks") and len(arr.chunks[axis]) != 1:
        msg = (
            f"The Faraday depth axis must be a single chunk {reason}. "
            f"Rechunk with e.g. `.rechunk({{{axis}: -1}})`."
        )
        raise ValueError(msg)


def coherent_polarisation(
    complex_fdf_arr: NDArray[np.complexfloating] | NDArray[np.floating],
    valid: NDArray[np.bool_],
    axis: int,
    scale: float | NDArray[np.floating],
    nan_like: NDArray[np.floating],
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """`|sum(FDF)|` and its polarisation angle, scaled to the `mom0` units.

    Real input carries no phase, so both are NaN.
    """
    if not np.iscomplexobj(complex_fdf_arr):
        return nan_like * np.nan, nan_like * np.nan
    # Keeping the phase makes this exactly `sum_k P_k exp(2i(psi_k + phi_k
    # lam_sq_0))` on a deconvolved FDF: the polarisation at lam_sq_0.
    total = (
        np.squeeze(
            np.sum(np.where(valid, complex_fdf_arr, 0), axis=axis, keepdims=True),
            axis=axis,
        )
        * scale
    )
    return np.abs(total), polarisation_angle_deg(total)


def weighted_moment_error(
    fdf_error: float | NDArray[np.floating],
    deviation_sq_sum: NDArray[np.floating],
    weight_sum: NDArray[np.floating],
    n_correlated: float | NDArray[np.floating],
) -> NDArray[np.floating]:
    """1-sigma error on a weight-normalised sum of squared deviations.

    `n_correlated` is how many samples the noise is correlated over, so an
    independent-sample sum can be scaled up to the real covariance.
    """
    return fdf_error * np.sqrt(n_correlated * deviation_sq_sum) / weight_sum


def calc_faraday_moments(
    complex_fdf_arr: NDArray[np.complexfloating] | NDArray[np.floating],
    phi_arr_radm2: NDArray[np.floating],
    fwhm_rmsf_radm2: float | NDArray[np.floating],
    fdf_units: FDFUnits,
    axis: int = 0,
    fdf_error: float | NDArray[np.floating] | None = None,
    threshold: float | NDArray[np.floating] | None = None,
    auto_threshold_sigma: float | None = None,
    debias: bool = False,
    lam_sq_0_m2: float | None = None,
    debias_filter_size: int = 5,
    min_weight_fraction: float | None = None,
) -> FaradayMoments:
    """Zeroth, first and second Faraday moments of an FDF.

    mom0 is in flux units: an unresolved component of peak amplitude P gives
    `mom0 = P`. Complex input is reduced with `np.abs`; real input, such as the
    signed output of `debias_fdf`, is used as is, so noise does not build up a
    positive floor. Works on numpy or dask arrays of any shape; for dask the
    Faraday depth axis must be one chunk.

    Errors propagate `fdf_error` to first order, scaled by
    `fwhm_rmsf_radm2 / delta_phi` for the noise correlated over one RMSF. They are
    good to ~20% where there is signal, and ~1.5x conservative over the whole grid.

    Args:
        complex_fdf_arr (NDArray[np.complexfloating]): Complex (or real) FDF.
        phi_arr_radm2 (NDArray[np.floating]): Uniformly spaced Faraday depths in rad/m^2.
        fwhm_rmsf_radm2 (float | NDArray[np.floating]): RMSF FWHM in rad/m^2, a
            scalar or broadcastable against the FDF without its Faraday axis.
        fdf_units (FDFUnits): `"per_rmsf"` for an FDF, `"integrated"` for a CLEAN
            component model.
        axis (int, optional): Faraday depth axis. Defaults to 0.
        fdf_error (float | NDArray[np.floating] | None, optional): 1-sigma FDF
            noise. Errors and debiased fields are NaN without it. Defaults to None.
        threshold (float | None, optional): Leave out amplitudes below this.
            Defaults to None.
        auto_threshold_sigma (float | None, optional): Leave out amplitudes below
            this many times each spectrum's `mad_std` noise. Not with `threshold`.
            Defaults to None.
        debias (bool, optional): Debias with `debias_fdf` first. Needs complex
            input with a spatial axis and `lam_sq_0_m2`, and no threshold.
            Defaults to False.
        lam_sq_0_m2 (float | None, optional): Reference lambda^2 for `debias_fdf`.
            Defaults to None.
        debias_filter_size (int, optional): Median filter size for `debias_fdf`.
            Defaults to 5.
        min_weight_fraction (float | None, optional): For signed input, NaN mom1
            and mom2 where `|sum(amp)|` is below this fraction of `sum(|amp|)`, so
            cancelling noise gives no Faraday depth. Defaults to None.

    Returns:
        FaradayMoments: The moments, the intensity and angle at the reference
            lambda^2, and their errors. A spectrum with nothing above the threshold
            has mom0 = 0 and NaN mom1 and mom2; an all-NaN one is NaN throughout.
    """
    if fdf_units not in get_args(FDFUnits):
        msg = f"`fdf_units` must be one of {get_args(FDFUnits)}, got {fdf_units!r}."
        raise ValueError(msg)
    if threshold is not None and auto_threshold_sigma is not None:
        msg = "`threshold` and `auto_threshold_sigma` are mutually exclusive."
        raise ValueError(msg)

    phi_arr_radm2 = validate_phi_arr(complex_fdf_arr, phi_arr_radm2, axis)
    blank = ~np.any(np.isfinite(complex_fdf_arr), axis=axis)

    if debias:
        if auto_threshold_sigma is not None:
            msg = "`auto_threshold_sigma` is not supported with `debias=True`."
            raise ValueError(msg)
        if threshold is not None:
            msg = (
                "`threshold` is not supported with `debias=True`: a positive cut "
                "on signed debiased amplitudes clips the negative noise samples "
                "that make the bias cancel."
            )
            raise ValueError(msg)
        if lam_sq_0_m2 is None:
            msg = "`lam_sq_0_m2` is required when `debias=True`."
            raise ValueError(msg)
        abs_fdf_arr = debias_fdf(
            cast("NDArray[np.complexfloating]", complex_fdf_arr),
            phi_arr_radm2=phi_arr_radm2,
            lam_sq_0_m2=lam_sq_0_m2,
            axis=axis,
            filter_size=debias_filter_size,
        )
    elif np.iscomplexobj(complex_fdf_arr):
        abs_fdf_arr = np.abs(complex_fdf_arr)
    else:
        # Real input is taken as-is: signed debiased amplitudes must keep
        # their negative noise samples so the bias cancels in the sums
        abs_fdf_arr = cast("NDArray[np.floating]", complex_fdf_arr)

    if auto_threshold_sigma is not None:
        _require_single_chunk_on_axis(
            complex_fdf_arr, axis, "for the auto-threshold noise estimate"
        )
        # Per-spectrum noise from a robust MAD estimate of the zero-mean real
        # and imaginary components: signal-robust (tolerates <50% occupancy)
        # and the same estimator the rest of the module uses. The median of
        # |FDF| assumed pure-Rayleigh noise and biased high once signal filled
        # many channels.
        if np.iscomplexobj(complex_fdf_arr):
            components = np.concatenate(
                [complex_fdf_arr.real, complex_fdf_arr.imag], axis=axis
            )
        else:
            components = abs_fdf_arr
        noise = np.expand_dims(mad_std(components, axis=axis, ignore_nan=True), axis)
        abs_fdf_arr = np.where(
            abs_fdf_arr >= auto_threshold_sigma * noise, abs_fdf_arr, np.nan
        )
    elif threshold is not None:
        abs_fdf_arr = np.where(abs_fdf_arr >= threshold, abs_fdf_arr, np.nan)

    phi_shape = [1] * complex_fdf_arr.ndim
    phi_shape[axis] = phi_arr_radm2.shape[0]
    phi_nd = phi_arr_radm2.reshape(phi_shape)
    delta_phi = float(np.abs(phi_arr_radm2[1] - phi_arr_radm2[0]))

    weight_sum = np.nansum(abs_fdf_arr, axis=axis, keepdims=True)
    if min_weight_fraction is not None:
        # Signed input can sum to a tiny (positive or negative) net weight in
        # noise regions, giving a finite but meaningless mom1/mom2. Mask where
        # the net weight is a small fraction of the total absolute weight, so
        # near-cancelling spectra become NaN symmetrically. No-op for |FDF|
        # input, whose weights are all positive (ratio == 1).
        total_abs_weight = np.nansum(np.abs(abs_fdf_arr), axis=axis, keepdims=True)
        safe_weight_sum = np.where(
            np.abs(weight_sum) >= min_weight_fraction * total_abs_weight,
            weight_sum,
            np.nan,
        )
    else:
        safe_weight_sum = np.where(weight_sum > 0, weight_sum, np.nan)
    mom1 = np.nansum(abs_fdf_arr * phi_nd, axis=axis, keepdims=True) / safe_weight_sum
    # Signed (debiased) amplitudes can produce a negative variance in noise
    # regions; map it to NaN rather than warn
    mom2_variance = (
        np.nansum(abs_fdf_arr * (phi_nd - mom1) ** 2, axis=axis, keepdims=True)
        / safe_weight_sum
    )
    mom2 = np.sqrt(np.where(mom2_variance >= 0, mom2_variance, np.nan))

    # Noise terms scale with the Faraday depth summed, not the grid
    valid = np.isfinite(abs_fdf_arr)
    n_used = np.sum(valid, axis=axis, keepdims=True)
    # Lever arms about mom1, for the mom1/mom2 errors
    lever_sq_sum = np.nansum(
        np.where(valid, (phi_nd - mom1) ** 2, np.nan), axis=axis, keepdims=True
    )
    var_dev_sq_sum = np.nansum(
        np.where(valid, ((phi_nd - mom1) ** 2 - mom2_variance) ** 2, np.nan),
        axis=axis,
        keepdims=True,
    )

    # Per-RMSF amplitudes sample a function the RMSF has smeared, so the sum
    # deconvolves by the RMSF area. Model components are point masses already
    # carrying their own flux, so they just add up.
    rmsf_area = fwhm_rmsf_radm2 * gaussian_integrand(amplitude=1.0, fwhm=1.0)
    flux_scale = delta_phi / rmsf_area if fdf_units == "per_rmsf" else 1.0
    mom0 = np.squeeze(weight_sum, axis=axis) * flux_scale
    mom1_out = np.squeeze(mom1, axis=axis)
    mom2_out = np.squeeze(mom2, axis=axis)
    # Resolution elements summed over: the noise terms all scale with this
    areas = np.squeeze(n_used, axis=axis) * flux_scale

    pi_lam_sq_0, pa_lam_sq_0 = coherent_polarisation(
        complex_fdf_arr, valid, axis, flux_scale, mom0
    )

    # An unknown noise is a NaN noise: every formula below then returns NaN on
    # its own, with no separate branch for it.
    if fdf_error is None:
        fdf_error = np.nan
    # `np.abs` rectifies, so each RMSF-width cell adds sigma sqrt(pi/2) with the
    # same sign and noise piles up. Signed input is already zero-mean, so there
    # is nothing to take off.
    rectification = (
        np.sqrt(np.pi / 2) if np.iscomplexobj(complex_fdf_arr) and not debias else 0.0
    )
    mom0_error = fdf_error * np.sqrt(areas)
    mom0_debias = mom0 - rectification * fdf_error * areas
    # NaN denominators, not zero, so degenerate spectra go quietly NaN.
    # `np.errstate` cannot do this: it never reaches a dask worker.
    weights = np.squeeze(safe_weight_sum, axis=axis)
    n_correlated = fwhm_rmsf_radm2 / delta_phi
    mom1_error = weighted_moment_error(
        fdf_error, np.squeeze(lever_sq_sum, axis=axis), weights, n_correlated
    )
    variance_error = weighted_moment_error(
        fdf_error, np.squeeze(var_dev_sq_sum, axis=axis), weights, n_correlated
    )
    mom2_error = variance_error / np.where(mom2_out > 0, 2.0 * mom2_out, np.nan)
    # One complex quantity, so the peak's Ricean debias applies unchanged.
    # Reusing the mom0 error is ~17% conservative.
    pi_lam_sq_0_error = fdf_error * np.sqrt(areas)
    pi_lam_sq_0_debias = debias_polarised_intensity(pi_lam_sq_0, pi_lam_sq_0_error)
    pa_lam_sq_0_error = polarisation_angle_error_deg(
        np.where(pi_lam_sq_0 > 0, pi_lam_sq_0, np.nan), pi_lam_sq_0_error
    )

    moments = FaradayMoments(
        mom0=mom0,
        mom0_debias=mom0_debias,
        mom0_error=mom0_error,
        mom1=mom1_out,
        mom1_error=mom1_error,
        mom2=mom2_out,
        mom2_error=mom2_error,
        pi_lam_sq_0=pi_lam_sq_0,
        pi_lam_sq_0_debias=pi_lam_sq_0_debias,
        pi_lam_sq_0_error=pi_lam_sq_0_error,
        pa_lam_sq_0=pa_lam_sq_0,
        pa_lam_sq_0_error=pa_lam_sq_0_error,
    )
    # A blank spectrum has no FDF at all, unlike one the threshold emptied.
    return FaradayMoments(*(np.where(blank, np.nan, m) for m in moments))


def debias_polarised_intensity(
    amplitude: float | NDArray[np.floating], error: float | NDArray[np.floating]
) -> NDArray[np.floating]:
    """Polarised intensity corrected for Ricean bias, `sqrt(P^2 - 2.3 sigma^2)`.

    POSSUM report 11. Clipped at zero. Unreliable below a few sigma.
    """
    return cast(
        "NDArray[np.floating]",
        np.sqrt(np.clip(amplitude**2.0 - 2.3 * error**2.0, 0, None)),
    )


def polarisation_angle_deg(
    complex_pol: complex | NDArray[np.complexfloating],
) -> NDArray[np.floating]:
    """Polarisation angle of Q + iU in degrees, wrapped into [0, 180)."""
    return 0.5 * np.degrees(np.arctan2(complex_pol.imag, complex_pol.real)) % 180.0


def derotate_angle_deg(
    pa_deg: float | NDArray[np.floating],
    rm_radm2: float | NDArray[np.floating],
    lam_sq_0_m2: float | NDArray[np.floating],
) -> NDArray[np.floating]:
    """`pa_deg` derotated from `lam_sq_0_m2` to lambda^2 = 0: the intrinsic angle."""
    return np.degrees(np.radians(pa_deg) - rm_radm2 * lam_sq_0_m2) % 180.0


def polarisation_angle_error_deg(
    amplitude: float | NDArray[np.floating], error: float | NDArray[np.floating]
) -> NDArray[np.floating]:
    """1-sigma polarisation angle error in degrees, `sigma / 2P`.

    Brentjens & de Bruyn 2005, eq. A.12.
    """
    return cast("NDArray[np.floating]", np.degrees(error / (2.0 * amplitude)))


def faraday_depth_error_radm2(
    amplitude: float | NDArray[np.floating],
    error: float | NDArray[np.floating],
    fwhm_rmsf_radm2: float | NDArray[np.floating],
) -> NDArray[np.floating]:
    """1-sigma Faraday depth error: the RMSF width over twice the SNR."""
    return cast("NDArray[np.floating]", fwhm_rmsf_radm2 * error / (2.0 * amplitude))


def intrinsic_angle_error_deg(
    amplitude: float | NDArray[np.floating],
    error: float | NDArray[np.floating],
    lam_sq_0_m2: float | NDArray[np.floating],
    lambda_sq_arr_m2: NDArray[np.floating],
) -> NDArray[np.floating]:
    """1-sigma error in degrees on the intrinsic angle.

    Brentjens & de Bruyn 2005, eq. A.20. `lambda_sq_arr_m2` is (n_chan,), or
    (n_chan, ...) with each spectrum's own; NaN channels are left out.
    """
    n_chan = np.sum(np.isfinite(lambda_sq_arr_m2), axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        lam_sq_variance = (
            np.nansum(lambda_sq_arr_m2**2.0, axis=0)
            - np.nansum(lambda_sq_arr_m2, axis=0) ** 2.0 / n_chan
        ) / (n_chan - 1)
        return cast(
            "NDArray[np.floating]",
            np.degrees(
                np.sqrt(
                    error**2.0
                    * n_chan
                    / (4.0 * (n_chan - 2.0) * amplitude**2.0)
                    * ((n_chan - 1) / n_chan + lam_sq_0_m2**2.0 / lam_sq_variance)
                )
            ),
        )


class FaradayPeaks(NamedTuple):
    """Peak of the polarised intensity Faraday depth spectrum.

    Every field is shaped like the peak it came from: a scalar for one
    sightline, a map (numpy or dask) for a cube.
    """

    peak_pi: NDArray[np.floating]
    """Peak polarised intensity, in the input FDF amplitude units"""
    peak_pi_debias: NDArray[np.floating]
    """Peak polarised intensity corrected for polarisation bias; NaN without `fdf_error`"""
    peak_pi_error: NDArray[np.floating]
    """1-sigma error on the peak, `fdf_error` broadcast; NaN without it"""
    peak_rm_radm2: NDArray[np.floating]
    """Faraday depth of the peak in rad/m^2"""
    peak_rm_error_radm2: NDArray[np.floating]
    """1-sigma error on the peak Faraday depth; NaN without `fdf_error`"""
    peak_pa_deg: NDArray[np.floating]
    """Polarisation angle at the peak in degrees, at the FDF's reference lambda^2"""
    peak_pa_error_deg: NDArray[np.floating]
    """1-sigma error on the polarisation angle; NaN without `fdf_error`"""
    peak_pa0_deg: NDArray[np.floating]
    """Derotated (intrinsic) polarisation angle in degrees; NaN without `lam_sq_0_m2`"""
    peak_pa0_error_deg: NDArray[np.floating]
    """1-sigma error on the intrinsic angle; NaN without `lambda_sq_arr_m2`"""


def calc_peak_stats(
    peak_pi: float | NDArray[np.floating],
    peak_rm_radm2: float | NDArray[np.floating],
    peak_fdf: complex | NDArray[np.complexfloating],
    fwhm_rmsf_radm2: float | NDArray[np.floating],
    fdf_error: float | NDArray[np.floating] | None = None,
    lam_sq_0_m2: float | NDArray[np.floating] | None = None,
    lambda_sq_arr_m2: NDArray[np.floating] | None = None,
    bias_correction_snr: float = 5.0,
) -> FaradayPeaks:
    """Angles, debiased intensity and errors for an FDF peak already found.

    Scalars or numpy or dask arrays. Anything needing a missing argument is NaN.

    Args:
        peak_pi (float | NDArray[np.floating]): Peak polarised intensity.
        peak_rm_radm2 (float | NDArray[np.floating]): Faraday depth of the peak in rad/m^2.
        peak_fdf (complex | NDArray[np.complexfloating]): Complex FDF at the peak.
        fwhm_rmsf_radm2 (float | NDArray[np.floating]): RMSF FWHM in rad/m^2.
        fdf_error (float | NDArray[np.floating] | None, optional): FDF noise,
            scalar or map. Gives the errors and debiased peak. Defaults to None.
        lam_sq_0_m2 (float | NDArray[np.floating] | None, optional): Reference
            lambda^2, scalar or map. Gives the intrinsic angle. Defaults to None.
        lambda_sq_arr_m2 (NDArray[np.floating] | None, optional): Channel lambda^2
            in m^2, for the intrinsic angle error: (n_chan,), or (n_chan, ...) with
            NaN for the channels a peak did not use. Defaults to None.
        bias_correction_snr (float, optional): Debias only peaks at or above this
            SNR. Defaults to 5.0.

    Returns:
        FaradayPeaks: Shaped like `peak_pi`.
    """
    peak_pa_deg = polarisation_angle_deg(peak_fdf)
    blank: NDArray[np.floating] = np.full_like(peak_pi, np.nan, dtype=np.float64)

    if fdf_error is None:
        peak_pi_debias = peak_pi_error = peak_rm_error_radm2 = peak_pa_error_deg = blank
    else:
        # Multiplied out rather than assigned, so a scalar noise becomes a map
        # alongside a map of peaks.
        peak_pi_error = fdf_error * np.ones_like(peak_pi, dtype=np.float64)
        # Debiasing a faint peak is unreliable, so keep the raw one there.
        peak_pi_debias = np.where(
            peak_pi >= bias_correction_snr * peak_pi_error,
            debias_polarised_intensity(peak_pi, peak_pi_error),
            peak_pi,
        )
        peak_rm_error_radm2 = faraday_depth_error_radm2(
            peak_pi, peak_pi_error, fwhm_rmsf_radm2
        )
        peak_pa_error_deg = polarisation_angle_error_deg(peak_pi, peak_pi_error)

    if lam_sq_0_m2 is None:
        peak_pa0_deg = blank
    else:
        peak_pa0_deg = derotate_angle_deg(peak_pa_deg, peak_rm_radm2, lam_sq_0_m2)

    if lambda_sq_arr_m2 is None or lam_sq_0_m2 is None or fdf_error is None:
        peak_pa0_error_deg = blank
    else:
        peak_pa0_error_deg = intrinsic_angle_error_deg(
            peak_pi, peak_pi_error, lam_sq_0_m2, lambda_sq_arr_m2
        )

    return FaradayPeaks(
        peak_pi=cast("NDArray[np.floating]", peak_pi),
        peak_pi_debias=peak_pi_debias,
        peak_pi_error=peak_pi_error,
        peak_rm_radm2=cast("NDArray[np.floating]", peak_rm_radm2),
        peak_rm_error_radm2=peak_rm_error_radm2,
        peak_pa_deg=peak_pa_deg,
        peak_pa_error_deg=peak_pa_error_deg,
        peak_pa0_deg=peak_pa0_deg,
        peak_pa0_error_deg=peak_pa0_error_deg,
    )


def calc_faraday_peaks(
    complex_fdf_arr: NDArray[np.complexfloating],
    phi_arr_radm2: NDArray[np.floating],
    fwhm_rmsf_radm2: float | NDArray[np.floating],
    axis: int = 0,
    fdf_error: float | NDArray[np.floating] | None = None,
    lam_sq_0_m2: float | NDArray[np.floating] | None = None,
    lambda_sq_arr_m2: NDArray[np.floating] | None = None,
    bias_correction_snr: float = 5.0,
) -> FaradayPeaks:
    """Find and measure the peak of an FDF.

    The brightest sample and its neighbours are refined by
    `rm_lite.utils.fitting.fit_sampled_peak`, then measured by `calc_peak_stats`.
    A peak on an end sample, or one that does not turn over, is reported at its
    sample. Only a spectrum with no peak at all is NaN. No detection cut is made:
    select on `peak_pi / peak_pi_error`. Works on numpy or dask arrays of any
    shape and chunking.

    Args:
        complex_fdf_arr (NDArray[np.complexfloating]): Complex FDF.
        phi_arr_radm2 (NDArray[np.floating]): Uniformly spaced Faraday depths in rad/m^2.
        fwhm_rmsf_radm2 (float | NDArray[np.floating]): RMSF FWHM in rad/m^2, a
            scalar or broadcastable against the FDF without its Faraday axis.
        axis (int, optional): Faraday depth axis. Defaults to 0.
        fdf_error, lam_sq_0_m2, lambda_sq_arr_m2, bias_correction_snr: See
            `calc_peak_stats`.

    Returns:
        FaradayPeaks: With the Faraday depth axis reduced away.
    """
    phi_arr_radm2 = validate_phi_arr(complex_fdf_arr, phi_arr_radm2, axis)
    if not np.iscomplexobj(complex_fdf_arr):
        msg = "`complex_fdf_arr` must be complex: a real FDF has no polarisation angle."
        raise ValueError(msg)

    n_phi = phi_arr_radm2.shape[0]
    phi_step = float(phi_arr_radm2[1] - phi_arr_radm2[0])
    phi_shape = [1] * complex_fdf_arr.ndim
    phi_shape[axis] = n_phi
    sample_index = np.arange(n_phi).reshape(phi_shape)

    abs_fdf_arr = np.abs(complex_fdf_arr)
    # -inf rather than NaN: argmax has no nan-skipping form that survives an
    # all-NaN spectrum, and those fall out as NaN below anyway.
    peak_index = np.argmax(
        np.where(np.isfinite(abs_fdf_arr), abs_fdf_arr, -np.inf), axis=axis
    )
    peak_index_nd = np.expand_dims(peak_index, axis)

    def sample_offset_from_peak(offset: int) -> NDArray[np.complexfloating]:
        """The FDF sample `offset` samples along from each spectrum's peak.

        A masked sum rather than a fancy-index gather: it dispatches to dask
        unchanged, and an offset off the end of the axis simply matches nothing.
        """
        picked = np.where(sample_index == peak_index_nd + offset, complex_fdf_arr, 0)
        return cast(
            "NDArray[np.complexfloating]",
            np.squeeze(np.sum(picked, axis=axis, keepdims=True), axis=axis),
        )

    fdf_below, fdf_at, fdf_above = (sample_offset_from_peak(o) for o in (-1, 0, 1))
    # A brightest sample at either end of the axis has no neighbour on one side,
    # where the gather above returned zero rather than a sample. Hide it from the
    # fit, so the fit cannot refine a peak against that zero.
    is_interior = (peak_index > 0) & (peak_index < n_phi - 1)
    peak = fit_sampled_peak(fdf_below, np.where(is_interior, fdf_at, np.nan), fdf_above)

    # Where the fit has no triple to work with, the brightest sample is still
    # the peak, so report it unrefined rather than blanking a pixel the cube has
    # data at. Only a spectrum with nothing to peak at keeps no peak: its
    # brightest sample is no brighter than its faintest, which covers a flat or
    # all-zero spectrum, and an all-NaN one, whose minimum is inf.
    refined = np.isfinite(peak.amplitude)
    peak_abs = np.abs(fdf_at)
    has_peak = peak_abs > np.min(
        np.where(np.isfinite(abs_fdf_arr), abs_fdf_arr, np.inf), axis=axis
    )
    peak_pi = np.where(refined, peak.amplitude, np.where(has_peak, peak_abs, np.nan))
    peak_offset = np.where(refined, peak.offset, np.where(has_peak, 0.0, np.nan))
    peak_fdf = np.where(refined, peak.value, np.where(has_peak, fdf_at, np.nan))
    # The fit's offset is in samples; the Faraday depth grid is uniform.
    peak_rm_radm2 = phi_arr_radm2[0] + (peak_index + peak_offset) * phi_step

    return calc_peak_stats(
        peak_pi=peak_pi,
        peak_rm_radm2=peak_rm_radm2,
        peak_fdf=peak_fdf,
        fwhm_rmsf_radm2=fwhm_rmsf_radm2,
        fdf_error=fdf_error,
        lam_sq_0_m2=lam_sq_0_m2,
        lambda_sq_arr_m2=lambda_sq_arr_m2,
        bias_correction_snr=bias_correction_snr,
    )


def _debias_fdf_block(
    complex_fdf_arr: NDArray[np.complexfloating],
    phi_arr_radm2: NDArray[np.floating],
    lam_sq_0_m2: float,
    axis: int,
    filter_size: int,
) -> NDArray[np.floating]:
    n_phi = phi_arr_radm2.shape[0]
    phi_shape = [1] * complex_fdf_arr.ndim
    phi_shape[axis] = n_phi
    phi_nd = phi_arr_radm2.reshape(phi_shape)

    # Derotate the deterministic 2*lam_sq_0*(RM - phi) angle ramp away (see
    # `debias_fdf` docstring) using a per-pixel peak Faraday depth: the
    # amplitude-weighted centroid of the half-max region about the peak, which
    # is less noise-prone than a 3-point parabola on an oversampled RMSF.
    abs_fdf_arr = np.abs(complex_fdf_arr)
    abs_fdf_arr = np.where(np.isfinite(abs_fdf_arr), abs_fdf_arr, 0.0)
    peak_amp = np.max(abs_fdf_arr, axis=axis, keepdims=True)
    lobe_weight = np.where(
        abs_fdf_arr >= 0.5 * peak_amp, abs_fdf_arr - 0.5 * peak_amp, 0.0
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        peak_rm_radm2 = np.where(
            peak_amp > 0,
            np.sum(lobe_weight * phi_nd, axis=axis, keepdims=True)
            / np.sum(lobe_weight, axis=axis, keepdims=True),
            0.0,
        )
    derotated = complex_fdf_arr * np.exp(-2j * lam_sq_0_m2 * (peak_rm_radm2 - phi_nd))

    theta = np.arctan2(derotated.imag, derotated.real)

    # Median-filter the angle via its cos/sin components to avoid the
    # -pi/pi discontinuity (Mueller et al. 2017, Sect. 2)
    footprint_shape = [1] * complex_fdf_arr.ndim
    for dim in range(complex_fdf_arr.ndim):
        if dim != axis:
            footprint_shape[dim] = filter_size
    footprint = np.ones(footprint_shape, dtype=bool)
    footprint_modified = footprint.copy()
    centre = tuple(size // 2 for size in footprint_shape)
    footprint_modified[centre] = False

    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    # 'Modified median filter': the centre pixel carries the very bias being
    # corrected, so blend the plain median with a centre-excluded median
    # (1:2 weighting, the empirical choice of Mueller et al. 2017)
    cos_filt = (
        ndimage.median_filter(cos_theta, footprint=footprint)
        + 2.0 * ndimage.median_filter(cos_theta, footprint=footprint_modified)
    ) / 3.0
    sin_filt = (
        ndimage.median_filter(sin_theta, footprint=footprint)
        + 2.0 * ndimage.median_filter(sin_theta, footprint=footprint_modified)
    ) / 3.0
    theta_filt = np.arctan2(sin_filt, cos_filt)

    # Project Q + iU onto the filtered-angle direction (Mueller et al. 2017,
    # Eq. 9); |derotated| == |fdf|, so this is the debiased FDF amplitude
    return cast(
        "NDArray[np.floating]",
        derotated.imag * np.sin(theta_filt) + derotated.real * np.cos(theta_filt),
    )


def debias_fdf(
    complex_fdf_arr: NDArray[np.complexfloating],
    phi_arr_radm2: NDArray[np.floating],
    lam_sq_0_m2: float,
    axis: int = 0,
    filter_size: int = 5,
) -> NDArray[np.floating]:
    """Debiased polarised intensity of a complex FDF cube.

    Mueller, Beck & Krause 2017 (A&A 600, A63) on Faraday depth planes: each
    plane's angle is median-filtered spatially, and Q + iU is projected onto it,
    `P* = U sin(theta_m) + Q cos(theta_m)`. Off source this is zero-mean noise
    rather than `abs(fdf)`'s positive floor, so it can go negative.

    The method needs a smooth angle across the filter box, which an FDF plane only
    has once the `2 lam_sq_0 (RM - phi)` ramp is gone. Each spectrum is derotated
    to its own peak first, so only the intrinsic angle is filtered. A secondary
    component far from the peak in Faraday depth loses `cos(2 lam_sq_0 dRM)`.

    Works on numpy or dask arrays; for dask the Faraday depth axis must be one chunk.

    Args:
        complex_fdf_arr (NDArray[np.complexfloating]): Complex FDF with at least
            one spatial axis.
        phi_arr_radm2 (NDArray[np.floating]): Uniformly spaced Faraday depths in rad/m^2.
        lam_sq_0_m2 (float): Reference lambda^2 of the FDF. 0 skips the
            derotation, as in the original method.
        axis (int, optional): Faraday depth axis. Defaults to 0.
        filter_size (int, optional): Odd median filter box in pixels. Defaults to 5.

    Returns:
        NDArray[np.floating]: Debiased polarised intensity, shaped like the input.
    """
    if filter_size < 3 or filter_size % 2 == 0:
        msg = f"`filter_size` must be an odd integer >= 3. Got {filter_size}."
        raise ValueError(msg)
    if complex_fdf_arr.ndim < 2:
        msg = "`complex_fdf_arr` must have at least one spatial axis to filter over."
        raise ValueError(msg)

    axis = axis % complex_fdf_arr.ndim
    phi_arr_radm2 = np.asarray(phi_arr_radm2, dtype=np.float64)
    if phi_arr_radm2.ndim != 1 or phi_arr_radm2.shape[0] < 2:
        msg = "`phi_arr_radm2` must be 1D with at least two samples."
        raise ValueError(msg)
    if complex_fdf_arr.shape[axis] != phi_arr_radm2.shape[0]:
        msg = (
            f"Axis {axis} of the FDF has length {complex_fdf_arr.shape[axis]}, "
            f"but `phi_arr_radm2` has length {phi_arr_radm2.shape[0]}."
        )
        raise ValueError(msg)

    if hasattr(complex_fdf_arr, "map_overlap"):  # dask array
        if len(complex_fdf_arr.chunks[axis]) != 1:  # type: ignore[attr-defined]
            msg = (
                "The Faraday depth axis must be a single chunk for the "
                "per-pixel peak derotation. Rechunk with e.g. "
                f"`.rechunk({{{axis}: -1}})`."
            )
            raise ValueError(msg)
        halo = filter_size // 2
        depth = {dim: 0 if dim == axis else halo for dim in range(complex_fdf_arr.ndim)}
        return cast(
            "NDArray[np.floating]",
            complex_fdf_arr.map_overlap(
                _debias_fdf_block,
                depth=depth,
                boundary="reflect",
                dtype=np.float64,
                phi_arr_radm2=phi_arr_radm2,
                lam_sq_0_m2=lam_sq_0_m2,
                axis=axis,
                filter_size=filter_size,
            ),
        )

    return _debias_fdf_block(
        complex_fdf_arr,
        phi_arr_radm2=phi_arr_radm2,
        lam_sq_0_m2=lam_sq_0_m2,
        axis=axis,
        filter_size=filter_size,
    )


def get_mask_index(
    stokes_data: StokesData,
) -> NDArray[np.bool_]:
    return cast(
        "NDArray[np.bool_]",
        np.isfinite(stokes_data.complex_pol_arr)
        & np.isfinite(stokes_data.complex_pol_error)
        & np.isfinite(stokes_data.freq_arr_hz),
    )


class StokesIChannels(NamedTuple):
    """Q/U with the channels that have no Stokes I taken out, (n_chan,) or
    (n_spec, n_chan)"""

    complex_pol_arr: NDArray[np.complexfloating]
    """Q + iU, NaN without Stokes I"""
    dropped: NDArray[np.bool_]
    """Channels with Q/U that were dropped"""
    counted: NDArray[np.bool_]
    """Channels the RMSF width, channel counts and errors are taken over"""


def enough_channels(counted: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """`counted`, or every channel of a spectrum with fewer than two, whose
    results are blank anyway. Channels last."""
    return cast(
        "NDArray[np.bool_]", counted | (counted.sum(axis=-1, keepdims=True) < 2)
    )


def drop_channels_without_stokes_i(stokes_data: StokesData) -> StokesIChannels:
    """Drop the Q/U channels that no Stokes I can divide.

    With a model supplied, those where it is not finite. Otherwise those without
    finite Stokes I and error, where a fitted model would be extrapolated.
    """
    has_qu = get_mask_index(stokes_data)
    if stokes_data.stokes_i_model_arr is not None:
        has_stokes_i = np.isfinite(stokes_data.stokes_i_model_arr)
        counted = has_stokes_i
    elif (
        stokes_data.stokes_i_arr is not None
        and stokes_data.stokes_i_error_arr is not None
    ):
        has_stokes_i = np.isfinite(stokes_data.stokes_i_arr) & np.isfinite(
            stokes_data.stokes_i_error_arr
        )
        counted = has_stokes_i & has_qu
    else:
        has_stokes_i = np.ones_like(has_qu)
        counted = has_stokes_i
    return StokesIChannels(
        complex_pol_arr=np.where(
            has_stokes_i, stokes_data.complex_pol_arr, complex(np.nan, np.nan)
        ).astype(stokes_data.complex_pol_arr.dtype),
        dropped=has_qu & ~has_stokes_i,
        counted=enough_channels(np.broadcast_to(counted, has_qu.shape)),
    )


def _fractional_with_error(
    num: NDArray[np.floating],
    num_err: NDArray[np.floating],
    den: NDArray[np.floating],
    den_err: NDArray[np.floating],
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """`num / den` with independent errors, overflowing to inf rather than raising."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        frac = num / den
        err = np.sqrt((num_err / den) ** 2 + (num * den_err / den**2) ** 2)
    return frac, err


def create_fractional_spectra(
    stokes_data: StokesData,
    ref_freq_hz: float,
    fit_options: StokesIFitOptions,
) -> FractionalSpectra | None:
    no_nan_idx = get_mask_index(stokes_data)

    if (~no_nan_idx).all():
        msg = "All channels have been masked! No fractional polarization will be calculated."
        logger.warning(msg)
        return None

    # If a model is provided, use that to calculate the fractional spectra
    if stokes_data.stokes_i_model_arr is not None:
        logger.info("Using provided Stokes I model to calculate fractional spectra.")
        if stokes_data.stokes_i_model_error is None:
            msg = "If `stokes_i_model_arr` is provided, `stokes_i_model_error` must also be provided."
            raise ValueError(msg)

        stokes_q_frac_arr, stokes_q_frac_error_arr = _fractional_with_error(
            stokes_data.complex_pol_arr.real,
            stokes_data.complex_pol_error.real,
            stokes_data.stokes_i_model_arr,
            stokes_data.stokes_i_model_error,
        )
        stokes_u_frac_arr, stokes_u_frac_error_arr = _fractional_with_error(
            stokes_data.complex_pol_arr.imag,
            stokes_data.complex_pol_error.imag,
            stokes_data.stokes_i_model_arr,
            stokes_data.stokes_i_model_error,
        )

        stokes_qu_frac_arr = stokes_q_frac_arr + 1j * stokes_u_frac_arr
        stokes_qu_frac_error_arr = (
            stokes_q_frac_error_arr + 1j * stokes_u_frac_error_arr
        )

        pol_dtype = stokes_data.complex_pol_arr.dtype
        fractional_stokes_data = stokes_data._replace(
            complex_pol_arr=stokes_qu_frac_arr.astype(pol_dtype),
            complex_pol_error=stokes_qu_frac_error_arr.astype(pol_dtype),
        )
        return FractionalSpectra(
            stokes_data=fractional_stokes_data,
            fit_result=None,
            no_nan_idx=no_nan_idx,
        )

    logger.info("Fitting Stokes I model to calculate fractional spectra.")
    if stokes_data.stokes_i_arr is None or stokes_data.stokes_i_error_arr is None:
        msg = "If `stokes_i_model_arr` is not provided, `stokes_i_arr` and `stokes_i_error_arr` must also be provided."
        raise ValueError(msg)

    # Flag out NaNs
    no_nan_idx = (
        no_nan_idx
        & np.isfinite(stokes_data.stokes_i_arr)
        & np.isfinite(stokes_data.stokes_i_error_arr)
    )
    logger.debug(f"{ref_freq_hz=}")

    if (~no_nan_idx).all():
        msg = "All channels have been masked!"
        raise ValueError(msg)

    check_snr_cut_has_error(fit_options, stokes_data.stokes_i_error_arr[no_nan_idx])

    # Apply flagging here since fitting will fail if NaNs are present
    fit_result = fit_stokes_i_model(
        freq_arr_hz=stokes_data.freq_arr_hz[no_nan_idx],
        ref_freq_hz=ref_freq_hz,
        stokes_i_arr=stokes_data.stokes_i_arr[no_nan_idx],
        stokes_i_error_arr=stokes_data.stokes_i_error_arr[no_nan_idx],
        options=fit_options,
    )
    if fit_result is None:
        msg = "Too few finite Stokes I channels to fit; no fractional polarization."
        logger.warning(msg)
        return None

    i_good = stokes_data.stokes_i_arr[no_nan_idx]
    model_good = fit_result.stokes_i_model_func(
        stokes_data.freq_arr_hz[no_nan_idx] / ref_freq_hz,
        *np.asarray(fit_result.popt),
    )
    noise_floor = model_noise_floor(
        stokes_data.stokes_i_error_arr[no_nan_idx], fit_options.model_floor_sigma
    )
    if not model_is_usable(model_good, noise_floor):
        logger.warning(
            "The fitted Stokes I model cannot safely divide Q/U (see "
            "`rm_lite.utils.fitting.model_is_usable`); falling back to a flat "
            "model at the mean Stokes I, so Q/U get no spectral correction."
        )
        fit_result = flat_fit_result(
            flat_model_value(float(np.mean(i_good))),
            len(np.asarray(fit_result.popt)) - 1,
            fit_options.fit_function,
        )

    # The fit runs in double precision; taking the model back down to the data's
    # keeps dividing by it from promoting the fractional spectra.
    model_dtype = real_dtype(stokes_data.complex_pol_arr.dtype)
    model_arr = fit_result.stokes_i_model_func(
        stokes_data.freq_arr_hz / ref_freq_hz, *np.asarray(fit_result.popt)
    ).astype(model_dtype)
    # Without a model error the Q/U errors carry the data error alone, as in 3D,
    # and the reported model error is NaN: not computed.
    model_error_arr = np.full_like(model_arr, np.nan)
    division_error_arr = np.zeros_like(model_arr)
    if fit_options.model_error is not None:
        model_error_arr = stokes_i_model_error(
            fit_result, stokes_data.freq_arr_hz, ref_freq_hz, fit_options
        ).astype(model_dtype)
        division_error_arr = model_error_arr
    stokes_q_frac_arr, stokes_q_frac_error_arr = _fractional_with_error(
        stokes_data.complex_pol_arr.real,
        stokes_data.complex_pol_error.real,
        model_arr,
        division_error_arr,
    )
    stokes_u_frac_arr, stokes_u_frac_error_arr = _fractional_with_error(
        stokes_data.complex_pol_arr.imag,
        stokes_data.complex_pol_error.imag,
        model_arr,
        division_error_arr,
    )

    assert len(stokes_data.stokes_i_arr) == len(stokes_q_frac_arr)
    assert len(stokes_data.stokes_i_arr) == len(stokes_u_frac_arr)
    assert len(stokes_data.stokes_i_arr) == len(stokes_q_frac_error_arr)
    assert len(stokes_data.stokes_i_arr) == len(stokes_u_frac_error_arr)

    complex_pol_arr = stokes_q_frac_arr + 1j * stokes_u_frac_arr
    complex_pol_error = stokes_q_frac_error_arr + 1j * stokes_u_frac_error_arr

    fractional_stokes_data = stokes_data._replace(
        complex_pol_arr=complex_pol_arr,
        complex_pol_error=complex_pol_error,
        stokes_i_model_arr=model_arr,
        stokes_i_model_error=model_error_arr,
    )

    return FractionalSpectra(
        stokes_data=fractional_stokes_data,
        fit_result=fit_result,
        no_nan_idx=no_nan_idx,
    )


T = TypeVar("T", float, NDArray[np.floating])


def freq_to_lambda2(
    freq_hz: T,
) -> T:
    """Convert frequency to lambda^2.

    Args:
        freq_hz (float): Frequency in Hz

    Returns:
        float: Wavelength^2 in m^2
    """
    speed_of_light_m_s = float(speed_of_light.value)
    return (speed_of_light_m_s / freq_hz) ** 2.0  # type: ignore[no-any-return]


def lambda2_to_freq(lambda_sq_m2: T) -> T:
    """Convert lambda^2 to frequency.

    Args:
        lambda_sq_m2 (NDArray[np.floating]): Wavelength^2 in m^2

    Returns:
        NDArray[np.floating]: Frequency in Hz
    """
    speed_of_light_m_s = float(speed_of_light.value)
    return speed_of_light_m_s / np.sqrt(lambda_sq_m2)  # type: ignore[no-any-return]


def compute_theoretical_noise(
    complex_pol_error: NDArray[np.complexfloating] | da.Array,
    weight_arr: NDArray[np.floating] | da.Array,
) -> TheoreticalNoise:
    """Theoretical FDF noise, reduced over channels only.

    Per-channel weights give a float, per-pixel ones an (ny, nx) map.
    """
    weight_arr = zero_nonfinite(weight_arr)
    complex_pol_error_flagged = zero_nonfinite(complex_pol_error)
    # A blank pixel has no weight; divide it by 1 and blank it after, since a
    # complex divide by NaN warns and `np.errstate` never reaches a dask worker.
    weight_sum = np.sum(weight_arr, axis=0)
    has_weight = weight_sum > 0
    fdf_complex_noise = np.sqrt(
        np.nansum(weight_arr**2 * complex_pol_error_flagged**2, axis=0)
        / np.where(has_weight, weight_sum, 1.0) ** 2
    )
    fdf_complex_noise = np.where(has_weight, fdf_complex_noise, np.nan + 1j * np.nan)

    fdf_error_noise = (fdf_complex_noise.real + fdf_complex_noise.imag) / 2
    return TheoreticalNoise(
        fdf_error_noise=float_if_scalar(fdf_error_noise),
        fdf_q_noise=float_if_scalar(fdf_complex_noise.real),
        fdf_u_noise=float_if_scalar(fdf_complex_noise.imag),
    )


class RMSynthParams(NamedTuple):
    """Parameters for RM-synthesis calculation"""

    lambda_sq_arr_m2: NDArray[np.floating]
    """ Wavelength^2 values in m^2 """
    lam_sq_0_m2: float
    """ Reference wavelength^2 value """
    phi_arr_radm2: NDArray[np.floating]
    """ Faraday depth values in rad/m^2 """
    weight_arr: NDArray[np.floating]
    """ Weight array """
    cell_m2: float = 0.0
    """ lambda^2 gridding cell, for re-deriving the grid weightings per chunk """


class SigmaAdd(NamedTuple):
    """Sigma_add complexity metrics"""

    sigma_add: NDArray[np.floating]
    """Sigma_add median value"""
    sigma_add_plus: NDArray[np.floating]
    """Sigma_add 84.27th percentile"""
    sigma_add_minus: NDArray[np.floating]
    """Sigma_add 15.72nd percentile"""
    sigma_add_arr: NDArray[np.floating]
    """Array of additional noise values"""
    pdf: NDArray[np.floating]
    """PDF array of the additional noise term"""
    cdf: NDArray[np.floating]
    """CDF array of the additional noise term"""


class StokesSigmaAdd(NamedTuple):
    """Stokes Sigma_add complexity metrics"""

    sigma_add_q: SigmaAdd
    """Sigma_add for Stokes Q"""
    sigma_add_u: SigmaAdd
    """Sigma_add for Stokes U"""
    sigma_add_p: SigmaAdd
    """Sigma_add for Q and U in one likelihood (sigma_add,c of Van Eck et al. 2026)"""


class RMSFParams(NamedTuple):
    """RM spread function parameters"""

    rmsf_fwhm_theory: float
    """ Theoretical FWHM of the RMSF """
    rmsf_fwhm_meas: float
    """ Measured FWHM of the RMSF """
    phi_max: float
    """ Maximum Faraday depth """
    phi_max_scale: float
    """ Maximum Faraday depth scale """
    rmsf_results: RMSFResults
    """ Empirical RMSF """


def compute_rmsf_params(
    freq_arr_hz: NDArray[np.floating],
    weight_arr: NDArray[np.floating],
) -> RMSFParams:
    lambda_sq_arr_m2 = freq_to_lambda2(freq_arr_hz)
    # lam_sq_0_m2 is the weighted mean of lambda^2 distribution (B&dB Eqn. 32)
    # Calculate a global lam_sq_0_m2 value, ignoring isolated flagged voxels
    scale_factor = 1.0 / np.nansum(weight_arr)
    lam_sq_0_m2 = float(scale_factor * np.nansum(weight_arr * lambda_sq_arr_m2))
    if not np.isfinite(lam_sq_0_m2):
        lam_sq_0_m2 = float(np.nanmean(lambda_sq_arr_m2))

    lambda_sq_m2_max = np.nanmax(lambda_sq_arr_m2)
    lambda_sq_m2_min = np.nanmin(lambda_sq_arr_m2)
    delta_lambda_sq_m2 = np.median(np.abs(np.diff(lambda_sq_arr_m2)))

    rmsf_fwhm_theory = 3.8 / (lambda_sq_m2_max - lambda_sq_m2_min)
    phi_max = np.sqrt(3.0) / delta_lambda_sq_m2
    phi_max_scale = np.pi / lambda_sq_m2_min
    dphi = float(0.1 * rmsf_fwhm_theory)

    phi_arr_radm2 = make_phi_arr(phi_max * 10 * 2, dphi)

    rmsf_results = get_rmsf_nufft(
        lambda_sq_arr_m2=lambda_sq_arr_m2,
        phi_arr_radm2=phi_arr_radm2,
        weight_arr=weight_arr,
        lam_sq_0_m2=float(lam_sq_0_m2),
    )

    rmsf_fwhm_meas = float(rmsf_results.fwhm_rmsf_arr)

    return RMSFParams(
        rmsf_fwhm_theory=float(rmsf_fwhm_theory),
        rmsf_fwhm_meas=rmsf_fwhm_meas,
        phi_max=phi_max,
        phi_max_scale=float(phi_max_scale),
        rmsf_results=rmsf_results,
    )


def _lambda_sq_density(
    lambda_sq_arr_m2: NDArray[np.floating],
    natural_weight_arr: NDArray[np.floating],
    cell_m2: float,
) -> NDArray[np.floating]:
    """Natural weight per lambda^2 cell of width `cell_m2`, over the cell width.

    Channels in one cell share a density; flagged channels get zero.
    """
    # Vectorised over pixels: the weight may be per-channel (n_freq,) or
    # per-pixel (n_freq, ny, nx), and each pixel gets its own occupancy, since
    # its own flagging decides which cells are occupied. lambda^2 is per-channel
    # either way, so the cell edges are shared and only the origin shifts.
    weight_2d = natural_weight_arr.reshape(natural_weight_arr.shape[0], -1)
    lambda_sq_1d = np.reshape(lambda_sq_arr_m2, -1)
    n_pixel = weight_2d.shape[1]

    density = np.zeros_like(weight_2d)
    good = weight_2d > 0
    if not good.any():
        return density.reshape(natural_weight_arr.shape)

    origin = np.where(good, lambda_sq_1d[:, np.newaxis], np.inf).min(axis=0)
    cell_idx = np.where(
        good, np.floor((lambda_sq_1d[:, np.newaxis] - origin) / cell_m2), 0
    ).astype(np.int64)
    pixel_idx = np.broadcast_to(np.arange(n_pixel), cell_idx.shape)

    # One bincount over flattened (cell, pixel) pairs rather than a scatter-add
    # per pixel: same occupancy, and it stays a single vectorised pass.
    n_cell = int(cell_idx.max()) + 1
    occupancy = np.bincount(
        (cell_idx[good] * n_pixel + pixel_idx[good]),
        weights=weight_2d[good],
        minlength=n_cell * n_pixel,
    ).reshape(n_cell, n_pixel)
    density[good] = occupancy[cell_idx[good], pixel_idx[good]] / cell_m2
    return density.reshape(natural_weight_arr.shape)


def error_from_weight(
    weight_arr: NDArray[np.floating] | da.Array,
) -> NDArray[np.complexfloating] | da.Array:
    """The complex Q/U error a weight implies, `1/sqrt(weight)`.

    Zero or blank weight means no information, so infinite error.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        real_error = np.where(
            np.isfinite(weight_arr) & (weight_arr > 0),
            1.0 / np.sqrt(np.where(weight_arr > 0, weight_arr, 1.0)),
            np.inf,
        )
    # `real_error * (1 + 1j)`, not `real_error + 1j * real_error`: the latter
    # multiplies inf by a zero real part and turns a blanked channel's error
    # into NaN.
    return cast(
        "NDArray[np.complexfloating] | da.Array",
        real_error.astype(complex_dtype(real_error.dtype)) * (1.0 + 1.0j),
    )


def natural_weight(real_qu_error: NDArray[np.floating]) -> NDArray[np.floating]:
    """Natural (inverse-variance) weights, `1/error**2`.

    An error that is not finite and positive carries no information, so it
    weights zero rather than infinity, the counterpart of ``error_from_weight``.

    Raises:
        ValueError: If an error is negative.
    """
    negative = real_qu_error < 0
    if negative.any():
        msg = (
            f"{int(negative.sum())} of {negative.size} errors are negative "
            f"(minimum {float(np.min(real_qu_error))}). A noise cannot be "
            "negative."
        )
        raise ValueError(msg)

    # Wholly zero means no noise was given, partly zero means those samples
    # carry none. Opposite readings of the same value, so kept apart explicitly.
    if np.all(real_qu_error == 0):
        logger.debug("No noise given, so weighting every sample equally")
        return np.ones_like(real_qu_error)

    usable = np.isfinite(real_qu_error) & (real_qu_error > 0)
    n_unusable = int((~usable).sum())
    if n_unusable:
        # A dropped channel leaves every pixel's synthesis; a blanked pixel is
        # ordinary, and warning per chunk buries the log (see #73).
        log = logger.warning if real_qu_error.ndim == 1 else logger.debug
        log(
            f"{n_unusable} of {usable.size} weights are zero: the error there "
            "is zero or blank, so those samples carry no information"
        )

    weight = np.zeros_like(real_qu_error)
    with np.errstate(divide="ignore", invalid="ignore"):
        np.divide(1.0, real_qu_error**2, out=weight, where=usable)
    return weight


def uniform_lsq_weight(
    lambda_sq_arr_m2: NDArray[np.floating],
    natural_weight_arr: NDArray[np.floating],
    cell_m2: float,
) -> NDArray[np.floating]:
    """Natural weights over the lambda^2 density, so each occupied cell counts equally.

    Uniform weighting on a lambda^2 grid. It narrows the RMSF main lobe.
    """
    density = _lambda_sq_density(lambda_sq_arr_m2, natural_weight_arr, cell_m2)
    weight = np.zeros_like(natural_weight_arr)
    np.divide(natural_weight_arr, density, out=weight, where=density > 0)
    return weight


def briggs_weight(
    lambda_sq_arr_m2: NDArray[np.floating],
    natural_weight_arr: NDArray[np.floating],
    robust: float,
    cell_m2: float,
) -> NDArray[np.floating]:
    """Briggs robust weights interpolating natural (robust -> +inf) and
    uniform-in-lambda^2 (robust -> -inf). The `f^2` factor is normalised by the
    natural-weighted mean sampling density (CASA convention) so `robust` is
    comparable across datasets with different channel counts."""
    density = _lambda_sq_density(lambda_sq_arr_m2, natural_weight_arr, cell_m2)
    # Reduced over channels, not over everything: with a per-pixel weight array
    # each pixel needs its own natural-weighted mean density, or one pixel's
    # noise level sets `f_sq` for the whole image and `robust` stops meaning the
    # same thing pixel to pixel. Scalars for a per-channel weight, as before.
    total_weight = np.sum(natural_weight_arr, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_density = np.where(
            total_weight > 0,
            np.sum(natural_weight_arr * density, axis=0) / total_weight,
            np.inf,
        )
        f_sq = (5.0 * 10.0**-robust) ** 2 / mean_density
    weight: NDArray[np.floating] = np.where(
        total_weight > 0, natural_weight_arr / (1.0 + density * f_sq), 0.0
    )
    return weight


def _match_channel_mask(
    mask: NDArray[np.bool_], target: NDArray[Any]
) -> NDArray[np.bool_]:
    """A per-channel mask reshaped to broadcast against `target`, or as is if it matches."""
    if mask.shape == target.shape:
        return mask
    return broadcast_over_channels(mask, target)


def apply_weight_type(
    lambda_sq_arr_m2: NDArray[np.floating],
    real_qu_error: NDArray[np.floating],
    channel_mask: NDArray[np.bool_],
    fdf_options: FDFOptions,
    cell_m2: float,
) -> NDArray[np.floating]:
    """RM-synthesis weights of the requested type from the Q/U error, per pixel.

    Kept apart from `compute_rmsynth_params` so each chunk weights its own pixels.
    """
    # Zero flagged channels before the density-based weights so they do not
    # inflate their neighbours' sampling density.
    natural_weight_arr = natural_weight(real_qu_error)
    natural_weight_arr = np.where(
        _match_channel_mask(channel_mask, natural_weight_arr), 0.0, natural_weight_arr
    )
    # Broadcast-compatible view of lambda^2 for weight arrays that carry spatial
    # axes beyond the channel axis.
    lambda_sq_arr_m2_b = broadcast_over_channels(lambda_sq_arr_m2, natural_weight_arr)

    weight_arr: NDArray[np.floating]
    match fdf_options.weight_type:
        case "variance" | "natural":
            weight_arr = natural_weight_arr
        case "uniform":
            # Match natural_weight_arr's shape (which may be 3D), not
            # freq_arr_hz (always 1D).
            weight_arr = np.ones_like(natural_weight_arr)
        case "uniform_lsq":
            weight_arr = uniform_lsq_weight(
                lambda_sq_arr_m2_b, natural_weight_arr, cell_m2
            )
        case "briggs":
            if fdf_options.robust is None:
                msg = "Briggs weighting requires a `robust` parameter."
                raise ValueError(msg)
            weight_arr = briggs_weight(
                lambda_sq_arr_m2_b, natural_weight_arr, fdf_options.robust, cell_m2
            )

    return np.where(_match_channel_mask(channel_mask, weight_arr), 0.0, weight_arr)


def stokes_i_template(
    freq_arr_hz: NDArray[np.floating], alpha: float
) -> NDArray[np.floating]:
    """Field-wide Stokes I spectrum `nu**alpha`, 1 at the band's log-centre."""
    centre = np.exp(np.nanmean(np.log(freq_arr_hz)))
    return np.asarray((freq_arr_hz / centre) ** alpha, dtype=np.float64)


def weighted_lam_sq_0(
    weight_arr: NDArray[np.floating], lambda_sq_arr_m2: NDArray[np.floating]
) -> float:
    """Weighted mean of lambda^2 over every axis given, B&dB 2005 eq. 32.

    Nulls the RMSF's orthogonal response at phi = 0, keeping the main lobe
    parallel to the polarisation vector at the reference.
    """
    # Scale factor first, matching the order this was computed in before it was
    # given a name, so the default path stays bit-for-bit what it was.
    scale_factor = 1.0 / np.nansum(weight_arr)
    return float(scale_factor * np.nansum(weight_arr * lambda_sq_arr_m2))


def lam_sq_0_per_pixel(
    weight_arr: NDArray[np.floating], lambda_sq_arr_m2: NDArray[np.floating]
) -> NDArray[np.floating]:
    """B&dB eq. 32 per pixel, reducing over channels only.

    Pixels that weight or flag the channels differently each have their own.
    """
    lambda_sq_b = broadcast_over_channels(lambda_sq_arr_m2, weight_arr)
    with np.errstate(divide="ignore", invalid="ignore"):
        return cast(
            "NDArray[np.floating]",
            np.nansum(weight_arr * lambda_sq_b, axis=0) / np.nansum(weight_arr, axis=0),
        )


def derotate_to(
    fdf: NDArray[np.complexfloating],
    phi_arr_radm2: NDArray[np.floating],
    from_lam_sq_0_m2: float | NDArray[np.floating],
    to_lam_sq_0_m2: float | NDArray[np.floating],
) -> NDArray[np.complexfloating]:
    """Move an FDF or RMSF between reference lambda^2 values.

    An exact phase ramp (Brentjens & de Bruyn 2005, eq. 25), so amplitudes are
    untouched. Either reference may be a map. Not valid on a restored CLEAN cube.
    """
    shift = np.asarray(to_lam_sq_0_m2) - np.asarray(from_lam_sq_0_m2)
    phi_b = broadcast_over_channels(phi_arr_radm2, fdf)
    # The ramp is built in double precision, then taken down to the FDF's own so
    # that derotating cannot promote it.
    ramp = np.exp(2j * phi_b * shift).astype(fdf.dtype)
    return cast("NDArray[np.complexfloating]", fdf * ramp)


class PhiGrid(NamedTuple):
    """The Faraday depth grid a set of frequencies and options imply."""

    lambda_sq_arr_m2: NDArray[np.floating]
    """Channel wavelength^2 in m^2."""
    phi_arr_radm2: NDArray[np.floating]
    """Faraday depths in rad/m^2."""
    cell_m2: float
    """lambda^2 cell capping channel spacing for lambda^2 weights"""


def compute_phi_grid(
    freq_arr_hz: NDArray[np.floating], fdf_options: FDFOptions
) -> PhiGrid:
    """The Faraday depth grid, from the frequencies and options alone.

    Takes no data, so a caller can work out how big an FDF chunk will be before
    reading any cubes.

    Raises:
        ValueError: If neither d_phi_radm2 nor n_samples is given.
    """
    lambda_sq_arr_m2 = freq_to_lambda2(freq_arr_hz)
    fwhm_rmsf_radm2, d_lambda_sq_rms_m2, _ = get_fwhm_rmsf(lambda_sq_arr_m2)

    if fdf_options.d_phi_radm2 is not None:
        d_phi_radm2 = fdf_options.d_phi_radm2
    elif fdf_options.n_samples is not None:
        d_phi_radm2 = fwhm_rmsf_radm2 / fdf_options.n_samples
    else:
        msg = "Either d_phi_radm2 or n_samples must be provided."
        raise ValueError(msg)

    if fdf_options.phi_max_radm2 is None:
        # Force the minimum phiMax to 10 FWHM
        phi_max_radm2 = max(np.sqrt(3.0) / d_lambda_sq_rms_m2, fwhm_rmsf_radm2 * 10.0)
    else:
        phi_max_radm2 = fdf_options.phi_max_radm2

    phi_arr_radm2 = make_phi_arr(phi_max_radm2, d_phi_radm2)
    logger.debug(
        f"phi = {phi_arr_radm2[0]:0.2f} to {phi_arr_radm2[-1]:0.2f} by "
        f"{d_phi_radm2:0.2f} ({len(phi_arr_radm2)} chans)."
    )
    return PhiGrid(
        lambda_sq_arr_m2=lambda_sq_arr_m2,
        phi_arr_radm2=phi_arr_radm2,
        cell_m2=float(np.sqrt(3.0) / phi_max_radm2),
    )


def compute_rmsynth_params(
    freq_arr_hz: NDArray[np.floating],
    complex_pol_arr: NDArray[np.complexfloating],
    complex_pol_error: NDArray[np.complexfloating],
    fdf_options: FDFOptions,
) -> RMSynthParams:
    """Calculate the parameters for RM-synthesis.

    Args:
        freq_arr_hz (NDArray[np.floating]): Frequencies in Hz.
        complex_pol_arr (NDArray[np.complexfloating]): Q + iU.
        complex_pol_error (NDArray[np.complexfloating]): Q + iU errors.
        fdf_options (FDFOptions): Options for RM-synthesis.

    Raises:
        ValueError: If d_phi_radm2 is not provided and n_samples is None.

    Returns:
        RMSynthParams: Wavelength^2 values, reference wavelength^2, Faraday depth values, weight array
    """

    real_qu_error = np.abs(complex_pol_error.real + complex_pol_error.imag) / 2.0

    grid = compute_phi_grid(freq_arr_hz, fdf_options)
    lambda_sq_arr_m2 = grid.lambda_sq_arr_m2
    phi_arr_radm2 = grid.phi_arr_radm2
    cell_m2 = grid.cell_m2

    logger.debug(f"Weighting type: {fdf_options.weight_type}")
    mask = ~np.isfinite(complex_pol_arr)
    weight_arr = apply_weight_type(
        lambda_sq_arr_m2=lambda_sq_arr_m2,
        real_qu_error=real_qu_error,
        channel_mask=mask,
        fdf_options=fdf_options,
        cell_m2=cell_m2,
    )
    lambda_sq_arr_m2_b = broadcast_over_channels(lambda_sq_arr_m2, weight_arr)

    # lam_sq_0_m2 is the weighted mean of lambda^2 distribution (B&dB Eqn. 32)
    # Calculate a single global lam_sq_0_m2 value (summing over all axes when
    # weight_arr is 3D), ignoring isolated flagged voxels.
    if not isinstance(fdf_options.lam_sq_0_m2, str):
        # Pinned by the caller, e.g. to share a reference with another cube.
        lam_sq_0_m2 = float(fdf_options.lam_sq_0_m2)
    else:
        lam_sq_0_m2 = weighted_lam_sq_0(weight_arr, lambda_sq_arr_m2_b)
        if not np.isfinite(lam_sq_0_m2):
            lam_sq_0_m2 = float(np.nanmean(lambda_sq_arr_m2))

    logger.debug(f"lam_sq_0_m2 = {lam_sq_0_m2:0.2f} m^2")

    return RMSynthParams(
        lambda_sq_arr_m2=lambda_sq_arr_m2,
        lam_sq_0_m2=lam_sq_0_m2,
        phi_arr_radm2=phi_arr_radm2,
        weight_arr=weight_arr,
        cell_m2=cell_m2,
    )


def make_phi_arr(
    phi_max_radm2: float,
    d_phi_radm2: float,
) -> NDArray[np.floating]:
    """Construct a Faraday depth array.

    Args:
        phi_max_radm2 (float): Maximum Faraday depth in rad/m^2
        d_phi_radm2 (float): Spacing in Faraday depth in rad/m^2

    Returns:
        NDArray[np.floating]: Faraday depth array in rad/m^2
    """
    # Faraday depth sampling. Zero always centred on middle channel
    n_chan_rm = int(np.round(abs((phi_max_radm2 - 0.0) / d_phi_radm2)) * 2.0 + 1.0)
    max_phi_radm2 = (n_chan_rm - 1.0) * d_phi_radm2 / 2.0
    return arange(
        start=-max_phi_radm2, stop=max_phi_radm2, step=d_phi_radm2, include_stop=True
    )


def make_double_phi_arr(
    phi_arr_radm2: NDArray[np.floating],
) -> NDArray[np.floating]:
    d_phi = phi_arr_radm2[1] - phi_arr_radm2[0]
    phi_max_radm2 = np.max(np.abs(phi_arr_radm2))
    return make_phi_arr(
        phi_max_radm2=phi_max_radm2 * 2 + d_phi,
        d_phi_radm2=d_phi,
    )


def get_fwhm_rmsf(
    lambda_sq_arr_m2: NDArray[np.floating],
) -> FWHM:
    """Calculate the FWHM of the RMSF.

    Args:
        lambda_sq_arr_m2 (NDArray[np.floating]): Wavelength^2 values in m^2
        super_resolution (bool, optional): Use Cotton+Rudnick superresolution. Defaults to False.

    Returns:
        fwhm_rmsf_arr: FWHM of the RMSF main lobe, RMS lambda^2 spacing, range of lambda^2 values
    """
    lambda_sq_range_m2 = float(
        np.nanmax(lambda_sq_arr_m2) - np.nanmin(lambda_sq_arr_m2)
    )
    # RMS, not max: that is where Brentjens & de Bruyn 2005 eq. 63 puts the 50%
    # point once the channels are unequal.
    d_lambda_sq_rms_m2 = float(np.sqrt(np.nanmean(np.diff(lambda_sq_arr_m2) ** 2)))

    # Set the Faraday depth range
    fwhm_rmsf_radm2 = float(
        3.8 / lambda_sq_range_m2
    )  # Dickey+2019 theoretical RMSF width
    return FWHM(
        fwhm_rmsf_radm2=fwhm_rmsf_radm2,
        d_lambda_sq_rms_m2=d_lambda_sq_rms_m2,
        lambda_sq_range_m2=lambda_sq_range_m2,
    )


def fwhm_rmsf_of_channels(
    lambda_sq_arr_m2: NDArray[np.floating],
    channel_mask: NDArray[np.bool_],
    default_radm2: float,
) -> NDArray[np.float64]:
    """`get_fwhm_rmsf` of each spectrum, from its own channels.

    Args:
        lambda_sq_arr_m2 (NDArray[np.floating]): Channel lambda^2 in m^2.
        channel_mask (NDArray[np.bool_]): Channels to use, (n_chan, ...).
        default_radm2 (float): Width given to a spectrum with fewer than two.

    Returns:
        NDArray[np.float64]: The FWHMs in rad/m^2.
    """
    lambda_sq_b = broadcast_over_channels(lambda_sq_arr_m2, channel_mask)
    used = channel_mask & np.isfinite(lambda_sq_b)
    lambda_sq_range_m2 = np.max(np.where(used, lambda_sq_b, -np.inf), axis=0) - np.min(
        np.where(used, lambda_sq_b, np.inf), axis=0
    )
    has_range = lambda_sq_range_m2 > 0
    return np.where(
        has_range, 3.8 / np.where(has_range, lambda_sq_range_m2, 1.0), default_radm2
    )


def rmsynth_nufft(
    complex_pol_arr: NDArray[np.complexfloating],
    lambda_sq_arr_m2: NDArray[np.floating],
    phi_arr_radm2: NDArray[np.floating],
    weight_arr: NDArray[np.floating],
    lam_sq_0_m2: float,
    nthreads: int = 0,
) -> NDArray[np.complexfloating]:
    """Run RM-synthesis on a cube of Stokes Q and U data using the NUFFT method.

    Args:
        complex_pol_arr (NDArray[np.complexfloating]): Complex polarisation values (Q + iU)
        lambda_sq_arr_m2 (NDArray[np.floating]): Wavelength^2 values in m^2
        phi_arr_radm2 (NDArray[np.floating]): Faraday depth values in rad/m^2
        weight_arr (NDArray[np.floating]): Weight array. 1D (per-channel) if
            shared by every pixel, or 3D (matching complex_pol_arr's shape)
            if weights vary spectrally per pixel.
        lam_sq_0_m2 (Optional[float], optional): Reference wavelength^2 in m^2. Defaults to None.
        nthreads (int, optional): finufft OpenMP threads. 0 uses finufft's default
            (all cores). Set to 1 when parallelising across chunks with dask, to
            avoid oversubscription. Defaults to 0.

    Raises:
        ValueError: If weight_arr is not 1D or the same shape as complex_pol_arr.
        ValueError: If the Stokes Q and U data arrays are not the same shape.
        ValueError: If the data dimensions are > 3.
        ValueError: If the data depth does not match the lambda^2 vector.

    Returns:
        NDArray[np.floating]: Dirty Faraday dispersion function cube
    """
    tick = time.time()
    msg = f"Running RM-synthesis using the NUFFTs over {len(phi_arr_radm2)} Faraday depth channels."
    logger.info(msg)

    n_dims = len(complex_pol_arr.shape)
    if not n_dims <= 3:
        msg = f"Data dimensions must be <= 3. Got {n_dims}"
        raise ValueError(msg)

    if complex_pol_arr.shape[0] != lambda_sq_arr_m2.shape[0]:
        msg = f"Data depth does not match lambda^2 vector ({complex_pol_arr.shape[0]} vs {lambda_sq_arr_m2.shape[0]})."
        raise ValueError(msg)

    # Sanity check on weight_arr: either 1D and per-channel, or 3D and
    # matching complex_pol_arr's full shape (per-channel, per-pixel).
    if weight_arr.ndim == 1:
        if weight_arr.shape[0] != lambda_sq_arr_m2.shape[0]:
            msg = f"Weight and lambda^2 arrays must have matching channel counts. Got {weight_arr.shape} and {lambda_sq_arr_m2.shape}"
            raise ValueError(msg)
    elif weight_arr.ndim == complex_pol_arr.ndim:
        if weight_arr.shape != complex_pol_arr.shape:
            msg = f"3D weight array must match the data shape. Got {weight_arr.shape} and {complex_pol_arr.shape}"
            raise ValueError(msg)
    else:
        msg = f"Weight array must be 1D (per-channel) or match the data's {n_dims}D shape. Got {weight_arr.ndim}D."
        raise ValueError(msg)

    # Matching the data's precision keeps the FDF at the precision it was given;
    # a float64 weight against float32 data would silently double it.
    flagged_weight_arr = zero_nonfinite(weight_arr).astype(
        real_dtype(complex_pol_arr.dtype), copy=False
    )

    if complex_pol_arr.size == 0:
        msg = "No unflagged data remains. Not doing rm-synthesis"
        logger.critical(msg)
        return np.full(
            phi_arr_radm2.shape, np.nan + 1j * np.nan, dtype=complex_pol_arr.dtype
        )

    # Reshape the data array (and, if 3D, the weight array identically) to 2
    # dimensions: (nchan, num_pixels).
    if n_dims == 1:
        complex_pol_arr_2d = np.reshape(complex_pol_arr, (complex_pol_arr.shape[0], 1))
    elif n_dims == 3:
        old_data_shape = complex_pol_arr.shape
        complex_pol_arr_2d = np.reshape(
            complex_pol_arr,
            (
                complex_pol_arr.shape[0],
                complex_pol_arr.shape[1] * complex_pol_arr.shape[2],
            ),
        )
    else:
        complex_pol_arr_2d = complex_pol_arr

    if flagged_weight_arr.ndim == 1:
        # Shared per-channel weight: (nchan, 1) broadcasts against every
        # pixel column below.
        flagged_weight_arr = np.reshape(
            flagged_weight_arr, (flagged_weight_arr.shape[0], 1)
        )
    else:
        # Per-pixel weight: flatten the same way complex_pol_arr was.
        flagged_weight_arr = np.reshape(
            flagged_weight_arr, (flagged_weight_arr.shape[0], -1)
        )

    # Create a complex polarised cube, B&dB Eqns. (8) and (14)
    # Array has dimensions [nFreq, nY * nX]
    pol_cube = complex_pol_arr_2d * flagged_weight_arr

    # Check for NaNs (flagged data) in the cube & set to zero
    mask_cube = ~np.isfinite(pol_cube)
    pol_cube = zero_nonfinite(pol_cube)

    # If full planes are flagged then set corresponding weights to zero.
    # Boolean, so multiplying by it leaves the weight's precision alone.
    plane_has_data = np.any(~mask_cube, axis=1, keepdims=True)
    flagged_weight_arr = flagged_weight_arr * plane_has_data

    # The K value used to scale each FDF spectrum must take into account
    # flagged voxels data in the datacube and can be position dependent
    weight_cube = np.invert(mask_cube) * flagged_weight_arr
    with np.errstate(divide="ignore", invalid="ignore"):
        scale_arr = np.true_divide(1.0, np.sum(weight_cube, axis=0))
        scale_arr[scale_arr == np.inf] = 0
        scale_arr = zero_nonfinite(scale_arr)

    # Clean up one cube worth of memory
    del weight_cube

    # Do the RM-synthesis on each plane
    # finufft must have matching dtypes, so complex64 matches float32
    exponent = (lambda_sq_arr_m2 - lam_sq_0_m2).astype(
        f"float{pol_cube.itemsize * 8 / 2:.0f}"
    )
    fdf_dirty_cube = (
        finufft.nufft1d3(
            x=exponent,
            c=np.ascontiguousarray(pol_cube.T),
            s=(phi_arr_radm2 * 2).astype(exponent.dtype),
            # As accurate as the data's precision allows
            eps=float(np.finfo(exponent.dtype).eps),
            allow_tol_too_small=1,
            isign=-1,
            nthreads=nthreads,
        )
        * scale_arr[..., None]
    ).T

    # Check for pixels that have Re(FDF)=Im(FDF)=0. across ALL Faraday depths
    # These pixels will be changed to NaN in the output
    zeromap = np.all(fdf_dirty_cube == 0.0, axis=0)
    fdf_dirty_cube[..., zeromap] = np.nan + 1.0j * np.nan

    # Restore if 3D shape
    if n_dims == 3:
        fdf_dirty_cube = np.reshape(
            fdf_dirty_cube,
            (fdf_dirty_cube.shape[0], old_data_shape[1], old_data_shape[2]),
        )

    # Remove redundant dimensions in the FDF array
    tock = time.time()
    logger.info(f"NUFFT complete in {tock - tick:.3g} seconds.")
    return np.asarray(np.squeeze(fdf_dirty_cube))


def inverse_rmsynth_nufft(
    complex_fdf_arr: NDArray[np.complexfloating],
    lambda_sq_arr_m2: NDArray[np.floating],
    phi_arr_radm2: NDArray[np.floating],
    lam_sq_0_m2: float,
    nthreads: int = 0,
) -> NDArray[np.complexfloating]:
    """Inverse RM-synthesis - FDF to Stokes Q and U in wavelength^2 space.

    Args:
        complex_fdf_arr (NDArray[np.complexfloating]): Complex polarisation array in Faraday depth space
        lambda_sq_arr_m2 (NDArray[np.floating]): Wavelength^2 values in m^2
        phi_arr_radm2 (NDArray[np.floating]): Faraday depth values in rad/m^2
        lam_sq_0_m2 (float): Reference wavelength^2 value
        nthreads (int, optional): finufft OpenMP threads. 0 uses finufft's default
            (all cores). Defaults to 0.

    Raises:
        ValueError: If the Stokes Q and U data arrays are not the same shape.
        ValueError: If the data dimensions are > 3.
        ValueError: If the data depth does not match the lambda^2 vector.

    Returns:
        NDArray[np.floating]: Complex polarisation array in wavelength^2 space
    """

    checks: list[tuple[bool, str]] = [
        (
            complex_fdf_arr.ndim <= 3,
            "Data dimensions must be <= 3.",
        ),
        (
            complex_fdf_arr.shape[0] == phi_arr_radm2.shape[0],
            f"Data depth does not match Faraday depth vector ({complex_fdf_arr.shape[0]} vs {phi_arr_radm2.shape[0]}).",
        ),
    ]
    for check, msg in checks:
        if not check:
            raise ValueError(msg)

    fdf_pol_cube_2d = nd_to_two_d(complex_fdf_arr)

    float_size = fdf_pol_cube_2d.itemsize * 8 / 2  # type: ignore[attr-defined,unused-ignore]
    exponent = (lambda_sq_arr_m2 - lam_sq_0_m2).astype(f"float{float_size:.0f}")
    pol_cube_inv = (
        finufft.nufft1d3(
            x=(phi_arr_radm2 * 2).astype(exponent.dtype),
            c=fdf_pol_cube_2d.T.astype(complex),  # type: ignore[attr-defined,unused-ignore]
            s=exponent,
            # As accurate as the data's precision allows
            eps=float(np.finfo(exponent.dtype).eps),
            allow_tol_too_small=1,
            isign=1,
            nthreads=nthreads,
        )
    ).T

    # Restore if 3D shape
    if complex_fdf_arr.ndim == 3:
        pol_cube_inv = two_d_to_nd(pol_cube_inv, original_shape=complex_fdf_arr.shape)

    # Remove redundant dimensions in the FDF array
    return np.asarray(np.squeeze(pol_cube_inv).astype(np.complex128))


def fit_rmsf_widths(
    rmsf_arr: NDArray[np.complexfloating],
    phi_double_arr_radm2: NDArray[np.floating],
    fwhm_rmsf_radm2: float | NDArray[np.floating],
    fitting_size: float = 1.25,
    fit_real: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """The fitted main-lobe FWHM of each RMSF in a stack, Faraday depth first.

    Args:
        rmsf_arr (NDArray[np.complexfloating]): RMSFs, (n_phi_double, ...).
        phi_double_arr_radm2 (NDArray[np.floating]): Their Faraday depths.
        fwhm_rmsf_radm2 (float | NDArray[np.floating]): Analytic FWHM, one or
            each RMSF's own, the first guess and the value where a fit fails.
        fitting_size (float, optional): Fit window in analytic FWHMs, see
            `fit_rmsf`. Defaults to 1.25.
        fit_real (bool, optional): Fit the real part, not the amplitude.
            Defaults to False.

    Returns:
        tuple[NDArray[np.float64], NDArray[np.bool_]]: The FWHMs and whether
            each fit succeeded, shaped as the trailing axes of `rmsf_arr`.
    """
    spectra = nd_to_two_d(rmsf_arr)
    shape = rmsf_arr.shape[1:]
    fwhm_arr = np.array(np.broadcast_to(fwhm_rmsf_radm2, shape), np.float64).ravel()
    status_arr = np.zeros(spectra.shape[1], dtype=bool)
    for i in trange(
        spectra.shape[1],
        desc="Fitting RMSF by pixel",
        file=TqdmToLogger(logger, level=logging.INFO),
        leave=False,
        disable=spectra.shape[1] == 1 or not logger.isEnabledFor(logging.INFO),
    ):
        try:
            fwhm_arr[i] = fit_rmsf(
                rmsf_to_fit_arr=cast(
                    "NDArray[np.floating]",
                    spectra[:, i].real if fit_real else np.abs(spectra[:, i]),
                ),
                phi_double_arr_radm2=phi_double_arr_radm2,
                fwhm_rmsf_radm2=float(fwhm_arr[i]),
                fitting_size=fitting_size,
            )
            status_arr[i] = True
        except Exception as e:
            logger.error(f"Failed to fit RMSF at pixel {i}: {e}")
            logger.warning("Setting RMSF FWHM to default value.")
    return fwhm_arr.reshape(shape), status_arr.reshape(shape)


def get_rmsf_nufft(
    lambda_sq_arr_m2: NDArray[np.floating],
    phi_arr_radm2: NDArray[np.floating],
    weight_arr: NDArray[np.floating],
    lam_sq_0_m2: float,
    mask_arr: NDArray[np.bool_] | None = None,
    do_fit_rmsf: bool = False,
    do_fit_rmsf_real: bool = False,
    rmsf_fitting_size: float = 1.25,
    nthreads: int = 0,
    reuse_rmsf: bool = True,
) -> RMSFResults:
    """Compute the RMSF for a given set of lambda^2 values.

    Args:
        lambda_sq_arr_m2 (NDArray[np.floating]): Wavelength^2 values in m^2
        phi_arr_radm2 (NDArray[np.floating]): Faraday depth values in rad/m^2
        weight_arr (NDArray[np.floating]): Weight array. 1D (per-channel) if
            every pixel shares the same weighting, or 3D (channel, y, x) if
            weights vary spectrally per pixel (e.g. per-pixel noise
            estimates).
        lam_sq_0_m2 (float): Reference wavelength^2 value
        super_resolution (bool, optional): Use superresolution. Defaults to False.
        mask_arr (Optional[NDArray[np.floating]], optional): Mask array. Defaults to None.
        do_fit_rmsf (bool, optional): Fit the RMSF with a Gaussian. Defaults to False.
        do_fit_rmsf_real (bool, optional): Fit the *real* part of the. Defaults to False.
        rmsf_fitting_size (float, optional): Fit window in analytic FWHMs, cut at
            the main lobe's first minimum. Defaults to 1.25.
        nthreads (int, optional): finufft OpenMP threads. 0 uses finufft's default
            (all cores). Set to 1 when parallelising across chunks with dask, to
            avoid oversubscription. Defaults to 0.
        reuse_rmsf (bool, optional): Compute one RMSF and reuse it for every
            pixel when they all share the same channel flagging and weighting,
            instead of running the NUFFT per pixel for an identical answer. The
            check below gates this regardless, so the flag can only decline a
            saving already known to be safe; it exists to get at the per-pixel
            path for testing and debugging. Defaults to True.

    Raises:
        ValueError: If weight_arr is not 1D or 3D.
        ValueError: If the wavelength^2 and weight arrays don't have matching
            channel counts.
        ValueError: If the mask dimensions are > 3.
        ValueError: If the mask depth does not match the lambda^2 vector.
        ValueError: If a 3D mask and a 3D weight array cover different pixel
            grids.

    Returns:
        RMSFResults: rmsf_cube, phi_double_arr_radm2, fwhm_rmsf_arr, fit_status_arr
    """
    phi_double_arr_radm2 = make_double_phi_arr(phi_arr_radm2)
    # The weight is the only numeric input, so it sets the RMSF's precision.
    weight_arr = np.asarray(weight_arr)
    weight_arr = zero_nonfinite(
        weight_arr.astype(np.promote_types(weight_arr.dtype, np.float32))
    )

    if weight_arr.ndim not in (1, 3):
        msg = "weight array must be 1D (per-channel) or 3D (per-channel, per-pixel)."
        raise ValueError(msg)
    if weight_arr.shape[0] != lambda_sq_arr_m2.shape[0]:
        msg = "wavelength^2 and weight arrays must have matching channel counts."
        raise ValueError(msg)

    # Set the mask array (default to 1D, no masked channels)
    if mask_arr is None:
        mask_arr = np.zeros_like(lambda_sq_arr_m2, dtype=bool)
        n_dimension = 1
    else:
        mask_arr = mask_arr.astype(bool)
        n_dimension = len(mask_arr.shape)

    if not n_dimension <= 3:
        msg = "mask dimensions must be <= 3."
        raise ValueError(msg)

    if mask_arr.shape[0] != lambda_sq_arr_m2.shape[0]:
        msg = f"Mask depth does not match lambda^2 vector ({mask_arr.shape[0]} vs {lambda_sq_arr_m2.shape[-1]})."
        raise ValueError(msg)

    # A 3D mask and a 3D weight array must describe the same pixel grid, or
    # there's no way to know which weight column pairs with which mask column
    # once both are flattened below.
    if (
        n_dimension == 3
        and weight_arr.ndim == 3
        and mask_arr.shape[1:] != weight_arr.shape[1:]
    ):
        msg = (
            "mask and weight arrays cover different pixel grids "
            f"({mask_arr.shape[1:]} vs {weight_arr.shape[1:]})."
        )
        raise ValueError(msg)

    # The true spatial pixel count, from whichever of mask/weight is 3D (they
    # must agree, per the check above, if both are).
    if n_dimension == 3:
        old_data_shape = mask_arr.shape
    elif weight_arr.ndim == 3:
        old_data_shape = weight_arr.shape
    else:
        old_data_shape = None
    num_pixels = (
        old_data_shape[1] * old_data_shape[2] if old_data_shape is not None else 1
    )

    # Reshape the mask array to 2 dimensions: (nchan, 1) if spatially uniform,
    # (nchan, num_pixels) if it varies per pixel.
    if n_dimension == 1:
        mask_arr = np.reshape(mask_arr, (mask_arr.shape[0], 1))
    elif n_dimension == 3:
        mask_arr = np.reshape(mask_arr, (mask_arr.shape[0], num_pixels))

    # Same reshape for the weight array. Kept independently at (nchan, 1) or
    # (nchan, num_pixels) rather than always broadcast out to num_pixels --
    # numpy broadcasting combines mismatched-but-compatible (nchan, 1) and
    # (nchan, num_pixels) arrays below without materialising a full copy.
    if weight_arr.ndim == 1:
        weight_arr = np.reshape(weight_arr, (weight_arr.shape[0], 1))
    else:
        weight_arr = np.reshape(weight_arr, (weight_arr.shape[0], num_pixels))

    # If full planes are flagged then set corresponding weights to zero. This
    # check is relative to the mask's own pixel count (1 if spatially
    # uniform), not the true `num_pixels`: a uniform mask flagging a
    # channel means it's flagged for every real pixel, by definition.
    plane_has_data = np.sum(mask_arr, axis=1) != mask_arr.shape[-1]
    weight_arr = weight_arr * plane_has_data[:, np.newaxis]

    # A pixel's RMSF depends on which channels it has flagged AND how it
    # weights the channels it keeps, so pixels can only share one RMSF if
    # both the flagging and the weighting are uniform across pixels. Real
    # per-channel flagging with per-channel (not per-pixel) weights is the
    # common case, so this stays O(1) in pixel count then: bit-identical at
    # nthreads=1 (what the dask path uses), and at finufft's default thread
    # count within a few ulp, since it splits a multithreaded type-3
    # differently for one transform than for a batch.
    #
    # Both tests are one pass over their array and are exact. A chunk with
    # any per-pixel variation in either mask or weight fails and takes the
    # per-pixel path, so correctness never rests on `reuse_rmsf`. The flag
    # can only decline a saving that is already known to be safe.
    mask_uniform = bool(np.array_equal(mask_arr.all(axis=1), mask_arr.any(axis=1)))
    weight_uniform = weight_arr.shape[-1] == 1 or bool(
        np.array_equal(weight_arr, np.broadcast_to(weight_arr[:, :1], weight_arr.shape))
    )
    share_rmsf = reuse_rmsf and num_pixels > 1 and mask_uniform and weight_uniform
    if share_rmsf:
        logger.debug(
            f"All {num_pixels} pixels share the same channel flagging and "
            "weighting; computing one RMSF instead of one per pixel."
        )
    rmsf_mask_arr = mask_arr[:, :1] if share_rmsf else mask_arr
    weight_for_cube = weight_arr[:, :1] if share_rmsf else weight_arr

    fwhm_rmsf_radm2, _, _ = get_fwhm_rmsf(lambda_sq_arr_m2)
    # Calculate the RMSF at each pixel
    # The K value used to scale each RMSF must take into account
    # isolated flagged voxels data in the datacube
    weight_cube = np.invert(rmsf_mask_arr) * weight_for_cube
    with np.errstate(divide="ignore", invalid="ignore"):
        scale_factor_arr = 1.0 / np.sum(weight_cube, axis=0)
        scale_factor_arr = zero_nonfinite(scale_factor_arr)

    # Calculate the RMSF for each plane
    # finufft must have matching dtypes, so complex64 matches float32
    exponent = (lambda_sq_arr_m2 - lam_sq_0_m2).astype(weight_cube.dtype)
    rmsf_cube = (
        finufft.nufft1d3(
            x=exponent,
            c=np.ascontiguousarray(weight_cube.T).astype(
                complex_dtype(weight_cube.dtype)
            ),
            s=(phi_double_arr_radm2[::-1] * 2).astype(exponent.dtype),
            # As accurate as the data's precision allows
            eps=float(np.finfo(exponent.dtype).eps),
            allow_tol_too_small=1,
            nthreads=nthreads,
        )
        * scale_factor_arr[..., None]
    ).T

    # Clean up one cube worth of memory
    del weight_cube

    # Default to the analytical RMSF
    fwhm_rmsf_arr = np.ones(num_pixels) * fwhm_rmsf_radm2
    fit_status_arr = np.zeros(num_pixels, dtype=bool)

    # Fit the RMSF main lobe
    if do_fit_rmsf:
        logger.info("Fitting main lobe in each RMSF spectrum.")
        n_fitted = rmsf_cube.shape[1]
        fwhm_rmsf_arr[:n_fitted], fit_status_arr[:n_fitted] = fit_rmsf_widths(
            rmsf_cube,
            phi_double_arr_radm2=phi_double_arr_radm2,
            fwhm_rmsf_radm2=fwhm_rmsf_radm2,
            fitting_size=rmsf_fitting_size,
            fit_real=do_fit_rmsf_real,
        )

        if share_rmsf:
            # One spectrum was fitted, and it is every pixel's RMSF.
            fwhm_rmsf_arr[:] = fwhm_rmsf_arr[0]
            fit_status_arr[:] = fit_status_arr[0]

    if share_rmsf:
        # Fan the one computed spectrum out to every pixel. `repeat`, not
        # `broadcast_to`: the reshape below would have to copy a zero-stride
        # view anyway, and callers get a normal writeable array either way.
        rmsf_cube = np.repeat(rmsf_cube, num_pixels, axis=1)

    # Remove redundant dimensions
    rmsf_cube = np.squeeze(rmsf_cube)
    fwhm_rmsf_arr = np.squeeze(fwhm_rmsf_arr)
    fit_status_arr = np.squeeze(fit_status_arr)

    # Restore if 3D shape: either the mask or the weight array (or both)
    # carried the original spatial grid.
    if old_data_shape is not None:
        rmsf_cube = np.reshape(
            rmsf_cube, (rmsf_cube.shape[0], old_data_shape[1], old_data_shape[2])
        )
        fwhm_rmsf_arr = np.reshape(
            fwhm_rmsf_arr, (old_data_shape[1], old_data_shape[2])
        )
        fit_status_arr = np.reshape(
            fit_status_arr, (old_data_shape[1], old_data_shape[2])
        )

    return RMSFResults(
        rmsf_cube=rmsf_cube,
        phi_double_arr_radm2=phi_double_arr_radm2,
        fwhm_rmsf_arr=fwhm_rmsf_arr,
        fit_status_arr=fit_status_arr,
    )


def frame_with_schema(
    schema: pl.Schema, dtype: np.typing.DTypeLike, data: Mapping[str, Any]
) -> pl.DataFrame:
    """A table matching `schema`, its float columns at the precision of `dtype`."""
    float_type = pl.Float32 if real_dtype(dtype) == np.float32 else pl.Float64
    target = pl.Schema(
        {
            name: float_type if field == pl.Float64 else field
            for name, field in schema.items()
        }
    )
    if data and all(np.ndim(value) == 0 for value in data.values()):
        # A single row builds several times faster from a row than from columns
        return pl.from_dicts([data], schema=target)
    return pl.DataFrame(data or None, schema=target)


fdf_params_schema = pl.Schema(
    {
        "fdf_error_mad": pl.Float64,
        "peak_pi_fit": pl.Float64,
        "peak_pi_error": pl.Float64,
        "peak_pi_fit_debias": pl.Float64,
        "peak_pi_fit_snr": pl.Float64,
        "peak_pi_fit_index": pl.Int64,
        "peak_rm_fit": pl.Float64,
        "peak_rm_fit_error": pl.Float64,
        "peak_q_fit": pl.Float64,
        "peak_u_fit": pl.Float64,
        "peak_pa_fit_deg": pl.Float64,
        "peak_pa_fit_deg_error": pl.Float64,
        "peak_pa0_fit_deg": pl.Float64,
        "peak_pa0_fit_deg_error": pl.Float64,
        "fit_function": pl.String,
        "lam_sq_0_m2": pl.Float64,
        "ref_freq_hz": pl.Float64,
        "fwhm_rmsf_radm2": pl.Float64,
        "phi_max_scale_radm2": pl.Float64,
        "fdf_error_noise": pl.Float64,
        "fdf_q_noise": pl.Float64,
        "fdf_u_noise": pl.Float64,
        "min_freq_hz": pl.Float64,
        "max_freq_hz": pl.Float64,
        "n_channels": pl.Int64,
        "median_d_freq_hz": pl.Float64,
        "frac_pol": pl.Float64,
        "frac_pol_error": pl.Float64,
        "mom0": pl.Float64,
        "mom0_debias": pl.Float64,
        "mom0_error": pl.Float64,
        "mom1_radm2": pl.Float64,
        "mom1_error_radm2": pl.Float64,
        "mom2_radm2": pl.Float64,
        "mom2_error_radm2": pl.Float64,
        "pi_lam_sq_0": pl.Float64,
        "pi_lam_sq_0_debias": pl.Float64,
        "pi_lam_sq_0_error": pl.Float64,
        "pa_lam_sq_0_deg": pl.Float64,
        "pa_lam_sq_0_error_deg": pl.Float64,
        "moment_threshold_snr": pl.Float64,
    }
)

# Measured on the Q/U data rather than an FDF, so they sit apart from
# `fdf_params_schema` and RM-CLEAN carries them over from RM-synthesis.
sigma_add_schema = pl.Schema(
    {
        "sigma_add": pl.Float64,
        "sigma_add_minus": pl.Float64,
        "sigma_add_plus": pl.Float64,
    }
)


def _band_columns(
    freq_arr_hz: NDArray[np.floating],
    lambda_sq_arr_m2: NDArray[np.floating],
    channel_mask: NDArray[np.bool_] | None,
) -> dict[str, NDArray[np.floating]]:
    """The `get_fdf_parameters` columns that follow from the channels alone, one
    value or one per row of `channel_mask`."""
    good_freq = np.isfinite(freq_arr_hz)
    masks = np.atleast_2d(
        good_freq if channel_mask is None else good_freq & channel_mask
    )
    # Few spectra differ in their channels, so measure each set once
    unique, row = np.unique(masks, axis=0, return_inverse=True)
    freqs = [freq_arr_hz[mask] for mask in unique]
    columns = {
        "min_freq_hz": [freq.min() for freq in freqs],
        "max_freq_hz": [freq.max() for freq in freqs],
        "n_channels": [freq.size for freq in freqs],
        "median_d_freq_hz": [np.nanmedian(np.diff(freq)) for freq in freqs],
        "phi_max_scale_radm2": [
            np.pi / np.nanmin(lambda_sq_arr_m2[mask]) for mask in unique
        ],
    }
    return {
        name: np.asarray(values)[row.reshape(-1)] for name, values in columns.items()
    }


def get_fdf_parameters(
    fdf_arr: NDArray[np.complexfloating],
    phi_arr_radm2: NDArray[np.floating],
    fwhm_rmsf_radm2: float | NDArray[np.floating],
    freq_arr_hz: NDArray[np.floating],
    complex_pol_arr: NDArray[np.complexfloating],
    lambda_sq_arr_m2: NDArray[np.floating],
    lam_sq_0_m2: float | NDArray[np.floating],
    stokes_i_reference_flux: float | NDArray[np.floating],
    theoretical_noise: TheoreticalNoise,
    fit_function: Literal["log", "linear"],
    bias_correction_snr: float = 5.0,
    moment_threshold_snr: float = 5.0,
    channel_mask: NDArray[np.bool_] | None = None,
) -> pl.DataFrame:
    """Measure the standard parameters of one FDF or a stack of them.

    One row per spectrum, `fdf_arr` being (n_phi,) or (n_spec, n_phi), and
    `fwhm_rmsf_radm2` one value or one per spectrum. Assumes equal noise in Q
    and U. Moments leave out amplitudes below `moment_threshold_snr` times the
    theoretical noise. `channel_mask`, (n_chan,) or (n_spec, n_chan), picks the
    channels to count and take the errors over; None for all.
    """
    fdf_2d = np.atleast_2d(fdf_arr)
    n_spec, n_phi = fdf_2d.shape
    rows = np.arange(n_spec)
    abs_fdf_arr = np.abs(fdf_2d)
    finite = np.isfinite(fdf_2d)
    # A spectrum with no finite sample has no peak. I hate this, but can happen
    # with bad data
    has_peak = cast("NDArray[np.bool_]", finite.any(axis=-1))
    peak_pi_index = np.argmax(np.where(finite, abs_fdf_arr, -np.inf), axis=-1)

    # Measure the noise away from the peak, more than 2 RMSF widths from it,
    # as RM-Tools does. With too little spectrum left, use all of it.
    d_phi = phi_arr_radm2[1] - phi_arr_radm2[0]
    half_width_pix = np.ceil(
        2 * np.broadcast_to(fwhm_rmsf_radm2, (n_spec,)) / d_phi
    ).astype(int)
    sample = np.arange(n_phi)
    mask = ~(
        has_peak[:, None]
        & (sample >= (peak_pi_index - half_width_pix)[:, None])
        & (sample < (peak_pi_index + half_width_pix)[:, None])
    )
    mask[mask.mean(axis=-1) < 0.3] = True

    # ignore mean of empty slice warning
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        away = np.concatenate(
            [
                np.where(mask, fdf_2d.real, np.nan),
                np.where(mask, fdf_2d.imag, np.nan),
            ],
            axis=-1,
        )
        fdf_error_mad = np.where(
            (mask & ~finite).any(axis=-1),
            np.nan,
            mad_std(away, axis=-1, ignore_nan=True),
        )

    band = _band_columns(freq_arr_hz, lambda_sq_arr_m2, channel_mask)
    if channel_mask is not None:
        # Channels first, as `calc_peak_stats` takes them
        lambda_sq_arr_m2 = np.where(channel_mask, lambda_sq_arr_m2, np.nan).T

    interior = has_peak & (peak_pi_index > 0) & (peak_pi_index < n_phi - 1)
    if not interior.all():
        msg = "Peak index is not within the FDF array. Not fitting."
        logger.critical(msg)
    peak = fit_sampled_peak(
        fdf_2d[rows, np.maximum(peak_pi_index - 1, 0)],
        fdf_2d[rows, peak_pi_index],
        fdf_2d[rows, np.minimum(peak_pi_index + 1, n_phi - 1)],
    )
    peak_pi_fit = np.where(interior, peak.amplitude, np.nan)
    peak_rm_fit = np.where(
        interior, phi_arr_radm2[peak_pi_index] + peak.offset * d_phi, np.nan
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        # numpy division, so zero noise (all-zero errors) gives inf, not an error
        peak_pi_fit_snr = np.divide(peak_pi_fit, theoretical_noise.fdf_error_noise)

    # In rare cases, a parabola can be fitted to the edge of the spectrum,
    # producing a unreasonably large RM and polarized intensity.
    # In these cases, everything should get NaN'd out.
    beyond = np.abs(peak_rm_fit) > np.max(np.abs(phi_arr_radm2))
    peak_rm_fit = np.where(beyond, np.nan, peak_rm_fit)
    peak_pi_fit = np.where(beyond, np.nan, peak_pi_fit)

    # Q and U at the fitted peak, for the polarisation angle
    peak_pi_fit_index = np.interp(
        peak_rm_fit, phi_arr_radm2, np.arange(phi_arr_radm2.shape[-1], dtype="f4")
    )
    peak_u_fit = interp_rows(peak_rm_fit, phi_arr_radm2, fdf_2d.imag)
    peak_q_fit = interp_rows(peak_rm_fit, phi_arr_radm2, fdf_2d.real)
    # Angles, debiasing and errors are the same for one sightline as for a whole
    # cube, so they come from the shared `calc_peak_stats`.
    peak_stats = calc_peak_stats(
        peak_pi=peak_pi_fit,
        peak_rm_radm2=peak_rm_fit,
        peak_fdf=peak_q_fit + 1j * peak_u_fit,
        fwhm_rmsf_radm2=fwhm_rmsf_radm2,
        fdf_error=theoretical_noise.fdf_error_noise,
        lam_sq_0_m2=lam_sq_0_m2,
        lambda_sq_arr_m2=lambda_sq_arr_m2,
        bias_correction_snr=bias_correction_snr,
    )
    peak_pi_fit_debias = peak_stats.peak_pi_debias

    moment_threshold = moment_threshold_snr * theoretical_noise.fdf_error_noise
    # Faraday depth leading, as in a cube, so per-spectrum values broadcast
    moments = calc_faraday_moments(
        complex_fdf_arr=fdf_2d.T,
        phi_arr_radm2=phi_arr_radm2,
        fwhm_rmsf_radm2=fwhm_rmsf_radm2,
        fdf_units="per_rmsf",
        fdf_error=theoretical_noise.fdf_error_noise,
        threshold=moment_threshold,
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        frac_pol = peak_pi_fit_debias / stokes_i_reference_flux
        frac_pol_error = np.divide(
            theoretical_noise.fdf_error_noise, stokes_i_reference_flux
        )

    columns = {
        "fdf_error_mad": fdf_error_mad,
        "peak_pi_fit": peak_pi_fit,
        "peak_pi_error": peak_stats.peak_pi_error,
        "peak_pi_fit_debias": peak_pi_fit_debias,
        "peak_pi_fit_snr": peak_pi_fit_snr,
        "peak_pi_fit_index": np.where(
            np.isfinite(peak_pi_fit_index), np.nan_to_num(peak_pi_fit_index), -1
        ).astype(np.int64),
        "peak_rm_fit": peak_rm_fit,
        "peak_rm_fit_error": peak_stats.peak_rm_error_radm2,
        "peak_q_fit": peak_q_fit,
        "peak_u_fit": peak_u_fit,
        "peak_pa_fit_deg": peak_stats.peak_pa_deg,
        "peak_pa_fit_deg_error": peak_stats.peak_pa_error_deg,
        "peak_pa0_fit_deg": peak_stats.peak_pa0_deg,
        "peak_pa0_fit_deg_error": peak_stats.peak_pa0_error_deg,
        "fit_function": np.array([fit_function]),
        "lam_sq_0_m2": lam_sq_0_m2,
        "ref_freq_hz": lambda2_to_freq(np.asarray(lam_sq_0_m2)),
        "fwhm_rmsf_radm2": fwhm_rmsf_radm2,
        "phi_max_scale_radm2": band["phi_max_scale_radm2"],
        "fdf_error_noise": theoretical_noise.fdf_error_noise,
        "fdf_q_noise": theoretical_noise.fdf_q_noise,
        "fdf_u_noise": theoretical_noise.fdf_u_noise,
        "min_freq_hz": band["min_freq_hz"],
        "max_freq_hz": band["max_freq_hz"],
        "n_channels": band["n_channels"],
        "median_d_freq_hz": band["median_d_freq_hz"],
        "frac_pol": frac_pol,
        "frac_pol_error": frac_pol_error,
        "mom0": moments.mom0,
        "mom0_debias": moments.mom0_debias,
        "mom0_error": moments.mom0_error,
        "mom1_radm2": moments.mom1,
        "mom1_error_radm2": moments.mom1_error,
        "mom2_radm2": moments.mom2,
        "mom2_error_radm2": moments.mom2_error,
        "pi_lam_sq_0": moments.pi_lam_sq_0,
        "pi_lam_sq_0_debias": moments.pi_lam_sq_0_debias,
        "pi_lam_sq_0_error": moments.pi_lam_sq_0_error,
        "pa_lam_sq_0_deg": moments.pa_lam_sq_0,
        "pa_lam_sq_0_error_deg": moments.pa_lam_sq_0_error,
        "moment_threshold_snr": moment_threshold_snr,
    }
    per_spectrum = {
        name: np.broadcast_to(np.asarray(value), (n_spec,))
        for name, value in columns.items()
    }
    if np.ndim(fdf_arr) == 1:
        # One spectrum builds several times faster from a row of scalars
        return frame_with_schema(
            fdf_params_schema,
            complex_pol_arr.dtype,
            {name: value[0].item() for name, value in per_spectrum.items()},
        )
    return frame_with_schema(fdf_params_schema, complex_pol_arr.dtype, per_spectrum)


def cdf_percentile(
    values: NDArray[np.floating], cdf: NDArray[np.floating], q: float = 50.0
) -> NDArray[np.floating]:
    """Return the value at a given percentile of a cumulative distribution function

    `np.interp` along the last axis, for each spectrum at once.

    Args:
        values (NDArray[np.floating]): Array of values
        cdf (NDArray[np.floating]): Cumulative distribution function
        q (float, optional): Percentile. Defaults to 50.0.

    Returns:
        NDArray[np.floating]: Interpolated value at the given percentile
    """
    target = q / 100.0
    upper = np.clip(np.sum(cdf < target, axis=-1, keepdims=True), 1, cdf.shape[-1] - 1)
    cdf_lo = np.take_along_axis(cdf, upper - 1, axis=-1)
    cdf_hi = np.take_along_axis(cdf, upper, axis=-1)
    val_lo = np.take_along_axis(values, upper - 1, axis=-1)
    val_hi = np.take_along_axis(values, upper, axis=-1)
    step = np.where(cdf_hi > cdf_lo, cdf_hi - cdf_lo, 1.0)
    frac = np.clip((target - cdf_lo) / step, 0.0, 1.0)
    result: NDArray[np.floating] = (val_lo + frac * (val_hi - val_lo))[..., 0]
    return result


def calculate_sigma_add(
    norm_resid: NDArray[np.floating], n_samples: int = 1000
) -> SigmaAdd:
    """Posterior of the excess scatter in error-normalised residuals.

    Van Eck et al. 2026 (arXiv:2601.20092) eqs. 14-16 with a Jeffreys prior, on
    the grid RM-Tools' `calc_sigma_add` uses. NaN channels are left out. One
    posterior per spectrum, along the last axis.
    """
    y = np.asarray(norm_resid, dtype=np.float64)
    with warnings.catch_warnings():
        # A spectrum with no finite channels, or a zero error, gives NaN
        warnings.simplefilter("ignore", category=RuntimeWarning)
        n_valid = np.sum(np.isfinite(y), axis=-1, keepdims=True)
        sum_sq = np.nansum(y**2, axis=-1, keepdims=True)
        # From near zero to the range of the data and its unit error bars
        y_range = np.nanmax(y, axis=-1) - np.nanmin(y, axis=-1) + 2.0
        sigma_add_arr = np.linspace(y_range / n_samples, y_range, n_samples, axis=-1)
        var_total = 1.0 + sigma_add_arr**2
        # The (2 pi)^(-n/2) of eq. 15 is the same at every sigma_add, so the
        # normalisation takes it
        ln_prob = (
            -np.log(sigma_add_arr)
            - 0.5 * n_valid * np.log(var_total)
            - 0.5 * sum_sq / var_total
        )
        prob = np.exp(ln_prob - np.max(ln_prob, axis=-1, keepdims=True))
        total = np.sum(prob, axis=-1, keepdims=True)
        d_sigma_add = sigma_add_arr[..., 1:2] - sigma_add_arr[..., :1]
        cdf = np.cumsum(prob, axis=-1) / total
        return SigmaAdd(
            sigma_add=cdf_percentile(sigma_add_arr, cdf, 50.0),
            sigma_add_plus=cdf_percentile(sigma_add_arr, cdf, 84.27),
            sigma_add_minus=cdf_percentile(sigma_add_arr, cdf, 15.72),
            sigma_add_arr=sigma_add_arr,
            pdf=prob / (total * d_sigma_add),
            cdf=cdf,
        )


def measure_qu_complexity(
    freq_arr_hz: NDArray[np.floating],
    complex_pol_arr: NDArray[np.complexfloating],
    complex_pol_error: NDArray[np.complexfloating],
    frac_pol: float | NDArray[np.floating],
    psi0_deg: float | NDArray[np.floating],
    rm_radm2: float | NDArray[np.floating],
) -> StokesSigmaAdd:
    """Excess Q and U scatter about a Faraday-thin model, sigma_add.

    Van Eck et al. 2026 (arXiv:2601.20092) sec. 3.6.1, as in RM-Tools. Channels
    lie along the last axis; the model parameters hold one value per spectrum.
    """
    simple_model = faraday_simple_spectrum(
        lambda_sq_arr_m2=freq_to_lambda2(freq_arr_hz),
        frac_pol=np.expand_dims(frac_pol, -1),
        psi0_deg=np.expand_dims(psi0_deg, -1),
        rm_radm2=np.expand_dims(rm_radm2, -1),
    )
    residual_qu = complex_pol_arr - simple_model
    with np.errstate(divide="ignore", invalid="ignore"):
        norm_q = residual_qu.real / complex_pol_error.real
        norm_u = residual_qu.imag / complex_pol_error.imag
    return StokesSigmaAdd(
        sigma_add_q=calculate_sigma_add(norm_q),
        sigma_add_u=calculate_sigma_add(norm_u),
        sigma_add_p=calculate_sigma_add(np.concatenate([norm_q, norm_u], axis=-1)),
    )


def measure_fdf_complexity(
    phi_arr_radm2: NDArray[np.floating], complex_fdf_arr: NDArray[np.complexfloating]
) -> float:
    # Second moment of clean component spectrum
    return calc_mom2_fdf(complex_fdf_arr=complex_fdf_arr, phi_arr_radm2=phi_arr_radm2)
