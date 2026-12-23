"""RM-synthesis on 1D data"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any, Literal, NamedTuple, get_args

import dask
import dask.array as da
import numpy as np
import polars as pl
from numpy.typing import NDArray

from rm_lite.tools_3d.rmsynth import rmsynth_3d
from rm_lite.utils.arrays import at_precision
from rm_lite.utils.fitting import (
    FitResult,
    ModelErrorType,
    RobustLoss,
    StokesIFitOptions,
    coefficient_errors,
    coefficient_names,
    flux_from_terms,
    interp_model_flux,
    spectrum_power_law_index,
)
from rm_lite.utils.logging import logger
from rm_lite.utils.synthesis import (
    FDFOptions,
    LamSq0Mode,
    NoiseWeightType,
    StokesData,
    StokesIWeighting,
    TheoreticalNoise,
    WeightAlphaMode,
    WeightType,
    _fractional_with_error,
    apply_weight_type,
    compute_lambda_sq_spread,
    compute_rmsynth_params,
    compute_theoretical_noise,
    create_fractional_spectra,
    frame_with_schema,
    get_fdf_parameters,
    get_mask_index,
    get_rmsf_nufft,
    lambda2_to_freq,
    measure_qu_complexity,
    rmsynth_nufft,
    sigma_add_schema,
    stokes_i_template,
)


class FDFArrays(NamedTuple):
    """The dirty FDF; a batch adds a leading spectrum axis"""

    phi_arr_radm2: NDArray[np.floating]
    """Faraday depths"""
    fdf_dirty_complex_arr: NDArray[np.complexfloating]
    """Dirty FDF, in flux units when Stokes I was used"""


class RMSFArrays(NamedTuple):
    """The RMSF; a batch adds a leading spectrum axis"""

    phi2_arr_radm2: NDArray[np.floating]
    """Faraday depths, twice the FDF's range"""
    rmsf_complex_arr: NDArray[np.complexfloating]
    """RMSF"""


class StokesIArrays(NamedTuple):
    """The spectra RM-synthesis was run on, per channel; a batch adds a leading
    spectrum axis"""

    freq_arr_hz: NDArray[np.floating]
    """Frequencies"""
    lambda_sq_arr_m2: NDArray[np.floating]
    """lambda^2"""
    stokes_i_model_arr: NDArray[np.floating]
    """Stokes I model Q/U were divided by; NaN without Stokes I"""
    stokes_i_model_error: NDArray[np.floating]
    """Stokes I model error; NaN where not computed"""
    stokes_i_ref_flux: NDArray[np.floating]
    """Stokes I model at the reference frequency, one per spectrum; NaN without Stokes I"""
    flag_arr: NDArray[np.bool_]
    """True for channels used"""
    complex_pol_arr: NDArray[np.complexfloating]
    """Q + iU, fractional when Stokes I was used"""
    complex_pol_error: NDArray[np.complexfloating]
    """Errors on Q + iU"""


class RMSynth1DResults(NamedTuple):
    """Results of RM-synthesis: tables of scalars, numpy arrays"""

    fdf_parameters: pl.DataFrame
    """FDF parameters, one row"""
    fdf_arrs: FDFArrays
    """Dirty FDF"""
    rmsf_arrs: RMSFArrays
    """RMSF"""
    stokes_i_arrs: StokesIArrays
    """Spectra per channel"""
    stokes_i_terms: pl.DataFrame
    """Fitted Stokes I model terms, one row per term"""


class RMSynth1DBatchResults(NamedTuple):
    """Results of batched RM-synthesis: tables keyed by `spectrum`, numpy arrays
    with a leading spectrum axis"""

    fdf_parameters: pl.DataFrame
    """FDF parameters, one row per spectrum"""
    fdf_arrs: FDFArrays
    """Dirty FDFs, (n_spec, n_phi)"""
    rmsf_arrs: RMSFArrays
    """RMSFs, (n_spec, n_phi_double)"""
    stokes_i_arrs: StokesIArrays
    """Spectra per channel, (n_spec, n_chan)"""
    stokes_i_terms: pl.DataFrame
    """Fitted Stokes I model terms, one row per spectrum and term"""


stokes_i_terms_schema = pl.Schema(
    {
        "term_name": pl.String,
        "term_value": pl.Float64,
        "term_error": pl.Float64,
        "ref_freq_hz": pl.Float64,
        "fit_function": pl.String,
    }
)


def _stokes_i_terms(
    fit_result: FitResult | None,
    ref_freq_hz: float,
    fit_function: Literal["log", "linear"],
    dtype: np.typing.DTypeLike,
) -> pl.DataFrame:
    """The fitted Stokes I model, one row per term, each with `ref_freq_hz` and
    `fit_function` so the table holds the whole model. See `coefficient_names`.
    Empty when nothing was fitted.
    """
    if fit_result is None:
        return frame_with_schema(stokes_i_terms_schema, dtype, {})
    popt = np.asarray(fit_result.popt, dtype=np.float64)
    return frame_with_schema(
        stokes_i_terms_schema,
        dtype,
        {
            "term_name": list(coefficient_names(popt.size, fit_function)),
            "term_value": popt,
            "term_error": coefficient_errors(fit_result.pcov, popt.size),
            "ref_freq_hz": np.full(popt.size, ref_freq_hz),
            "fit_function": [fit_function] * popt.size,
        },
    )


def _spectrum_alpha(
    stokes_data: StokesData,
    fdf_options: FDFOptions,
    fit_options: StokesIFitOptions,
) -> float:
    """The power-law index for the weights, pinned or fitted to this spectrum."""
    if not isinstance(fdf_options.stokes_i_weight_alpha, str):
        return float(fdf_options.stokes_i_weight_alpha)
    model = stokes_data.stokes_i_model_arr
    spectrum = model if model is not None else stokes_data.stokes_i_arr
    assert spectrum is not None
    error = None if model is not None else stokes_data.stokes_i_error_arr
    if model is None:
        # On the channels Q and U have, as the Stokes I model is fitted
        has_qu = np.isfinite(stokes_data.complex_pol_arr) & np.isfinite(
            stokes_data.complex_pol_error
        )
        spectrum = np.where(has_qu, spectrum, np.nan)
    alpha = spectrum_power_law_index(
        stokes_data.freq_arr_hz,
        np.asarray(spectrum, dtype=np.float64),
        np.zeros(len(spectrum)) if error is None else np.asarray(error, np.float64),
        fit_options,
    )
    return alpha if np.isfinite(alpha) else 0.0


def _warn_of_channels(
    message: str,
    affected: NDArray[np.bool_],
    has_qu: NDArray[np.bool_],
    freq_arr_hz: NDArray[np.floating],
) -> None:
    """Log `message` once if any channel is `affected`, with how many and the band
    of the rest for one spectrum, or how many spectra for a batch."""
    if not affected.any():
        return
    n_affected = affected.sum(axis=-1)
    if affected.ndim == 1:
        count = f"{n_affected} of {has_qu.sum()} channels"
        rest_mhz = freq_arr_hz[has_qu & ~affected] / 1e6
        if rest_mhz.size:
            count += (
                f"; the rest cover {rest_mhz.min():.1f} to {rest_mhz.max():.1f} MHz"
            )
    else:
        n_spec = np.count_nonzero(n_affected)
        count = f"{n_spec} of {len(affected)} spectra, up to {n_affected.max()} channels each"
    logger.warning(f"{message} in {count}")


def _drop_without_model(
    freq_arr_hz: NDArray[np.floating],
    complex_pol_arr: NDArray[np.complexfloating],
    stokes_i_model_arr: NDArray[np.floating],
) -> NDArray[np.complexfloating]:
    """Q + iU, blank where the supplied model is, as if it were flagged there."""
    has_qu = np.isfinite(complex_pol_arr)
    has_model = np.isfinite(stokes_i_model_arr)
    _warn_of_channels(
        "Dropped Q/U without a finite Stokes I model",
        has_qu & ~has_model,
        has_qu,
        freq_arr_hz,
    )
    return np.where(has_model, complex_pol_arr, complex_pol_arr.dtype.type(np.nan))


def _warn_if_extrapolated(
    freq_arr_hz: NDArray[np.floating],
    used: NDArray[np.bool_],
    stokes_i_arr: NDArray[np.floating] | None,
    stokes_i_error_arr: NDArray[np.floating] | None,
) -> None:
    """Warn of channels `used` beyond the Stokes I their model was fitted to."""
    assert stokes_i_arr is not None
    assert stokes_i_error_arr is not None
    fitted = used & np.isfinite(stokes_i_arr) & np.isfinite(stokes_i_error_arr)
    low = np.where(fitted, freq_arr_hz, np.inf).min(axis=-1, keepdims=True)
    high = np.where(fitted, freq_arr_hz, -np.inf).max(axis=-1, keepdims=True)
    _warn_of_channels(
        "Stokes I model extrapolated",
        used & ((freq_arr_hz < low) | (freq_arr_hz > high)),
        used,
        freq_arr_hz,
    )


def run_rmsynth(
    freq_arr_hz: NDArray[np.floating],
    complex_pol_arr: NDArray[np.complexfloating],
    complex_pol_error: NDArray[np.complexfloating],
    stokes_i_arr: NDArray[np.floating] | None = None,
    stokes_i_error_arr: NDArray[np.floating] | None = None,
    stokes_i_model_arr: NDArray[np.floating] | None = None,
    stokes_i_model_error: NDArray[np.floating] | None = None,
    phi_max_radm2: float | None = None,
    d_phi_radm2: float | None = None,
    n_samples: float | None = 10.0,
    weight_type: WeightType = "variance",
    robust: float | None = None,
    lam_sq_0_m2: float | LamSq0Mode = "auto",
    do_fit_rmsf: bool = False,
    do_fit_rmsf_real: bool = False,
    rmsf_fitting_size: float = 1.25,
    fit_function: Literal["log", "linear"] = "log",
    fit_order: int = 2,
    stokes_i_robust_loss: RobustLoss = "cauchy",
    stokes_i_f_scale: float = 3.0,
    stokes_i_weighting: StokesIWeighting | None = "global",
    stokes_i_weight_alpha: float | Literal["auto"] = "auto",
    ignore_stokes_i: bool = False,
    moment_threshold_snr: float = 5.0,
    model_error: ModelErrorType | None = None,
    n_error_samples: int = 1000,
    compute_sigma_add: bool = True,
) -> RMSynth1DResults:
    """Run RM-synthesis on one spectrum.

    Q/U channels without Stokes I are used too, divided by the model fitted to the
    channels that have it. If that extrapolates the model there is a warning, and
    a negative `fit_order` is safer.

    Args:
        freq_arr_hz (NDArray[np.floating]): Frequencies in Hz.
        complex_pol_arr (NDArray[np.complexfloating]): Q + iU. Its dtype sets
            the precision: complex64 gives float32 tables and arrays.
        complex_pol_error (NDArray[np.complexfloating]): Q + iU errors.
        stokes_i_arr (NDArray[np.floating] | None, optional): Stokes I.
            Defaults to None.
        stokes_i_error_arr (NDArray[np.floating] | None, optional): Stokes I
            errors. Defaults to None.
        stokes_i_model_arr (NDArray[np.floating] | None, optional): Stokes I
            model, used in place of a fit. Q/U channels where it is not finite are
            dropped, with a warning. Defaults to None.
        stokes_i_model_error (NDArray[np.floating] | None, optional): Error on
            the supplied model. Defaults to None.
        phi_max_radm2 (float | None, optional): Maximum Faraday depth. Defaults to None.
        d_phi_radm2 (float | None, optional): Faraday depth spacing. Defaults to None.
        n_samples (float | None, optional): Samples across the RMSF. Defaults to 10.0.
        weight_type (WeightType, optional): See `rm_lite.tools_3d.rmsynth.rmsynth_3d`.
            Defaults to "variance".
        robust (float | None, optional): Briggs robust parameter. Defaults to None.
        lam_sq_0_m2 (float | LamSq0Mode, optional): Reference lambda^2 in m^2, or
            "auto" for the weighted mean of the channels. Defaults to "auto".
        do_fit_rmsf (bool, optional): Fit the RMSF main lobe. Defaults to False.
        do_fit_rmsf_real (bool, optional): Fit only its real part. Defaults to False.
        rmsf_fitting_size (float, optional): Fit window in analytic FWHMs.
            Defaults to 1.25.
        fit_function ("log" | "linear", optional): Stokes I power law or
            polynomial. Defaults to "log".
        fit_order (int, optional): Stokes I fit order; negative picks the best
            order up to it. Defaults to 2.
        stokes_i_robust_loss (RobustLoss, optional): See `rmsynth_3d`.
            Defaults to "cauchy".
        stokes_i_f_scale (float, optional): See `rmsynth_3d`. Defaults to 3.0.
        stokes_i_weighting ("global", "per_pixel", None, optional): See
            `rmsynth_3d`. Defaults to "global".
        stokes_i_weight_alpha (float | "auto", optional): See `rmsynth_3d`. Pin it
            to give a catalogue of spectra one RMSF. Defaults to "auto".
        ignore_stokes_i (bool, optional): Leave Q/U undivided by Stokes I. Set
            when no Stokes I is given. Defaults to False.
        moment_threshold_snr (float, optional): SNR cut before the moments.
            Defaults to 5.0.
        model_error ("monte_carlo" | "linear" | None, optional): Propagate the
            Stokes I fit covariance into the Q/U errors. Defaults to None.
        n_error_samples (int, optional): Draws for "monte_carlo". Defaults to 1000.
        compute_sigma_add (bool, optional): Measure the excess Q/U scatter;
            otherwise its columns are NaN. Defaults to True.

    Returns:
        RMSynth1DResults: The parameters table, the FDF, RMSF and spectra, and the
            Stokes I terms table.
    """
    stokes_data = StokesData(
        freq_arr_hz=freq_arr_hz,
        complex_pol_arr=complex_pol_arr,
        complex_pol_error=complex_pol_error,
        stokes_i_arr=stokes_i_arr,
        stokes_i_error_arr=stokes_i_error_arr,
        stokes_i_model_arr=stokes_i_model_arr,
        stokes_i_model_error=stokes_i_model_error,
    )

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
    # snr_cut=None: the 1D fractional fit has only one spectrum, so an SNR cut
    # would just silently drop its fractional polarisation.
    fit_options = StokesIFitOptions(
        fit_order=fit_order,
        fit_function=fit_function,
        snr_cut=None,
        robust_loss=stokes_i_robust_loss,
        f_scale=stokes_i_f_scale,
        model_error=model_error,
        n_error_samples=n_error_samples,
    )

    if (
        stokes_i_arr is None or stokes_i_error_arr is None
    ) and stokes_data.stokes_i_model_arr is None:
        logger.warning(
            "Stokes I array/errors or model not provided. No fractional polarization will be calculated."
        )
        ignore_stokes_i = True

    return _run_rmsynth(
        stokes_data=stokes_data,
        fdf_options=fdf_options,
        fit_options=fit_options,
        ignore_stokes_i=ignore_stokes_i,
        moment_threshold_snr=moment_threshold_snr,
        compute_sigma_add=compute_sigma_add,
    )


def _run_rmsynth(
    stokes_data: StokesData,
    fdf_options: FDFOptions,
    fit_options: StokesIFitOptions,
    ignore_stokes_i: bool = False,
    moment_threshold_snr: float = 5.0,
    compute_sigma_add: bool = True,
) -> RMSynth1DResults:
    """Run RM-synthesis on 1D data with packed data

    Args:
        stokes_data (StokesData): Frequency-dependent polarisation data
        fdf_options (FDFOptions): RM-synthesis options
        fit_options (StokesIFitOptions): Stokes I model fitting options
        ignore_stokes_i (bool, optional): Skip the fractional-polarisation step. Defaults to False.
        moment_threshold_snr (float, optional): SNR cut for the Faraday moments. Defaults to 5.0.
        compute_sigma_add (bool, optional): Measure sigma_add, else NaN. Defaults to True.

    Returns:
        RMSynth1DResults: See `run_rmsynth`.
    """
    if not ignore_stokes_i and stokes_data.stokes_i_model_arr is not None:
        stokes_data = stokes_data._replace(
            complex_pol_arr=_drop_without_model(
                stokes_data.freq_arr_hz,
                stokes_data.complex_pol_arr,
                stokes_data.stokes_i_model_arr,
            )
        )

    weighting = (
        fdf_options.stokes_i_weighting
        if not ignore_stokes_i and fdf_options.weight_type in get_args(NoiseWeightType)
        else None
    )
    noise_error = stokes_data.complex_pol_error
    weight_error = noise_error
    if weighting is not None:
        weight_alpha = _spectrum_alpha(stokes_data, fdf_options, fit_options)
        weight_error = noise_error / stokes_i_template(
            stokes_data.freq_arr_hz, weight_alpha
        )

    rmsynth_params = compute_rmsynth_params(
        freq_arr_hz=stokes_data.freq_arr_hz,
        complex_pol_arr=stokes_data.complex_pol_arr,
        complex_pol_error=weight_error,
        fdf_options=fdf_options,
    )

    no_nan_idx = get_mask_index(stokes_data=stokes_data)

    ref_freq_hz = float(lambda2_to_freq(rmsynth_params.lam_sq_0_m2))
    fit_result: FitResult | None = None
    if not ignore_stokes_i:
        fractional_stokes_data = create_fractional_spectra(
            stokes_data=stokes_data,
            ref_freq_hz=ref_freq_hz,
            fit_options=fit_options,
        )
        if fractional_stokes_data is not None:
            stokes_data = fractional_stokes_data.stokes_data
            no_nan_idx = fractional_stokes_data.no_nan_idx
            fit_result = fractional_stokes_data.fit_result
        if fit_result is not None:
            _warn_if_extrapolated(
                stokes_data.freq_arr_hz,
                no_nan_idx,
                stokes_data.stokes_i_arr,
                stokes_data.stokes_i_error_arr,
            )

    # Perform RM-synthesis on the spectrum
    all_flagged = (~no_nan_idx).all()
    if all_flagged:
        msg = "All channels have been masked!"
        logger.warning(msg)

    stokes_i_reference_flux = np.nan
    if not ignore_stokes_i:
        assert stokes_data.stokes_i_model_arr is not None
        assert stokes_data.freq_arr_hz.shape == stokes_data.stokes_i_model_arr.shape
        if fit_result is not None:
            stokes_i_reference_flux = float(
                flux_from_terms(np.asarray(fit_result.popt), fit_options.fit_function)
            )
        elif not all_flagged:
            stokes_i_reference_flux = interp_model_flux(
                ref_freq_hz, stokes_data.freq_arr_hz, stokes_data.stokes_i_model_arr
            )
        else:
            logger.warning("Using mean as reference flux")
            stokes_i_reference_flux = float(np.nanmean(stokes_data.stokes_i_model_arr))

    if weighting == "per_pixel" and stokes_data.stokes_i_model_arr is not None:
        # This spectrum's own model, in place of the power law used up to here.
        shape = stokes_data.stokes_i_model_arr / stokes_i_reference_flux
        rmsynth_params = rmsynth_params._replace(
            weight_arr=apply_weight_type(
                lambda_sq_arr_m2=rmsynth_params.lambda_sq_arr_m2,
                real_qu_error=np.abs(noise_error.real + noise_error.imag) / 2.0 / shape,
                channel_mask=~np.isfinite(stokes_data.complex_pol_arr),
                fdf_options=fdf_options,
                cell_m2=rmsynth_params.cell_m2,
            )
        )

    # Compute after any fractional spectra have been created
    tick = time.time()

    fdf_dirty_arr = rmsynth_nufft(
        complex_pol_arr=stokes_data.complex_pol_arr[no_nan_idx],
        lambda_sq_arr_m2=rmsynth_params.lambda_sq_arr_m2[no_nan_idx],
        phi_arr_radm2=rmsynth_params.phi_arr_radm2,
        weight_arr=rmsynth_params.weight_arr[no_nan_idx],
        lam_sq_0_m2=rmsynth_params.lam_sq_0_m2,
    )

    # Calculate the Rotation Measure Spread Function
    rmsf_result = get_rmsf_nufft(
        lambda_sq_arr_m2=rmsynth_params.lambda_sq_arr_m2,
        phi_arr_radm2=rmsynth_params.phi_arr_radm2,
        weight_arr=rmsynth_params.weight_arr,
        lam_sq_0_m2=rmsynth_params.lam_sq_0_m2,
        mask_arr=~no_nan_idx,
        do_fit_rmsf=fdf_options.do_fit_rmsf,
        do_fit_rmsf_real=fdf_options.do_fit_rmsf_real,
        rmsf_fitting_size=fdf_options.rmsf_fitting_size,
    )

    tock = time.time()
    cpu_time = tock - tick
    logger.info(f"RM-synthesis completed in {cpu_time * 1000:.2f}ms.")

    theoretical_noise = compute_theoretical_noise(
        complex_pol_error=stokes_data.complex_pol_error[no_nan_idx],
        weight_arr=rmsynth_params.weight_arr[no_nan_idx],
    )
    lambda_sq_spread_m2 = compute_lambda_sq_spread(
        complex_pol_error=stokes_data.complex_pol_error[no_nan_idx],
        weight_arr=rmsynth_params.weight_arr[no_nan_idx],
        lambda_sq_arr_m2=rmsynth_params.lambda_sq_arr_m2[no_nan_idx],
    )

    if not ignore_stokes_i:
        fdf_dirty_arr *= stokes_i_reference_flux

        theoretical_noise = theoretical_noise._replace(
            fdf_error_noise=theoretical_noise.fdf_error_noise * stokes_i_reference_flux,
            fdf_q_noise=theoretical_noise.fdf_q_noise * stokes_i_reference_flux,
            fdf_u_noise=theoretical_noise.fdf_u_noise * stokes_i_reference_flux,
        )

    # Measure the parameters of the dirty FDF
    # Use the theoretical noise to calculate uncertainties
    logger.warning(
        "Measuring Faraday moments on a dirty FDF: mom0 and pi_lam_sq_0 carry "
        "RMSF sidelobe flux and read high. Run RM-CLEAN and take the moments "
        "from the clean FDF."
    )
    fdf_parameters = get_fdf_parameters(
        fdf_arr=fdf_dirty_arr,
        phi_arr_radm2=rmsynth_params.phi_arr_radm2,
        fwhm_rmsf_radm2=float(rmsf_result.fwhm_rmsf_arr),
        freq_arr_hz=stokes_data.freq_arr_hz,
        complex_pol_arr=stokes_data.complex_pol_arr,
        lambda_sq_arr_m2=rmsynth_params.lambda_sq_arr_m2,
        lam_sq_0_m2=rmsynth_params.lam_sq_0_m2,
        lambda_sq_spread_m2=lambda_sq_spread_m2,
        stokes_i_reference_flux=stokes_i_reference_flux,
        theoretical_noise=theoretical_noise,
        fit_function=fit_options.fit_function,
        moment_threshold_snr=moment_threshold_snr,
    )
    # The dirty FDF peak is the least-squares Faraday-thin fit to the Q/U data,
    # so it is the model sigma_add measures excess scatter against. Raw, not
    # debiased: the fit to these data, not an estimate of the true amplitude.
    # The peak is rescaled to flux above, so undo that to match the Q/U units.
    sigma_add_columns = dict.fromkeys(sigma_add_schema.names(), np.nan)
    if compute_sigma_add:
        pol_scale = 1.0 if ignore_stokes_i else stokes_i_reference_flux
        sigma_add = measure_qu_complexity(
            freq_arr_hz=stokes_data.freq_arr_hz,
            # Only the channels synthesis used, Q and U together
            complex_pol_arr=np.where(
                no_nan_idx, stokes_data.complex_pol_arr, complex(np.nan, np.nan)
            ),
            complex_pol_error=stokes_data.complex_pol_error,
            frac_pol=fdf_parameters["peak_pi_fit"].item() / pol_scale,
            psi0_deg=fdf_parameters["peak_pa0_fit_deg"].item(),
            rm_radm2=fdf_parameters["peak_rm_fit"].item(),
        ).sigma_add_p
        sigma_add_columns = {
            "sigma_add": float(sigma_add.sigma_add),
            "sigma_add_minus": float(sigma_add.sigma_add_minus),
            "sigma_add_plus": float(sigma_add.sigma_add_plus),
        }
    fdf_parameters = fdf_parameters.hstack(
        frame_with_schema(
            sigma_add_schema, stokes_data.complex_pol_arr.dtype, sigma_add_columns
        )
    )
    dtype = stokes_data.complex_pol_arr.dtype
    no_model = np.full(stokes_data.freq_arr_hz.shape, np.nan)
    model_arr = stokes_data.stokes_i_model_arr
    model_error = stokes_data.stokes_i_model_error
    fdf_arrs = FDFArrays(
        phi_arr_radm2=at_precision(rmsynth_params.phi_arr_radm2, dtype),
        fdf_dirty_complex_arr=at_precision(fdf_dirty_arr, dtype),
    )
    rmsf_arrs = RMSFArrays(
        phi2_arr_radm2=at_precision(rmsf_result.phi_double_arr_radm2, dtype),
        rmsf_complex_arr=at_precision(np.asarray(rmsf_result.rmsf_cube), dtype),
    )
    stokes_i_arrs = StokesIArrays(
        freq_arr_hz=at_precision(stokes_data.freq_arr_hz, dtype),
        lambda_sq_arr_m2=at_precision(rmsynth_params.lambda_sq_arr_m2, dtype),
        stokes_i_model_arr=at_precision(
            no_model if model_arr is None else np.asarray(model_arr), dtype
        ),
        stokes_i_model_error=at_precision(
            no_model if model_error is None else np.asarray(model_error), dtype
        ),
        stokes_i_ref_flux=at_precision(np.asarray(stokes_i_reference_flux), dtype),
        flag_arr=no_nan_idx,
        complex_pol_arr=at_precision(stokes_data.complex_pol_arr, dtype),
        complex_pol_error=at_precision(stokes_data.complex_pol_error, dtype),
    )

    return RMSynth1DResults(
        fdf_parameters,
        fdf_arrs,
        rmsf_arrs,
        stokes_i_arrs,
        _stokes_i_terms(
            fit_result, ref_freq_hz, fit_options.fit_function, fdf_dirty_arr.dtype
        ),
    )


def _as_cube(spectra: NDArray[Any]) -> da.Array:
    """(n_spec, n_chan) spectra as a (n_chan, n_spec, 1) cube for the 3D tools."""
    return da.from_array(np.ascontiguousarray(np.asarray(spectra).T[:, :, np.newaxis]))


def _per_spectrum(value: Any, n_spec: int) -> NDArray[Any]:
    """A computed 3D map (n_spec, 1), or one value for all, as (n_spec,)."""
    return np.broadcast_to(np.asarray(value, dtype=np.float64).reshape(-1), (n_spec,))


def _stokes_i_terms_batch(
    spectrum: pl.Series,
    coeff_arr: NDArray[np.floating] | None,
    coeff_error_arr: NDArray[np.floating] | None,
    order_arr: NDArray[np.floating] | None,
    names: tuple[str, ...] | None,
    ref_freq_hz: NDArray[np.floating],
    fit_function: Literal["log", "linear"],
    dtype: np.typing.DTypeLike,
) -> pl.DataFrame:
    """`_stokes_i_terms` for every spectrum, with a `spectrum` column. Only
    the terms each spectrum's fit kept, so none where it was not fitted."""
    if coeff_arr is None or coeff_error_arr is None or order_arr is None or not names:
        return pl.DataFrame({"spectrum": spectrum.clear()}).hstack(
            frame_with_schema(stokes_i_terms_schema, dtype, {})
        )
    n_terms = np.where(np.isfinite(order_arr), order_arr + 1, 0).astype(int)
    row, term = np.nonzero(np.arange(len(names))[np.newaxis, :] < n_terms[:, None])
    # Indexed, not `gather`, which returns None under Python 3.15 with polars 1.42
    return pl.DataFrame({"spectrum": spectrum[row]}).hstack(
        frame_with_schema(
            stokes_i_terms_schema,
            dtype,
            {
                "term_name": [names[t] for t in term],
                "term_value": coeff_arr[row, term],
                "term_error": coeff_error_arr[row, term],
                "ref_freq_hz": ref_freq_hz[row],
                "fit_function": [fit_function] * row.size,
            },
        )
    )


def run_rmsynth_batch(
    freq_arr_hz: NDArray[np.floating],
    complex_pol_arr: NDArray[np.complexfloating],
    complex_pol_error: NDArray[np.complexfloating],
    stokes_i_arr: NDArray[np.floating] | None = None,
    stokes_i_error_arr: NDArray[np.floating] | None = None,
    stokes_i_model_arr: NDArray[np.floating] | None = None,
    stokes_i_model_error: NDArray[np.floating] | None = None,
    spectrum_ids: Sequence[Any] | NDArray[Any] | None = None,
    phi_max_radm2: float | None = None,
    d_phi_radm2: float | None = None,
    n_samples: float | None = 10.0,
    weight_type: WeightType = "variance",
    robust: float | None = None,
    lam_sq_0_m2: float | LamSq0Mode = "per_pixel",
    do_fit_rmsf: bool = False,
    do_fit_rmsf_real: bool = False,
    rmsf_fitting_size: float = 1.25,
    fit_function: Literal["log", "linear"] = "log",
    fit_order: int = 2,
    stokes_i_robust_loss: RobustLoss = "cauchy",
    stokes_i_f_scale: float = 3.0,
    stokes_i_weighting: StokesIWeighting | None = "global",
    stokes_i_weight_alpha: float | WeightAlphaMode = "per_pixel",
    moment_threshold_snr: float = 5.0,
    model_error: ModelErrorType | None = None,
    n_error_samples: int = 1000,
    compute_sigma_add: bool = True,
) -> RMSynth1DBatchResults:
    """Run RM-synthesis on many spectra on one frequency axis, as a cube.

    `run_rmsynth` for each spectrum, through `rm_lite.tools_3d.rmsynth.rmsynth_3d`.
    Tables have a row per spectrum, keyed by `spectrum`; arrays a leading spectrum
    axis. The options mean what they do in `rmsynth_3d`, with a spectrum for a
    pixel, but the reference lambda^2 and weighting spectral index default to
    "per_pixel": each spectrum's own, so each row is what `run_rmsynth` gives
    that spectrum, whatever else is in the batch. Q/U channels without Stokes I
    are used as there, with one warning for the whole batch.

    Args:
        freq_arr_hz (NDArray[np.floating]): Frequencies in Hz, (n_chan,).
        complex_pol_arr (NDArray[np.complexfloating]): Q + iU, (n_spec, n_chan).
        complex_pol_error (NDArray[np.complexfloating]): Q + iU errors,
            (n_spec, n_chan) or (n_chan,).
        stokes_i_arr (NDArray[np.floating] | None, optional): Stokes I,
            (n_spec, n_chan). Defaults to None.
        stokes_i_error_arr (NDArray[np.floating] | None, optional): Stokes I
            errors, (n_spec, n_chan) or (n_chan,). Defaults to None.
        stokes_i_model_arr (NDArray[np.floating] | None, optional): Stokes I
            model, (n_spec, n_chan), used as in `run_rmsynth`. Defaults to None.
        stokes_i_model_error (NDArray[np.floating] | None, optional): Error on
            `stokes_i_model_arr`, (n_spec, n_chan) or (n_chan,). Defaults to None.
        spectrum_ids (Sequence[Any] | NDArray[Any] | None, optional): Values for
            the `spectrum` column. Defaults to the position in the batch.
        lam_sq_0_m2 (float | LamSq0Mode, optional): Reference lambda^2 in m^2,
            "auto" for one weighted mean over the batch, or "per_pixel" for each
            spectrum's own. Defaults to "per_pixel".
        stokes_i_weight_alpha (float | WeightAlphaMode, optional): Spectral
            index the weights start from, "auto" to fit the batch's mean Stokes I,
            or "per_pixel" to fit each spectrum's own. Defaults to "per_pixel".
        phi_max_radm2, d_phi_radm2, n_samples, weight_type, robust,
            do_fit_rmsf, do_fit_rmsf_real, rmsf_fitting_size, fit_function,
            fit_order, stokes_i_robust_loss, stokes_i_f_scale, stokes_i_weighting,
            moment_threshold_snr, model_error, n_error_samples, compute_sigma_add:
            See `run_rmsynth`.

    Returns:
        RMSynth1DBatchResults: As `run_rmsynth`, per spectrum.
    """
    complex_pol_arr = np.atleast_2d(complex_pol_arr)
    n_spec, n_chan = complex_pol_arr.shape
    spectrum = pl.Series(
        "spectrum", np.arange(n_spec) if spectrum_ids is None else spectrum_ids
    )
    if spectrum.len() != n_spec:
        msg = f"Got {spectrum.len()} spectrum_ids for {n_spec} spectra."
        raise ValueError(msg)
    complex_pol_error = np.broadcast_to(complex_pol_error, (n_spec, n_chan))
    if stokes_i_arr is not None and stokes_i_error_arr is None:
        logger.warning(
            "Stokes I errors not provided. No fractional polarization will be calculated."
        )
        stokes_i_arr = None
    has_stokes_i = stokes_i_arr is not None or stokes_i_model_arr is not None
    if stokes_i_model_arr is not None:
        complex_pol_arr = _drop_without_model(
            freq_arr_hz, complex_pol_arr, stokes_i_model_arr
        )
    qu_flagged = ~(np.isfinite(complex_pol_arr) & np.isfinite(complex_pol_error))
    if stokes_i_arr is not None:
        # As 1D, Stokes I is fitted on the channels Q and U have
        stokes_i_arr = np.where(qu_flagged, np.nan, stokes_i_arr)

    real_dtype = complex_pol_arr.real.dtype
    # The weight 1D takes from the error: the mean of Q and U, squared
    real_qu_error = np.abs(complex_pol_error.real + complex_pol_error.imag) / 2.0
    with np.errstate(divide="ignore"):
        weight_arr = (1.0 / real_qu_error**2).astype(real_dtype)
    # A flagged channel has no weight, as in 1D, so a shared reference skips it
    weight_arr = np.where(qu_flagged, 0, weight_arr).astype(real_dtype)
    shared_error = bool((weight_arr == weight_arr[:1]).all())
    differently_flagged = bool((qu_flagged != qu_flagged[:1]).any())
    with np.errstate(invalid="ignore"):
        weight_shape = weight_arr / np.sum(weight_arr, axis=1, keepdims=True)
    proportional_weights = bool(
        np.allclose(weight_shape, weight_shape[:1], rtol=1e-8, atol=0, equal_nan=True)
    )
    own_alpha = (
        has_stokes_i
        and stokes_i_weighting is not None
        and weight_type in get_args(NoiseWeightType)
        and stokes_i_weight_alpha == "per_pixel"
    )
    if lam_sq_0_m2 == "per_pixel" and not (
        own_alpha or not proportional_weights or differently_flagged
    ):
        # The same reference for every spectrum, so one RMSF is enough
        lam_sq_0_m2 = "auto"
    synth = rmsynth_3d(
        _as_cube(complex_pol_arr.real),
        _as_cube(complex_pol_arr.imag),
        freq_arr_hz,
        weight_arr=weight_arr[0] if shared_error else _as_cube(weight_arr),
        # The noise keeps Q and U apart, as 1D
        complex_pol_error=complex_pol_error[0]
        if bool((complex_pol_error == complex_pol_error[:1]).all())
        else _as_cube(complex_pol_error),
        lam_sq_0_m2=lam_sq_0_m2,
        phi_max_radm2=phi_max_radm2,
        d_phi_radm2=d_phi_radm2,
        n_samples=n_samples,
        weight_type=weight_type,
        robust=robust,
        stokes_i=None if stokes_i_arr is None else _as_cube(stokes_i_arr),
        stokes_i_error=None
        if stokes_i_error_arr is None
        else _as_cube(np.broadcast_to(stokes_i_error_arr, (n_spec, n_chan))),
        stokes_i_model=None
        if stokes_i_model_arr is None
        else _as_cube(stokes_i_model_arr),
        stokes_i_model_error=None
        if stokes_i_model_arr is None or stokes_i_model_error is None
        else _as_cube(np.broadcast_to(stokes_i_model_error, (n_spec, n_chan))),
        fit_order=fit_order,
        fit_function=fit_function,
        stokes_i_snr_cut=None,
        stokes_i_robust_loss=stokes_i_robust_loss,
        stokes_i_f_scale=stokes_i_f_scale,
        stokes_i_weighting=stokes_i_weighting,
        stokes_i_weight_alpha=stokes_i_weight_alpha,
        model_error=model_error,
        n_error_samples=n_error_samples,
        # Each spectrum's own RMSF, as 1D, when they are flagged differently
        per_pixel_rmsf=differently_flagged,
        do_fit_rmsf=do_fit_rmsf,
        do_fit_rmsf_real=do_fit_rmsf_real,
        rmsf_fitting_size=rmsf_fitting_size,
    )
    (
        fdf_cube,
        rmsf_cube,
        fwhm_map,
        lam_sq_0_map,
        lambda_sq_spread_map,
        noise,
        model_cube,
        model_error_cube,
        ref_flux_map,
        ref_freq,
        coeff_cube,
        coeff_error_cube,
        order_map,
    ) = dask.compute(
        synth.fdf_dirty_cube,
        synth.rmsf_cube,
        synth.fwhm_rmsf_map,
        synth.lam_sq_0_map,
        synth.lambda_sq_spread_map,
        synth.theoretical_noise,
        synth.stokes_i_model_cube,
        synth.stokes_i_model_error_cube,
        synth.stokes_i_ref_flux_map,
        synth.stokes_i_ref_freq_hz,
        synth.stokes_i_coeff_cube,
        synth.stokes_i_coeff_error_cube,
        synth.stokes_i_model_order_map,
    )

    def spectra(cube: NDArray[Any] | None) -> NDArray[Any] | None:
        return None if cube is None else np.asarray(cube)[:, :, 0].T

    fdf_arr = spectra(fdf_cube)
    assert fdf_arr is not None
    model_arr = spectra(model_cube)
    model_error_arr = spectra(model_error_cube)
    theoretical_noise = TheoreticalNoise(
        *(_per_spectrum(field, n_spec) for field in noise)
    )
    lam_sq_0_arr = _per_spectrum(lam_sq_0_map, n_spec)
    fwhm_arr = _per_spectrum(
        synth.fwhm_rmsf_radm2 if fwhm_map is None else fwhm_map, n_spec
    )
    ref_flux_arr = _per_spectrum(
        np.nan if ref_flux_map is None else ref_flux_map, n_spec
    )

    # As 1D, the Q/U that RM-synthesis saw: fractional, with the model error
    # added to their errors when there is one
    frac_pol_arr, frac_pol_error = complex_pol_arr, complex_pol_error
    flag_arr = (
        np.isfinite(complex_pol_arr)
        & np.isfinite(complex_pol_error)
        & np.isfinite(freq_arr_hz)
    )
    if model_arr is not None:
        division_error = (
            np.zeros_like(model_arr) if model_error_arr is None else model_error_arr
        )
        q_frac, q_error = _fractional_with_error(
            complex_pol_arr.real, complex_pol_error.real, model_arr, division_error
        )
        u_frac, u_error = _fractional_with_error(
            complex_pol_arr.imag, complex_pol_error.imag, model_arr, division_error
        )
        frac_pol_arr, frac_pol_error = q_frac + 1j * u_frac, q_error + 1j * u_error
        flag_arr &= np.isfinite(model_arr)
        if stokes_i_model_arr is None:
            _warn_if_extrapolated(
                freq_arr_hz, flag_arr, stokes_i_arr, stokes_i_error_arr
            )

    fdf_parameters = get_fdf_parameters(
        fdf_arr=fdf_arr,
        phi_arr_radm2=synth.phi_arr_radm2,
        fwhm_rmsf_radm2=fwhm_arr,
        freq_arr_hz=freq_arr_hz,
        complex_pol_arr=complex_pol_arr,
        lambda_sq_arr_m2=synth.lambda_sq_arr_m2,
        lam_sq_0_m2=lam_sq_0_arr,
        lambda_sq_spread_m2=_per_spectrum(lambda_sq_spread_map, n_spec),
        stokes_i_reference_flux=ref_flux_arr,
        theoretical_noise=theoretical_noise,
        fit_function=fit_function,
        moment_threshold_snr=moment_threshold_snr,
    )
    sigma_add_columns: dict[str, Any] = dict.fromkeys(
        sigma_add_schema.names(), np.full(n_spec, np.nan)
    )
    if compute_sigma_add:
        # Against the dirty FDF peak, back in the Q/U units, as `run_rmsynth`
        pol_scale = ref_flux_arr if has_stokes_i else 1.0
        sigma_add = measure_qu_complexity(
            freq_arr_hz=freq_arr_hz,
            # Only the channels synthesis used, Q and U together
            complex_pol_arr=np.where(flag_arr, frac_pol_arr, complex(np.nan, np.nan)),
            complex_pol_error=frac_pol_error,
            frac_pol=fdf_parameters["peak_pi_fit"].to_numpy() / pol_scale,
            psi0_deg=fdf_parameters["peak_pa0_fit_deg"].to_numpy(),
            rm_radm2=fdf_parameters["peak_rm_fit"].to_numpy(),
        ).sigma_add_p
        sigma_add_columns = {
            "sigma_add": sigma_add.sigma_add,
            "sigma_add_minus": sigma_add.sigma_add_minus,
            "sigma_add_plus": sigma_add.sigma_add_plus,
        }
    fdf_parameters = pl.DataFrame([spectrum]).hstack(
        fdf_parameters.hstack(
            frame_with_schema(
                sigma_add_schema, complex_pol_arr.dtype, sigma_add_columns
            )
        )
    )

    dtype = complex_pol_arr.dtype
    n_phi_double = synth.phi_double_arr_radm2.size
    rmsf_arr = (
        np.broadcast_to(synth.rmsf_arr, (n_spec, n_phi_double))
        if rmsf_cube is None
        else spectra(rmsf_cube)
    )
    no_model = np.full((n_spec, n_chan), np.nan)

    def each(arr: NDArray[Any]) -> NDArray[Any]:
        """A shared array, at the data's precision, as a view per spectrum."""
        shared = at_precision(np.asarray(arr), dtype)
        return np.broadcast_to(shared, (n_spec, *shared.shape))

    return RMSynth1DBatchResults(
        fdf_parameters=fdf_parameters,
        fdf_arrs=FDFArrays(
            phi_arr_radm2=each(synth.phi_arr_radm2),
            fdf_dirty_complex_arr=at_precision(fdf_arr, dtype),
        ),
        rmsf_arrs=RMSFArrays(
            phi2_arr_radm2=each(synth.phi_double_arr_radm2),
            rmsf_complex_arr=at_precision(np.asarray(rmsf_arr), dtype),
        ),
        stokes_i_arrs=StokesIArrays(
            freq_arr_hz=each(freq_arr_hz),
            lambda_sq_arr_m2=each(synth.lambda_sq_arr_m2),
            stokes_i_model_arr=at_precision(
                no_model if model_arr is None else model_arr, dtype
            ),
            stokes_i_model_error=at_precision(
                no_model if model_error_arr is None else model_error_arr, dtype
            ),
            stokes_i_ref_flux=at_precision(ref_flux_arr, dtype),
            flag_arr=flag_arr,
            complex_pol_arr=at_precision(frac_pol_arr, dtype),
            complex_pol_error=at_precision(frac_pol_error, dtype),
        ),
        stokes_i_terms=_stokes_i_terms_batch(
            spectrum,
            spectra(coeff_cube),
            spectra(coeff_error_cube),
            None if order_map is None else _per_spectrum(order_map, n_spec),
            synth.stokes_i_coeff_names,
            _per_spectrum(np.nan if ref_freq is None else ref_freq, n_spec),
            fit_function,
            dtype,
        ),
    )
