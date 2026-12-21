"""RM-CLEAN on 1D data"""

from __future__ import annotations

from typing import Literal, NamedTuple, cast

import numpy as np
import polars as pl
from numpy.typing import NDArray

from rm_lite.tools_1d.rmsynth import RMSynth1DBatchResults, RMSynth1DResults
from rm_lite.utils.arrays import at_precision
from rm_lite.utils.clean import (
    MultiscaleOptions,
    RMCleanOptions,
    RMSynthArrays,
    rmclean,
)
from rm_lite.utils.logging import logger
from rm_lite.utils.synthesis import (
    TheoreticalNoise,
    _interp_rows,
    frame_with_schema,
    get_fdf_parameters,
    lambda2_to_freq,
    sigma_add_schema,
)

rmclean_scalar_schema = pl.Schema(
    {
        "mask": pl.Float64,
        "threshold": pl.Float64,
        "n_iter": pl.Int64,
        "n_sub_minor_iter": pl.Int64,
    }
)


class RMCleanArrays(NamedTuple):
    """The FDFs before and after RM-CLEAN; a batch adds a leading spectrum axis"""

    phi_arr_radm2: NDArray[np.floating]
    """Faraday depths"""
    fdf_dirty_complex_arr: NDArray[np.complexfloating]
    """Dirty FDF"""
    fdf_clean_complex_arr: NDArray[np.complexfloating]
    """Clean FDF: the model restored with the clean beam, plus the residual"""
    fdf_model_complex_arr: NDArray[np.complexfloating]
    """Clean components"""
    fdf_residual_complex_arr: NDArray[np.complexfloating]
    """Residual FDF"""


class RMClean1DResults(NamedTuple):
    """Results of RM-CLEAN: tables of scalars, numpy arrays"""

    fdf_parameters: pl.DataFrame
    """FDF parameters of the clean FDF, one row"""
    fdf_arrs: RMCleanArrays
    """FDFs"""
    clean_parameters: pl.DataFrame
    """RM-CLEAN mask, threshold and iterations, one row"""


class RMClean1DBatchResults(NamedTuple):
    """Results of batched RM-CLEAN: tables keyed by `spectrum`, numpy arrays with
    a leading spectrum axis"""

    fdf_parameters: pl.DataFrame
    """FDF parameters of the clean FDFs, one row per spectrum"""
    fdf_arrs: RMCleanArrays
    """FDFs, (n_spec, n_phi)"""
    clean_parameters: pl.DataFrame
    """RM-CLEAN mask, threshold and iterations, one row per spectrum"""


def run_rmclean_from_synth(
    rm_synth_1d_results: RMSynth1DResults,
    auto_mask: float = 7,
    auto_threshold: float = 1,
    max_iter: int = 100_000,
    gain: float = 0.1,
    cycle_factor: float = 0.1,
    noise_samples: int | None = 256,
    clark: bool = True,
    mask_arr: NDArray[np.bool_] | None = None,
    moment_threshold_snr: float = 5.0,
    multiscale: bool = False,
    multiscale_scales: NDArray[np.float64] | None = None,
    multiscale_n_scales: int | None = None,
    multiscale_kernel: Literal["tapered_quad", "gaussian"] = "tapered_quad",
    multiscale_max_iter_sub_minor: int = 10_000,
    multiscale_sub_minor_fraction: float = 0.5,
    multiscale_selection_margin: float = 0.08,
) -> RMClean1DResults:
    """Run RM-CLEAN on the results of RM-synth.

    Args:
        rm_synth_1d_results (RMSynth1DResults): Results from RM-synth.
        auto_mask (float, optional): Masking threshold in SNR. Defaults to 7.
        auto_threshold (float, optional): Cleaning threshold in SNR. Defaults to 1.
        max_iter (int, optional): Maximum CLEAN iterations. Defaults to 10_000.
        gain (float, optional): CLEAN gain. Defaults to 0.1.
        cycle_factor (float, optional): Regrow the adaptive mask when the peak falls to this fraction of its last value. Defaults to 0.1.
        noise_samples (int | None, optional): Most off-source channels for the adaptive mask's noise estimate; None for all. Defaults to 256.
        clark (bool, optional): Clark minor cycles, see `rm_lite.utils.clean.RMCleanOptions`. Defaults to True.
        mask_arr (NDArray[np.bool_] | None, optional): Optional mask array. Defaults to None.
        moment_threshold_snr (float, optional): SNR cut (times the theoretical FDF noise) applied to the clean FDF amplitudes before computing the Faraday moments. Defaults to 5.0.
        multiscale (bool, optional): Use multiscale RM-CLEAN (recovers Faraday-thick structure). Defaults to False.
        multiscale_scales (NDArray[np.float64] | None, optional): Explicit scales (RMSF FWHM units); None auto-selects from the RMSF max scale.
        multiscale_n_scales (int | None, optional): Cap on the auto scale count.
        multiscale_kernel ("tapered_quad" | "gaussian", optional): Scale kernel. Defaults to "tapered_quad".
        multiscale_max_iter_sub_minor (int, optional): Max sub-minor iterations per scale. Defaults to 10_000.
        multiscale_sub_minor_fraction (float, optional): Sub-minor re-selection fraction. Defaults to 0.5.
        multiscale_selection_margin (float, optional): Hybrid scale-selection parsimony margin in [0, 1). Among scales within this fraction of the best matched-filter score the smallest is chosen, keeping points on the delta scale. Defaults to 0.08.

    Returns:
        RMClean1DResults: RM-CLEAN results: `fdf_parameters`, `fdf_arrs`, `clean_parameters`.
    """
    fdf_arrs = rm_synth_1d_results.fdf_arrs
    rmsf_arrs = rm_synth_1d_results.rmsf_arrs
    fdf_parameters = rm_synth_1d_results.fdf_parameters
    stokes_i_arrs = rm_synth_1d_results.stokes_i_arrs

    theoretical_noise = TheoreticalNoise(
        fdf_error_noise=fdf_parameters["fdf_error_noise"].item(),
        fdf_q_noise=fdf_parameters["fdf_q_noise"].item(),
        fdf_u_noise=fdf_parameters["fdf_u_noise"].item(),
    )

    logger.info(f"Theoretical noise: {theoretical_noise}")

    mask = auto_mask * theoretical_noise.fdf_error_noise
    threshold = auto_threshold * theoretical_noise.fdf_error_noise

    logger.info(
        f"Auto mask: {mask:0.2f}, Auto threshold: {threshold:0.2f}, Max iterations: {max_iter}, Gain: {gain}"
    )

    # The axes in double precision whatever the data's, as the functions below take them
    freq_arr_hz = stokes_i_arrs.freq_arr_hz.astype(np.float64)
    phi_arr_radm2 = fdf_arrs.phi_arr_radm2.astype(np.float64)
    # np.interp needs ascending frequency, and the band may be stored descending
    freq_order = np.argsort(freq_arr_hz)
    stokes_i_reference_flux = float(
        np.interp(
            lambda2_to_freq(fdf_parameters["lam_sq_0_m2"].item()),
            freq_arr_hz[freq_order],
            stokes_i_arrs.stokes_i_model_arr[freq_order],
        )
    )

    fdf_dirty_arr = fdf_arrs.fdf_dirty_complex_arr

    multiscale_options = (
        MultiscaleOptions(
            scales=multiscale_scales,
            n_scales=multiscale_n_scales,
            kernel=multiscale_kernel,
            max_iter_sub_minor=multiscale_max_iter_sub_minor,
            sub_minor_fraction=multiscale_sub_minor_fraction,
            selection_margin=multiscale_selection_margin,
        )
        if multiscale
        else None
    )

    rm_clean_results = rmclean(
        RMSynthArrays(
            dirty_fdf_arr=fdf_dirty_arr,
            phi_arr_radm2=phi_arr_radm2,
            rmsf_arr=rmsf_arrs.rmsf_complex_arr,
            phi_double_arr_radm2=rmsf_arrs.phi2_arr_radm2.astype(np.float64),
            fwhm_rmsf_arr=fdf_parameters["fwhm_rmsf_radm2"].to_numpy(),
            fdf_mask_arr=mask_arr,
        ),
        RMCleanOptions(
            mask=mask,
            threshold=threshold,
            max_iter=max_iter,
            gain=gain,
            fdf_noise=float(theoretical_noise.fdf_error_noise),
            cycle_factor=cycle_factor,
            noise_samples=noise_samples,
            clark=clark,
        ),
        multiscale_options=multiscale_options,
        phi_max_scale_radm2=fdf_parameters["phi_max_scale_radm2"].item(),
    )
    (
        clean_fdf_arr,
        model_fdf_arr,
        clean_iter_arr,
        resid_fdf_arr,
        sub_minor_iter_arr,
    ) = rm_clean_results

    fdf_parameters = get_fdf_parameters(
        fdf_arr=rm_clean_results.clean_fdf_arr,
        phi_arr_radm2=phi_arr_radm2,
        fwhm_rmsf_radm2=fdf_parameters["fwhm_rmsf_radm2"].item(),
        freq_arr_hz=freq_arr_hz,
        complex_pol_arr=stokes_i_arrs.complex_pol_arr,
        lambda_sq_arr_m2=stokes_i_arrs.lambda_sq_arr_m2.astype(np.float64),
        lam_sq_0_m2=fdf_parameters["lam_sq_0_m2"].item(),
        stokes_i_reference_flux=stokes_i_reference_flux,
        theoretical_noise=theoretical_noise,
        fit_function=cast(
            "Literal['log', 'linear']",
            fdf_parameters["fit_function"].item(),
        ),
        moment_threshold_snr=moment_threshold_snr,
        # sigma_add depends only on the Q/U data, which RM-CLEAN does not change
    ).hstack(rm_synth_1d_results.fdf_parameters.select(sigma_add_schema.names()))

    dtype = fdf_dirty_arr.dtype
    rmclean_arrs = RMCleanArrays(
        phi_arr_radm2=fdf_arrs.phi_arr_radm2,
        fdf_dirty_complex_arr=fdf_dirty_arr,
        fdf_clean_complex_arr=at_precision(np.asarray(clean_fdf_arr), dtype),
        fdf_model_complex_arr=at_precision(np.asarray(model_fdf_arr), dtype),
        fdf_residual_complex_arr=at_precision(np.asarray(resid_fdf_arr), dtype),
    )

    clean_parameters = frame_with_schema(
        rmclean_scalar_schema,
        clean_fdf_arr.dtype,
        {
            "mask": mask,
            "threshold": threshold,
            "n_iter": clean_iter_arr.item(),
            "n_sub_minor_iter": sub_minor_iter_arr.item(),
        },
    )

    return RMClean1DResults(
        fdf_parameters=fdf_parameters,
        fdf_arrs=rmclean_arrs,
        clean_parameters=clean_parameters,
    )


def run_rmclean_from_synth_batch(
    rm_synth_1d_results: RMSynth1DBatchResults,
    auto_mask: float = 7,
    auto_threshold: float = 1,
    max_iter: int = 100_000,
    gain: float = 0.1,
    cycle_factor: float = 0.1,
    noise_samples: int | None = 256,
    clark: bool = True,
    mask_arr: NDArray[np.bool_] | None = None,
    moment_threshold_snr: float = 5.0,
    multiscale: bool = False,
    multiscale_scales: NDArray[np.float64] | None = None,
    multiscale_n_scales: int | None = None,
    multiscale_kernel: Literal["tapered_quad", "gaussian"] = "tapered_quad",
    multiscale_max_iter_sub_minor: int = 10_000,
    multiscale_sub_minor_fraction: float = 0.5,
    multiscale_selection_margin: float = 0.08,
) -> RMClean1DBatchResults:
    """Run RM-CLEAN on the results of `run_rmsynth_batch`.

    As `run_rmclean_from_synth` for each spectrum, in one call. The mask and
    threshold scale with each spectrum's own theoretical noise.

    Args:
        rm_synth_1d_results (RMSynth1DBatchResults): Results from `run_rmsynth_batch`.
        auto_mask (float, optional): Masking threshold in SNR. Defaults to 7.
        auto_threshold (float, optional): Cleaning threshold in SNR. Defaults to 1.
        max_iter (int, optional): Maximum CLEAN iterations. Defaults to 100_000.
        gain (float, optional): CLEAN gain. Defaults to 0.1.
        cycle_factor (float, optional): Regrow the adaptive mask when the peak falls to this fraction of its last value. Defaults to 0.1.
        noise_samples (int | None, optional): Most off-source channels for the adaptive mask's noise estimate; None for all. Defaults to 256.
        clark (bool, optional): Clark minor cycles, see `rm_lite.utils.clean.RMCleanOptions`. Defaults to True.
        mask_arr (NDArray[np.bool_] | None, optional): Optional mask array, shape (n_spec, n_phi). Defaults to None.
        moment_threshold_snr (float, optional): SNR cut (times the theoretical FDF noise) applied to the clean FDF amplitudes before computing the Faraday moments. Defaults to 5.0.
        multiscale (bool, optional): Use multiscale RM-CLEAN (recovers Faraday-thick structure). Defaults to False.
        multiscale_scales (NDArray[np.float64] | None, optional): Explicit scales (RMSF FWHM units); None auto-selects from the RMSF max scale.
        multiscale_n_scales (int | None, optional): Cap on the auto scale count.
        multiscale_kernel ("tapered_quad" | "gaussian", optional): Scale kernel. Defaults to "tapered_quad".
        multiscale_max_iter_sub_minor (int, optional): Max sub-minor iterations per scale. Defaults to 10_000.
        multiscale_sub_minor_fraction (float, optional): Sub-minor re-selection fraction. Defaults to 0.5.
        multiscale_selection_margin (float, optional): Hybrid scale-selection parsimony margin in [0, 1). Among scales within this fraction of the best matched-filter score the smallest is chosen, keeping points on the delta scale. Defaults to 0.08.

    Returns:
        RMClean1DBatchResults: As `run_rmclean_from_synth`, one row per spectrum and
            arrays with a leading n_spec axis.
    """
    fdf_arrs = rm_synth_1d_results.fdf_arrs
    rmsf_arrs = rm_synth_1d_results.rmsf_arrs
    synth_parameters = rm_synth_1d_results.fdf_parameters
    stokes_i_arrs = rm_synth_1d_results.stokes_i_arrs

    theoretical_noise = TheoreticalNoise(
        fdf_error_noise=synth_parameters["fdf_error_noise"].to_numpy(),
        fdf_q_noise=synth_parameters["fdf_q_noise"].to_numpy(),
        fdf_u_noise=synth_parameters["fdf_u_noise"].to_numpy(),
    )
    mask = auto_mask * theoretical_noise.fdf_error_noise
    threshold = auto_threshold * theoretical_noise.fdf_error_noise

    # The axes are shared by every spectrum, in double precision as below
    freq_arr_hz = stokes_i_arrs.freq_arr_hz[0].astype(np.float64)
    phi_arr_radm2 = fdf_arrs.phi_arr_radm2[0].astype(np.float64)
    lam_sq_0_arr = synth_parameters["lam_sq_0_m2"].to_numpy().astype(np.float64)
    fwhm_rmsf_radm2 = float(synth_parameters["fwhm_rmsf_radm2"][0])
    freq_order = np.argsort(freq_arr_hz)
    stokes_i_reference_flux = _interp_rows(
        lambda2_to_freq(lam_sq_0_arr),
        freq_arr_hz[freq_order],
        stokes_i_arrs.stokes_i_model_arr[:, freq_order].astype(np.float64),
    )

    fdf_dirty_arr = fdf_arrs.fdf_dirty_complex_arr
    rmsf_arr = rmsf_arrs.rmsf_complex_arr
    # A shared RMSF is a broadcast view: its transpose keeps the zero stride,
    # so `rmclean` takes it once
    multiscale_options = (
        MultiscaleOptions(
            scales=multiscale_scales,
            n_scales=multiscale_n_scales,
            kernel=multiscale_kernel,
            max_iter_sub_minor=multiscale_max_iter_sub_minor,
            sub_minor_fraction=multiscale_sub_minor_fraction,
            selection_margin=multiscale_selection_margin,
        )
        if multiscale
        else None
    )
    clean_fdf_arr, model_fdf_arr, clean_iter_arr, resid_fdf_arr, sub_minor_iter_arr = (
        rmclean(
            RMSynthArrays(
                dirty_fdf_arr=fdf_dirty_arr.T,
                phi_arr_radm2=phi_arr_radm2,
                rmsf_arr=rmsf_arr.T,
                phi_double_arr_radm2=rmsf_arrs.phi2_arr_radm2[0].astype(np.float64),
                fwhm_rmsf_arr=np.array(fwhm_rmsf_radm2),
                fdf_mask_arr=None if mask_arr is None else mask_arr.T,
            ),
            RMCleanOptions(
                mask=mask,
                threshold=threshold,
                max_iter=max_iter,
                gain=gain,
                fdf_noise=theoretical_noise.fdf_error_noise,
                cycle_factor=cycle_factor,
                noise_samples=noise_samples,
                clark=clark,
            ),
            multiscale_options=multiscale_options,
            phi_max_scale_radm2=float(synth_parameters["phi_max_scale_radm2"][0]),
        )
    )

    spectrum = synth_parameters.select("spectrum")
    fdf_parameters = spectrum.hstack(
        get_fdf_parameters(
            fdf_arr=np.asarray(clean_fdf_arr).T,
            phi_arr_radm2=phi_arr_radm2,
            fwhm_rmsf_radm2=fwhm_rmsf_radm2,
            freq_arr_hz=freq_arr_hz,
            complex_pol_arr=stokes_i_arrs.complex_pol_arr,
            lambda_sq_arr_m2=stokes_i_arrs.lambda_sq_arr_m2[0].astype(np.float64),
            lam_sq_0_m2=lam_sq_0_arr,
            stokes_i_reference_flux=stokes_i_reference_flux,
            theoretical_noise=theoretical_noise,
            fit_function=cast(
                "Literal['log', 'linear']", str(synth_parameters["fit_function"][0])
            ),
            moment_threshold_snr=moment_threshold_snr,
            # sigma_add depends only on the Q/U data, which RM-CLEAN does not change
        )
    ).hstack(synth_parameters.select(sigma_add_schema.names()))

    dtype = fdf_dirty_arr.dtype
    rmclean_arrs = RMCleanArrays(
        phi_arr_radm2=fdf_arrs.phi_arr_radm2,
        fdf_dirty_complex_arr=fdf_dirty_arr,
        fdf_clean_complex_arr=at_precision(np.asarray(clean_fdf_arr).T, dtype),
        fdf_model_complex_arr=at_precision(np.asarray(model_fdf_arr).T, dtype),
        fdf_residual_complex_arr=at_precision(np.asarray(resid_fdf_arr).T, dtype),
    )
    clean_parameters = spectrum.hstack(
        frame_with_schema(
            rmclean_scalar_schema,
            dtype,
            {
                "mask": mask,
                "threshold": threshold,
                "n_iter": clean_iter_arr,
                "n_sub_minor_iter": sub_minor_iter_arr,
            },
        )
    )

    return RMClean1DBatchResults(
        fdf_parameters=fdf_parameters,
        fdf_arrs=rmclean_arrs,
        clean_parameters=clean_parameters,
    )
