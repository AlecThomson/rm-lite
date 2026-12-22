"""Tests for the RM synthesis and related tools"""

from __future__ import annotations

import logging
from importlib import resources
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray
from rm_lite.tools_1d.rmclean import (
    run_rmclean_from_synth,
    run_rmclean_from_synth_batch,
)
from rm_lite.tools_1d.rmsynth import (
    RMSynth1DBatchResults,
    RMSynth1DResults,
    run_rmsynth,
    run_rmsynth_batch,
)
from rm_lite.utils import clean as clean_mod
from rm_lite.utils.fitting import power_law
from rm_lite.utils.logging import logger
from rm_lite.utils.synthesis import (
    FWHM,
    TheoreticalNoise,
    calc_faraday_peaks,
    freq_to_lambda2,
    get_fdf_parameters,
    get_fwhm_rmsf,
    lambda2_to_freq,
    make_phi_arr,
    rmsynth_nufft,
    sigma_add_schema,
)


class MockData(NamedTuple):
    freqs: NDArray[np.floating]
    lsq: NDArray[np.floating]
    stokes_i: NDArray[np.floating]
    stokes_q: NDArray[np.floating]
    stokes_u: NDArray[np.floating]


class MockModel(NamedTuple):
    flux: float
    frac_pol: float
    rm: float
    pa_0: float
    fwhm: float


@pytest.fixture
def data_path() -> Path:
    """The packaged test data directory."""
    return Path(resources.files("rm_lite.data.tests"))  # type: ignore[arg-type]


@pytest.fixture
def racs_model() -> MockModel:
    """A RACS-like source, drawn from a fixed seed."""
    # An unseeded draw sometimes lands on an aliased Faraday depth, where the moment
    # assertions legitimately fail.
    rng = np.random.default_rng(1234)
    fwhm = 49.57
    rm = rng.uniform(-1000, 1000)
    pa = rng.uniform(0, 180)
    frac_pol = rng.uniform(0.5, 0.7)
    flux = rng.uniform(1, 10)

    return MockModel(flux, frac_pol, rm, pa, fwhm)


@pytest.fixture
def racs_data(racs_model):
    freqs = (np.arange(744, 1032, 1) * 1e6).astype(np.float64)
    lsq = freq_to_lambda2(freqs)
    stokes_i = np.ones_like(freqs) * racs_model.flux
    stokes_q = (
        stokes_i
        * racs_model.frac_pol
        * np.cos(2 * racs_model.rm * lsq + 2 * racs_model.pa_0)
    )
    stokes_u = (
        stokes_i
        * racs_model.frac_pol
        * np.sin(2 * racs_model.rm * lsq + 2 * racs_model.pa_0)
    )
    return MockData(freqs, lsq, stokes_i, stokes_q, stokes_u)


def test_get_fwhm_rmsf(racs_data, racs_model):
    assert np.allclose(racs_data.lsq, freq_to_lambda2(lambda2_to_freq(racs_data.lsq)))
    fwhm: FWHM = get_fwhm_rmsf(racs_data.lsq)
    assert np.isclose(fwhm.fwhm_rmsf_radm2, racs_model.fwhm, atol=1)
    assert np.isclose(
        fwhm.d_lambda_sq_rms_m2, np.sqrt(np.nanmean(np.diff(racs_data.lsq) ** 2))
    )
    assert np.isclose(
        fwhm.lambda_sq_range_m2,
        np.nanmax(racs_data.lsq) - np.nanmin(racs_data.lsq),
    )


def test_rmsynth_nufft(racs_data: MockData, racs_model: MockModel):
    phis = make_phi_arr(
        phi_max_radm2=1000,
        d_phi_radm2=1,
    )
    fdf_dirty = rmsynth_nufft(
        complex_pol_arr=racs_data.stokes_q + 1j * racs_data.stokes_u,
        lambda_sq_arr_m2=racs_data.lsq,
        phi_arr_radm2=phis,
        weight_arr=np.ones_like(racs_data.stokes_q),
        lam_sq_0_m2=float(np.mean(racs_data.lsq)),
    )

    peak_rm = phis[np.argmax(np.abs(fdf_dirty))]
    assert np.isclose(peak_rm, racs_model.rm, atol=1)


@pytest.mark.filterwarnings(
    "ignore: Covariance of the parameters could not be estimated"
)
@pytest.mark.parametrize(
    ("in_dtype", "pol_dtype", "float_type"),
    [
        (np.float32, np.complex64, pl.Float32),
        (np.float64, np.complex128, pl.Float64),
    ],
)
def test_run_rmsynth_follows_the_input_precision(
    racs_data: MockData, racs_model: MockModel, in_dtype, pol_dtype, float_type
):
    """Single-precision input gives single-precision tables and arrays, and the
    same RM."""
    complex_data = (racs_data.stokes_q + 1j * racs_data.stokes_u).astype(pol_dtype)
    complex_error = np.full(racs_data.stokes_q.shape, 1e-3 + 1e-3j, dtype=pol_dtype)

    synth = run_rmsynth(
        freq_arr_hz=racs_data.freqs.astype(in_dtype),
        complex_pol_arr=complex_data,
        complex_pol_error=complex_error,
        stokes_i_arr=racs_data.stokes_i.astype(in_dtype),
        stokes_i_error_arr=np.full(racs_data.stokes_i.shape, 1e-3, dtype=in_dtype),
    )
    clean = run_rmclean_from_synth(synth)

    frames = (
        synth.fdf_parameters,
        synth.stokes_i_terms,
        clean.fdf_parameters,
        clean.clean_parameters,
    )
    for frame in frames:
        floats = {dtype for dtype in frame.schema.values() if dtype.is_float()}
        assert floats <= {float_type}, frame.schema
    expected = {np.dtype(in_dtype), np.dtype(pol_dtype), np.dtype(bool)}
    for arrays in (
        synth.fdf_arrs,
        synth.rmsf_arrs,
        synth.stokes_i_arrs,
        clean.fdf_arrs,
    ):
        for name, arr in arrays._asdict().items():
            assert arr.dtype in expected, (name, arr.dtype)

    assert np.isclose(synth.fdf_parameters["peak_rm_fit"][0], racs_model.rm, atol=1)
    assert np.isclose(clean.fdf_parameters["peak_rm_fit"][0], racs_model.rm, atol=1)


@pytest.mark.filterwarnings(
    "ignore: Covariance of the parameters could not be estimated"
)
def test_run_rmsynth_takes_float32_data_on_a_float64_axis(
    racs_data: MockData, racs_model: MockModel
) -> None:
    """FITS data is usually float32 while its frequency axis, from the header, is
    float64. The data sets the precision. Typed, so mypy checks the call too."""
    stokes_q: NDArray[np.float32] = racs_data.stokes_q.astype(np.float32)
    stokes_u: NDArray[np.float32] = racs_data.stokes_u.astype(np.float32)
    stokes_i: NDArray[np.float32] = racs_data.stokes_i.astype(np.float32)
    error: NDArray[np.float32] = np.full(stokes_i.shape, 1e-3, dtype=np.float32)
    freq_arr_hz: NDArray[np.float64] = racs_data.freqs.astype(np.float64)

    synth = run_rmsynth(
        freq_arr_hz=freq_arr_hz,
        complex_pol_arr=(stokes_q + 1j * stokes_u).astype(np.complex64),
        complex_pol_error=(error + 1j * error).astype(np.complex64),
        stokes_i_arr=stokes_i,
        stokes_i_error_arr=error,
    )

    floats = {
        dtype for dtype in synth.fdf_parameters.schema.values() if dtype.is_float()
    }
    assert floats == {pl.Float32}
    assert synth.fdf_arrs.fdf_dirty_complex_arr.dtype == np.complex64
    assert np.isclose(synth.fdf_parameters["peak_rm_fit"][0], racs_model.rm, atol=1)


def test_rmclean_keeps_the_synthesis_sigma_add(racs_data: MockData):
    """sigma_add is a property of the Q/U data, so RM-CLEAN must not change it."""
    # Two blended components, so the clean peak moves off the dirty one.
    pol = 0.6 * np.exp(2j * 100 * racs_data.lsq) + 0.3 * np.exp(
        2j * (150 * racs_data.lsq + 0.5)
    )
    noise = np.random.default_rng(42).normal(0, 0.05, (2, racs_data.freqs.size))
    synth = run_rmsynth(
        freq_arr_hz=racs_data.freqs,
        complex_pol_arr=pol + noise[0] + 1j * noise[1],
        complex_pol_error=np.full(racs_data.freqs.size, 0.05 + 0.05j),
    )
    clean = run_rmclean_from_synth(synth, auto_mask=3)

    assert (
        synth.fdf_parameters["peak_rm_fit"][0] != clean.fdf_parameters["peak_rm_fit"][0]
    )
    columns = ["sigma_add", "sigma_add_minus", "sigma_add_plus"]
    sigma_add = synth.fdf_parameters.select(columns)
    # Without Stokes I the thin model is in Q/U flux units, so sigma_add is defined.
    assert np.isfinite(sigma_add.to_numpy()).all()
    assert clean.fdf_parameters.select(columns).equals(sigma_add)


def test_fdf_error_mad_matches_theoretical_noise(racs_data: MockData):
    """On a noise-only spectrum, the MAD noise away from the peak is the theoretical noise."""
    noise = np.random.default_rng(42).normal(0, 0.05, (2, racs_data.freqs.size))
    synth = run_rmsynth(
        freq_arr_hz=racs_data.freqs,
        complex_pol_arr=noise[0] + 1j * noise[1],
        complex_pol_error=np.full(racs_data.freqs.size, 0.05 + 0.05j),
    )
    params = synth.fdf_parameters
    assert params["fdf_error_mad"][0] == pytest.approx(
        params["fdf_error_noise"][0], rel=0.15
    )


def test_run_rmsynth(racs_data: MockData, racs_model: MockModel):
    complex_data = racs_data.stokes_q + 1j * racs_data.stokes_u
    complex_error = np.ones_like(racs_data.stokes_q) + 1j * np.ones_like(
        racs_data.stokes_u
    )
    complex_error *= 1e-3

    rmsyth_results = run_rmsynth(
        freq_arr_hz=racs_data.freqs,
        complex_pol_arr=complex_data,
        complex_pol_error=complex_error,
        stokes_i_arr=racs_data.stokes_i,
        stokes_i_error_arr=np.ones_like(racs_data.stokes_i) * 1e-3,
    )

    fdf_parameters = rmsyth_results.fdf_parameters
    logger.info(fdf_parameters)

    assert np.isclose(
        fdf_parameters["peak_rm_fit"][0],
        racs_model.rm,
        atol=1,
    )

    assert np.isclose(
        fdf_parameters["frac_pol"].to_numpy()[0],
        racs_model.frac_pol,
        atol=0.1,
    )

    assert fdf_parameters["moment_threshold_snr"][0] == 5.0

    # Noiseless data, so the default 5-sigma cut sits below the RMSF sidelobes and
    # picks them up. Cut at half the fitted peak so only the main lobe survives.
    half_peak_snr = float(
        0.5 * fdf_parameters["peak_pi_fit"][0] / fdf_parameters["fdf_error_noise"][0]
    )
    fdf_parameters = run_rmsynth(
        freq_arr_hz=racs_data.freqs,
        complex_pol_arr=complex_data,
        complex_pol_error=complex_error,
        stokes_i_arr=racs_data.stokes_i,
        stokes_i_error_arr=np.ones_like(racs_data.stokes_i) * 1e-3,
        moment_threshold_snr=half_peak_snr,
    ).fdf_parameters
    expected_pi = racs_model.flux * racs_model.frac_pol
    assert np.isclose(fdf_parameters["mom1_radm2"][0], racs_model.rm, atol=1)
    assert 0 < fdf_parameters["mom0"][0] < 2 * expected_pi
    assert 0 < fdf_parameters["mom2_radm2"][0] < racs_model.fwhm
    # Bias correction shrinks mom0, and only slightly at this SNR
    assert 0 < fdf_parameters["mom0_debias"][0] <= fdf_parameters["mom0"][0]
    assert np.isclose(
        fdf_parameters["mom0_debias"][0], fdf_parameters["mom0"][0], rtol=0.01
    )


def test_peak_finders_agree(racs_data: MockData, racs_model: MockModel):
    """The cube peak finder must land on the same peak as the 1D Gaussian fit."""
    complex_data = racs_data.stokes_q + 1j * racs_data.stokes_u
    complex_error = np.full_like(racs_data.stokes_q, 1e-3 + 1e-3j, dtype=np.complex128)

    results = run_rmsynth(
        freq_arr_hz=racs_data.freqs,
        complex_pol_arr=complex_data,
        complex_pol_error=complex_error,
    )
    params = results.fdf_parameters
    fdf_arr = results.fdf_arrs.fdf_dirty_complex_arr
    phi_arr_radm2 = results.fdf_arrs.phi_arr_radm2.astype(np.float64)

    peaks = calc_faraday_peaks(
        fdf_arr,
        phi_arr_radm2,
        params["fwhm_rmsf_radm2"][0],
        fdf_error=params["fdf_error_noise"][0],
        lam_sq_0_m2=params["lam_sq_0_m2"][0],
        lambda_sq_arr_m2=racs_data.lsq,
    )

    assert np.isclose(float(peaks.peak_rm_radm2), racs_model.rm, atol=1)
    assert np.isclose(float(peaks.peak_rm_radm2), params["peak_rm_fit"][0], atol=1)
    assert np.isclose(float(peaks.peak_pi), params["peak_pi_fit"][0], rtol=0.05)
    assert np.isclose(float(peaks.peak_pi_error), params["peak_pi_error"][0])
    # Angles wrap at 180 deg, so compare the wrapped difference.
    for peak_deg, column in (
        (float(peaks.peak_pa_deg), "peak_pa_fit_deg"),
        (float(peaks.peak_pa0_deg), "peak_pa0_fit_deg"),
    ):
        assert abs((peak_deg - params[column][0] + 90) % 180 - 90) < 2.0
    # The mock spectra use pa_0 as an angle in radians, so wrap it into degrees
    # before comparing with the recovered intrinsic angle.
    expected_pa0_deg = np.degrees(racs_model.pa_0) % 180
    assert abs((float(peaks.peak_pa0_deg) - expected_pa0_deg + 90) % 180 - 90) < 2.0
    for field, column in (
        (peaks.peak_rm_error_radm2, "peak_rm_fit_error"),
        (peaks.peak_pa_error_deg, "peak_pa_fit_deg_error"),
        (peaks.peak_pa0_error_deg, "peak_pa0_fit_deg_error"),
    ):
        assert np.isclose(float(field), params[column][0], rtol=0.05)


def test_2d_synth(racs_data: MockData, racs_model: MockModel):
    stokes_q = racs_data.stokes_q
    stokes_u = racs_data.stokes_u
    complex_pol_arr = stokes_q + 1j * stokes_u
    complesx_pol_2d = np.tile(complex_pol_arr, (10, 1))

    phis = make_phi_arr(
        phi_max_radm2=1000,
        d_phi_radm2=1,
    )
    weights = np.ones_like(stokes_q)
    lambda_0_m2 = float(np.mean(racs_data.lsq))

    with pytest.raises(
        ValueError,
        match=r"Data depth does not match lambda\^2 vector \((\d+) vs (\d+)\)\.",
    ):
        dirty_fdf = rmsynth_nufft(
            complex_pol_arr=complesx_pol_2d,
            lambda_sq_arr_m2=racs_data.lsq,
            phi_arr_radm2=phis,
            weight_arr=weights,
            lam_sq_0_m2=lambda_0_m2,
        )

    dirty_fdf = rmsynth_nufft(
        complex_pol_arr=complesx_pol_2d.T,
        lambda_sq_arr_m2=racs_data.lsq,
        phi_arr_radm2=phis,
        weight_arr=weights,
        lam_sq_0_m2=lambda_0_m2,
    )

    peak_rms = phis[:, np.newaxis][np.argmax(np.abs(dirty_fdf), axis=0)].squeeze()
    peak_pis = np.max(np.abs(dirty_fdf), axis=0)
    assert np.allclose(peak_rms, racs_model.rm, atol=1)
    assert np.allclose(peak_pis, racs_model.frac_pol * racs_model.flux, atol=0.1)


@pytest.mark.filterwarnings(
    "ignore: Covariance of the parameters could not be estimated"
)
@pytest.mark.filterwarnings("ignore: invalid value encountered in std_dev")
def test_real_data_bad_fit(data_path):
    # The following data from K. Rose caused the fit to the Stokes I spectrum to fail
    complex_spectrum = np.load(data_path / "complex_spectrum_bad_fit.npy")
    complex_noise = np.load(data_path / "complex_noise_bad.npy")
    stokes_i_arr = np.load(data_path / "stokes_i_arr_bad_fit.npy")
    stokes_i_error_arr = np.load(data_path / "stokes_i_error_arr_bad.npy")
    freq_hz = np.linspace(1116.0237779633926, 3116.97610232475, len(complex_spectrum))
    _ = run_rmsynth(
        freq_arr_hz=freq_hz,
        complex_pol_arr=complex_spectrum,
        complex_pol_error=complex_noise,
        do_fit_rmsf=True,
        stokes_i_arr=stokes_i_arr,
        stokes_i_error_arr=stokes_i_error_arr,
        fit_order=-5,
    )


@pytest.mark.filterwarnings(
    "ignore: Covariance of the parameters could not be estimated"
)
@pytest.mark.filterwarnings("ignore: invalid value encountered")
def test_real_data_bad_peak(data_path):
    # The following data from K. Rose caused the fit to the FDF to fail
    complex_spectrum = np.load(data_path / "complex_spectrum_bad_peak.npy")
    complex_noise = np.load(data_path / "complex_noise_bad.npy")
    freq_hz = np.linspace(1116.0237779633926, 3116.97610232475, len(complex_spectrum))
    _ = run_rmsynth(
        freq_arr_hz=freq_hz,
        complex_pol_arr=complex_spectrum,
        complex_pol_error=complex_noise,
        do_fit_rmsf=True,
        n_samples=100,
    )


@pytest.mark.filterwarnings(
    "ignore: Covariance of the parameters could not be estimated"
)
@pytest.mark.filterwarnings("ignore: invalid value encountered")
@pytest.mark.filterwarnings("ignore: overflow")
def test_real_data_bad_overflow(data_path):
    # The following data from K. Rose caused the fit to the FDF to fail
    complex_spectrum = np.load(data_path / "complex_spectrum_overflow.npy")
    complex_noise = np.load(data_path / "complex_noise_bad.npy")
    stokes_i_arr = np.load(data_path / "stokes_i_arr_overflow.npy")
    stokes_i_error_arr = np.load(data_path / "stokes_i_error_arr_bad.npy")
    freq_hz = np.linspace(1116.0237779633926, 3116.97610232475, len(complex_spectrum))
    _ = run_rmsynth(
        freq_arr_hz=freq_hz,
        complex_pol_arr=complex_spectrum,
        do_fit_rmsf=True,
        n_samples=50,
        complex_pol_error=complex_noise,
        stokes_i_arr=stokes_i_arr,
        stokes_i_error_arr=stokes_i_error_arr,
        fit_order=3,
        fit_function="log",
    )


@pytest.mark.filterwarnings(
    "ignore: Covariance of the parameters could not be estimated"
)
@pytest.mark.filterwarnings("ignore: invalid value encountered")
@pytest.mark.filterwarnings("ignore: divide by zero")
def test_real_data_bad_zero(data_path):
    # The following data from K. Rose caused the fit to the FDF to fail
    complex_spectrum = np.load(data_path / "complex_spectrum_zero_div.npy")
    complex_noise = np.load(data_path / "complex_noise_bad.npy")
    freq_hz = np.linspace(1116.0237779633926, 3116.97610232475, len(complex_spectrum))
    _ = run_rmsynth(
        freq_arr_hz=freq_hz,
        complex_pol_arr=complex_spectrum,
        do_fit_rmsf=True,
        n_samples=50,
        complex_pol_error=complex_noise,
    )


def test_stokes_i_terms_describe_the_fitted_model():
    """Evaluating `stokes_i_terms` reproduces the model array the fit used."""
    freq_arr_hz = (np.arange(744, 1032, 1) * 1e6).astype(np.float64)
    lsq = freq_to_lambda2(freq_arr_hz)
    ref_freq_hz = float(lambda2_to_freq(float(np.mean(lsq))))
    flux, alpha = 3.4, -0.9
    stokes_i = flux * (freq_arr_hz / ref_freq_hz) ** alpha
    complex_pol = 0.4 * stokes_i * np.exp(2j * (60.0 * lsq + 0.3))

    results = run_rmsynth(
        freq_arr_hz=freq_arr_hz,
        complex_pol_arr=complex_pol,
        complex_pol_error=((1 + 1j) * np.full_like(freq_arr_hz, 1e-3)).astype(
            np.complex128
        ),
        stokes_i_arr=stokes_i,
        stokes_i_error_arr=np.full_like(freq_arr_hz, 1e-3),
        fit_order=1,
    )
    terms = results.stokes_i_terms
    assert terms["term_name"].to_list() == ["flux", "alpha"]
    assert terms["fit_function"].to_list() == ["log", "log"]
    # ref_freq_hz is the FDF's own reference frequency.
    term_ref_freq = float(terms["ref_freq_hz"][0])
    fdf_ref_freq = float(results.fdf_parameters["ref_freq_hz"][0])
    assert np.isclose(term_ref_freq, fdf_ref_freq, rtol=1e-6)
    # A pure power law, so the fitted flux and index are the input ones.
    expected_flux = flux * (term_ref_freq / ref_freq_hz) ** alpha
    np.testing.assert_allclose(
        terms["term_value"].to_numpy(), [expected_flux, alpha], rtol=1e-4
    )
    assert (terms["term_error"].to_numpy() >= 0).all()

    # The terms rebuild the model the fractional spectra were divided by.
    rebuilt = power_law(len(terms) - 1)(
        freq_arr_hz / term_ref_freq, *terms["term_value"].to_numpy()
    )
    np.testing.assert_allclose(
        rebuilt, results.stokes_i_arrs.stokes_i_model_arr, rtol=1e-12
    )


def test_stokes_i_terms_empty_for_a_supplied_model():
    """Nothing was fitted when the model is handed in, so there are no terms."""
    freq_arr_hz = (np.arange(744, 1032, 4) * 1e6).astype(np.float64)
    lsq = freq_to_lambda2(freq_arr_hz)
    stokes_i_model = np.full_like(freq_arr_hz, 2.0)
    complex_pol = 0.4 * stokes_i_model * np.exp(2j * (30.0 * lsq))

    results = run_rmsynth(
        freq_arr_hz=freq_arr_hz,
        complex_pol_arr=complex_pol,
        complex_pol_error=((1 + 1j) * np.full_like(freq_arr_hz, 1e-3)).astype(
            np.complex128
        ),
        stokes_i_model_arr=stokes_i_model,
        stokes_i_model_error=np.full_like(freq_arr_hz, 1e-3),
    )
    assert results.stokes_i_terms.is_empty()
    assert results.stokes_i_terms.columns == [
        "term_name",
        "term_value",
        "term_error",
        "ref_freq_hz",
        "fit_function",
    ]


def test_phi_max_matches_brentjens_when_channels_are_equal() -> None:
    """The RMS rule must be the published sqrt(3)/dlambda^2 for a uniform band."""
    lsq = np.linspace(0.03, 0.08, 125)
    fwhm = get_fwhm_rmsf(lsq)
    spacing = float(np.diff(lsq)[0])
    assert np.isclose(np.sqrt(3.0) / fwhm.d_lambda_sq_rms_m2, np.sqrt(3.0) / spacing)


def test_phi_max_sits_between_the_widest_and_narrowest_channel() -> None:
    """Over a wide fractional band the two extremes disagree; take neither."""
    lsq = (299792458.0 / np.linspace(800e6, 1800e6, 124)) ** 2
    spacings = np.abs(np.diff(lsq))
    phi_max = np.sqrt(3.0) / get_fwhm_rmsf(lsq).d_lambda_sq_rms_m2
    assert np.sqrt(3.0) / spacings.max() < phi_max < np.sqrt(3.0) / spacings.min()


def test_phi_max_keeps_half_the_band_averaged_response() -> None:
    """Brentjens & de Bruyn's criterion: sensitivity is still about 50% at phi_max."""
    lsq = (299792458.0 / np.linspace(800e6, 1800e6, 124)) ** 2
    spacings = np.abs(np.diff(lsq))
    phi_max = np.sqrt(3.0) / get_fwhm_rmsf(lsq).d_lambda_sq_rms_m2
    response = float(np.mean(np.sinc(phi_max * spacings / np.pi)))
    assert 0.5 <= response <= 0.7


def test_run_rmclean_from_synth_passes_the_loop_options_on(
    racs_data: MockData, monkeypatch: pytest.MonkeyPatch
) -> None:
    """cycle_factor, noise_samples and clark reach every minor loop"""
    seen: list[clean_mod.MinorLoopOptions] = []
    real = clean_mod.minor_loop

    def spy(
        arrays: clean_mod.MinorLoopArrays, options: clean_mod.MinorLoopOptions
    ) -> clean_mod.MinorLoopResults:
        seen.append(options)
        result: clean_mod.MinorLoopResults = real(arrays, options)
        return result

    monkeypatch.setattr(clean_mod, "minor_loop", spy)
    synth = run_rmsynth(
        freq_arr_hz=racs_data.freqs,
        complex_pol_arr=racs_data.stokes_q + 1j * racs_data.stokes_u,
        complex_pol_error=np.full(racs_data.stokes_q.shape, 1e-3 + 1e-3j),
        stokes_i_arr=racs_data.stokes_i,
        stokes_i_error_arr=np.full(racs_data.stokes_i.shape, 1e-3),
    )
    run_rmclean_from_synth(synth, cycle_factor=0.2, noise_samples=64, clark=False)
    assert seen
    for options in seen:
        assert (options.cycle_factor, options.noise_samples, options.clark) == (
            0.2,
            64,
            False,
        )


@pytest.mark.parametrize("rm_radm2", [0.0, 0.5, 1.0, 2.0])
def test_run_rmsynth_fits_small_rotation_measures(rm_radm2: float) -> None:
    # The peak sample is phi = 0 (stored as ~1e-12) for all but the last
    freq_hz = np.arange(706e6, 1728e6, 4e6)
    lam_sq_m2 = (299792458 / freq_hz) ** 2
    lam_sq_0_m2 = float(np.mean(lam_sq_m2))
    complex_pol = 0.1 * np.exp(
        2j * (np.deg2rad(30) + rm_radm2 * (lam_sq_m2 - lam_sq_0_m2))
    )
    result = run_rmsynth(
        freq_hz,
        complex_pol,
        np.full(freq_hz.size, 0.001 * (1 + 1j)),
        phi_max_radm2=1000.0,
        lam_sq_0_m2=lam_sq_0_m2,
        ignore_stokes_i=True,
    )
    params = result.fdf_parameters
    assert params["peak_rm_fit"][0] == pytest.approx(rm_radm2, abs=0.01)
    assert params["peak_pa_fit_deg"][0] == pytest.approx(30.0, abs=0.1)


def noisy_stokes_i_spectrum(**kwargs: object) -> RMSynth1DResults:
    """`run_rmsynth` on a noisy power-law source, fitted with `kwargs`."""
    rng = np.random.default_rng(7)
    freq_arr_hz = (np.arange(744, 1032, 1) * 1e6).astype(np.float64)
    lsq = freq_to_lambda2(freq_arr_hz)
    stokes_i = 2.0 * (freq_arr_hz / 888e6) ** -0.8
    complex_pol = 0.3 * stokes_i * np.exp(2j * (60.0 * lsq + 0.3))
    noise = 0.02
    return run_rmsynth(
        freq_arr_hz=freq_arr_hz,
        complex_pol_arr=complex_pol
        + rng.normal(0, noise, freq_arr_hz.size)
        + 1j * rng.normal(0, noise, freq_arr_hz.size),
        complex_pol_error=np.full(freq_arr_hz.size, noise + 1j * noise),
        stokes_i_arr=stokes_i + rng.normal(0, noise, freq_arr_hz.size),
        stokes_i_error_arr=np.full(freq_arr_hz.size, noise),
        **kwargs,  # type: ignore[arg-type]
    )


def test_run_rmsynth_is_deterministic():
    """The model is the best fit, so two unseeded runs give the same answer."""
    first = noisy_stokes_i_spectrum()
    second = noisy_stokes_i_spectrum()
    assert first.fdf_parameters.equals(second.fdf_parameters)
    for name, arr in first.stokes_i_arrs._asdict().items():
        np.testing.assert_array_equal(arr, getattr(second.stokes_i_arrs, name))


def test_without_model_error_the_errors_are_the_data_errors():
    """No model error: Q/U errors are the data errors over the model, and the
    reported model error is NaN."""
    arrs = noisy_stokes_i_spectrum().stokes_i_arrs
    assert np.isnan(arrs.stokes_i_model_error).all()
    model = arrs.stokes_i_model_arr
    np.testing.assert_allclose(
        arrs.complex_pol_error, (0.02 + 0.02j) / model, rtol=1e-12
    )


def test_model_error_methods_agree():
    """Linear propagation and the Monte-Carlo give the same 1-sigma model error,
    and both widen the fractional Q/U errors."""
    without = noisy_stokes_i_spectrum().stokes_i_arrs
    linear = noisy_stokes_i_spectrum(model_error="linear").stokes_i_arrs
    monte_carlo = noisy_stokes_i_spectrum(
        model_error="monte_carlo", n_error_samples=4000
    ).stokes_i_arrs

    linear_error = linear.stokes_i_model_error
    assert np.isfinite(linear_error).all()
    assert (linear_error > 0).all()
    np.testing.assert_allclose(monte_carlo.stokes_i_model_error, linear_error, rtol=0.1)
    # The model itself is the best fit whichever error is asked for.
    np.testing.assert_array_equal(
        linear.stokes_i_model_arr,
        without.stokes_i_model_arr,
    )
    for arrs in (linear, monte_carlo):
        assert (
            np.abs(arrs.complex_pol_error.real) > np.abs(without.complex_pol_error.real)
        ).all()


def test_sigma_add_can_be_skipped():
    """compute_sigma_add=False leaves sigma_add NaN, everything else as it was,
    and RM-CLEAN carries the NaN over."""
    columns = ["sigma_add", "sigma_add_minus", "sigma_add_plus"]
    measured = noisy_stokes_i_spectrum()
    skipped = noisy_stokes_i_spectrum(compute_sigma_add=False)

    assert np.isnan(skipped.fdf_parameters.select(columns).to_numpy()).all()
    assert skipped.fdf_parameters.drop(columns).equals(
        measured.fdf_parameters.drop(columns)
    )
    clean = run_rmclean_from_synth(skipped)
    assert np.isnan(clean.fdf_parameters.select(columns).to_numpy()).all()


def test_without_stokes_i_the_model_arrays_are_nan(racs_data: MockData):
    """No Stokes I, so no model: its arrays are NaN, the rest are numbers."""
    synth = run_rmsynth(
        freq_arr_hz=racs_data.freqs,
        complex_pol_arr=racs_data.stokes_q + 1j * racs_data.stokes_u,
        complex_pol_error=np.full(racs_data.freqs.size, 1e-3 + 1e-3j),
    )
    arrs = synth.stokes_i_arrs
    assert np.isnan(arrs.stokes_i_model_arr).all()
    assert np.isnan(arrs.stokes_i_model_error).all()
    assert arrs.stokes_i_model_arr.shape == arrs.freq_arr_hz.shape
    assert np.isfinite(arrs.complex_pol_arr).all()


def test_fdf_parameters_of_a_stack_match_each_spectrum() -> None:
    """A stack of FDFs gives, row by row, what each gives on its own, a
    spectrum with no finite sample included."""
    synth = [noisy_stokes_i_spectrum(lam_sq_0_m2=lsq) for lsq in (0.1, 0.12, 0.14)]
    fdf_stack = np.stack([s.fdf_arrs.fdf_dirty_complex_arr for s in synth])
    fdf_stack = np.concatenate([fdf_stack, np.full_like(fdf_stack[:1], np.nan)])
    params = [s.fdf_parameters for s in synth] + [synth[0].fdf_parameters]
    per_spectrum = {
        name: np.array([float(p[name][0]) for p in params])
        for name in ("lam_sq_0_m2", "fdf_error_noise", "fdf_q_noise", "fdf_u_noise")
    }
    ref_flux = np.array([1.9, 2.0, 2.1, 2.2])
    arrs = synth[0].stokes_i_arrs
    shared = {
        "phi_arr_radm2": synth[0].fdf_arrs.phi_arr_radm2,
        "fwhm_rmsf_radm2": float(params[0]["fwhm_rmsf_radm2"][0]),
        "freq_arr_hz": arrs.freq_arr_hz,
        "complex_pol_arr": arrs.complex_pol_arr,
        "lambda_sq_arr_m2": arrs.lambda_sq_arr_m2,
        "fit_function": "log",
    }

    def noise(row: slice | int) -> TheoreticalNoise:
        return TheoreticalNoise(
            fdf_error_noise=per_spectrum["fdf_error_noise"][row],
            fdf_q_noise=per_spectrum["fdf_q_noise"][row],
            fdf_u_noise=per_spectrum["fdf_u_noise"][row],
        )

    stacked = get_fdf_parameters(
        fdf_arr=fdf_stack,
        lam_sq_0_m2=per_spectrum["lam_sq_0_m2"],
        stokes_i_reference_flux=ref_flux,
        theoretical_noise=noise(slice(None)),
        **shared,  # type: ignore[arg-type]
    )
    one_by_one = pl.concat(
        [
            get_fdf_parameters(
                fdf_arr=fdf_stack[row],
                lam_sq_0_m2=float(per_spectrum["lam_sq_0_m2"][row]),
                stokes_i_reference_flux=float(ref_flux[row]),
                theoretical_noise=noise(row),
                **shared,  # type: ignore[arg-type]
            )
            for row in range(len(fdf_stack))
        ]
    )
    assert stacked.height == 4
    assert np.isnan(stacked["peak_pi_fit"][3])
    for name in stacked.columns:
        if stacked[name].dtype == pl.String:
            assert stacked[name].equals(one_by_one[name])
        else:
            np.testing.assert_allclose(
                stacked[name].to_numpy(), one_by_one[name].to_numpy(), rtol=1e-12
            )


class Batch(NamedTuple):
    freq_arr_hz: NDArray[np.floating]
    complex_pol_arr: NDArray[np.complex128]
    complex_pol_error: NDArray[np.complex128]
    stokes_i_arr: NDArray[np.floating]
    stokes_i_error_arr: NDArray[np.floating]


def noisy_batch(n_spec: int = 4) -> Batch:
    """Power-law sources with their own RM, flux and noise, one partly flagged."""
    rng = np.random.default_rng(31)
    freq_arr_hz = np.linspace(800e6, 1088e6, 288)
    lsq = freq_to_lambda2(freq_arr_hz)
    sigma = rng.uniform(1e-3, 3e-3, size=(n_spec, 1))
    stokes_i = rng.uniform(0.1, 1.0, size=(n_spec, 1)) * (
        freq_arr_hz / 944e6
    ) ** rng.uniform(-1.2, -0.3, size=(n_spec, 1))
    angle = (
        rng.uniform(0, 3, size=(n_spec, 1)) + rng.uniform(-200, 200, (n_spec, 1)) * lsq
    )
    complex_pol = 0.1 * stokes_i * np.exp(2j * angle)
    complex_pol += sigma * (
        rng.normal(size=stokes_i.shape) + 1j * rng.normal(size=stokes_i.shape)
    )
    complex_pol[1, :20] = np.nan + 1j * np.nan
    return Batch(
        freq_arr_hz=freq_arr_hz,
        complex_pol_arr=complex_pol,
        complex_pol_error=np.broadcast_to(sigma * (1 + 1j), complex_pol.shape),
        stokes_i_arr=stokes_i + sigma * rng.normal(size=stokes_i.shape),
        stokes_i_error_arr=np.broadcast_to(sigma, stokes_i.shape),
    )


def assert_frames_close(batch: pl.DataFrame, one_by_one: pl.DataFrame) -> None:
    for name in one_by_one.columns:
        if one_by_one[name].dtype == pl.String:
            assert batch[name].equals(one_by_one[name]), name
        else:
            np.testing.assert_allclose(
                batch[name].to_numpy(),
                one_by_one[name].to_numpy(),
                rtol=1e-6,
                err_msg=name,
            )


@pytest.mark.parametrize("with_stokes_i", [False, True])
def test_rmsynth_batch_rows_are_the_1d_results(with_stokes_i: bool) -> None:
    """With the reference and weighting spectral index pinned, each row and array
    of the batch is what `run_rmsynth` gives that spectrum, flagged one included."""
    data = noisy_batch()
    kwargs: dict[str, Any] = {
        "d_phi_radm2": 5.0,
        "phi_max_radm2": 1000.0,
        "lam_sq_0_m2": 0.1,
        "stokes_i_weight_alpha": -0.7,
    }
    stokes_i: dict[str, Any] = (
        {
            "stokes_i_arr": data.stokes_i_arr,
            "stokes_i_error_arr": data.stokes_i_error_arr,
        }
        if with_stokes_i
        else {}
    )
    batch = run_rmsynth_batch(
        data.freq_arr_hz,
        data.complex_pol_arr,
        data.complex_pol_error,
        **stokes_i,
        **kwargs,
    )
    one_by_one = [
        run_rmsynth(
            data.freq_arr_hz,
            data.complex_pol_arr[row],
            data.complex_pol_error[row],
            **{name: arr[row] for name, arr in stokes_i.items()},
            **kwargs,
        )
        for row in range(4)
    ]
    assert batch.fdf_parameters["spectrum"].to_list() == [0, 1, 2, 3]
    assert_frames_close(
        batch.fdf_parameters, pl.concat([r.fdf_parameters for r in one_by_one])
    )
    for group in ("fdf_arrs", "rmsf_arrs", "stokes_i_arrs"):
        for name in getattr(batch, group)._fields:
            np.testing.assert_allclose(
                getattr(getattr(batch, group), name),
                np.stack([getattr(getattr(r, group), name) for r in one_by_one]),
                rtol=1e-6,
                atol=1e-12,
                err_msg=f"{group}.{name}",
            )
    terms = pl.concat([r.stokes_i_terms for r in one_by_one])
    assert batch.stokes_i_terms.height == terms.height == (12 if with_stokes_i else 0)
    assert_frames_close(batch.stokes_i_terms.drop("spectrum"), terms)


@pytest.mark.parametrize(
    ("with_stokes_i", "stokes_i_weighting"),
    [(False, "global"), (True, "global"), (True, "per_pixel"), (True, None)],
)
def test_rmsynth_batch_defaults_are_the_1d_results(
    with_stokes_i: bool, stokes_i_weighting: str | None
) -> None:
    """With the reference and weighting spectral index left at their defaults,
    each row of the batch, and of its clean, is what 1D gives that spectrum."""
    data = noisy_batch()
    kwargs: dict[str, Any] = {
        "d_phi_radm2": 5.0,
        "phi_max_radm2": 1000.0,
        "stokes_i_weighting": stokes_i_weighting,
    }
    stokes_i: dict[str, Any] = (
        {
            "stokes_i_arr": data.stokes_i_arr,
            "stokes_i_error_arr": data.stokes_i_error_arr,
        }
        if with_stokes_i
        else {}
    )
    batch = run_rmsynth_batch(
        data.freq_arr_hz,
        data.complex_pol_arr,
        data.complex_pol_error,
        **stokes_i,
        **kwargs,
    )
    one_by_one = [
        run_rmsynth(
            data.freq_arr_hz,
            data.complex_pol_arr[row],
            data.complex_pol_error[row],
            **{name: arr[row] for name, arr in stokes_i.items()},
            **kwargs,
        )
        for row in range(4)
    ]
    assert_frames_close(
        batch.fdf_parameters, pl.concat([r.fdf_parameters for r in one_by_one])
    )
    for group in ("fdf_arrs", "rmsf_arrs"):
        for name in getattr(batch, group)._fields:
            np.testing.assert_allclose(
                getattr(getattr(batch, group), name),
                np.stack([getattr(getattr(r, group), name) for r in one_by_one]),
                rtol=1e-6,
                atol=1e-12,
                err_msg=f"{group}.{name}",
            )
    assert_frames_close(
        run_rmclean_from_synth_batch(batch).fdf_parameters,
        pl.concat([run_rmclean_from_synth(r).fdf_parameters for r in one_by_one]),
    )


def test_rmsynth_batch_row_does_not_depend_on_the_rest() -> None:
    """A spectrum gives the same row alone as among others, by default."""
    data = noisy_batch()

    def rows(index: list[int]) -> pl.DataFrame:
        return run_rmsynth_batch(
            data.freq_arr_hz,
            data.complex_pol_arr[index],
            data.complex_pol_error[index],
            stokes_i_arr=data.stokes_i_arr[index],
            stokes_i_error_arr=data.stokes_i_error_arr[index],
            spectrum_ids=index,
            d_phi_radm2=5.0,
            phi_max_radm2=1000.0,
        ).fdf_parameters

    alone = rows([2])
    among = rows([3, 2, 0]).filter(pl.col("spectrum") == 2)
    assert_frames_close(among, alone)


@pytest.mark.parametrize(
    "case",
    [
        "one_spectrum",
        "same_noise",
        "pinned_reference",
        "different_noise_shapes",
        "stokes_i_pinned",
    ],
)
def test_rmsynth_batch_flagged_in_every_spectrum_is_the_1d_results(case: str) -> None:
    """Channels flagged in every spectrum carry no weight, so a reference and RMSF
    shared because the weights look alike are still each spectrum's own."""
    data = noisy_batch()
    rows = [0] if case == "one_spectrum" else [0, 2, 3]
    pol = data.complex_pol_arr[rows].copy()
    pol_error = data.complex_pol_error[rows].copy()
    kwargs: dict[str, Any] = {
        "d_phi_radm2": 5.0,
        "phi_max_radm2": 1000.0,
        "lam_sq_0_m2": "per_pixel",
    }
    per_spectrum: dict[str, Any] = {}
    if case == "one_spectrum":
        pol[:, 100:110] = np.nan
    elif case in ("same_noise", "pinned_reference"):
        pol[:, 50:170] = np.nan
        pol_error = np.broadcast_to(pol_error[0], pol.shape).copy()
        if case == "pinned_reference":
            kwargs["lam_sq_0_m2"] = 0.1
    elif case == "different_noise_shapes":
        rng = np.random.default_rng(5)
        pol_error *= rng.uniform(0.5, 2.0, pol.shape)
        pol[:, 200:210] = np.nan
        pol_error[:, 200:210] = np.nan
    else:
        pol[:, 50:170] = np.nan
        kwargs["stokes_i_weight_alpha"] = -0.7
        per_spectrum = {
            "stokes_i_arr": data.stokes_i_arr[rows],
            "stokes_i_error_arr": data.stokes_i_error_arr[rows],
        }
    batch = run_rmsynth_batch(
        data.freq_arr_hz, pol, pol_error, **per_spectrum, **kwargs
    )
    one_by_one = [
        run_rmsynth(
            data.freq_arr_hz,
            pol[row],
            pol_error[row],
            **{name: arr[row] for name, arr in per_spectrum.items()},
            **kwargs,
        )
        for row in range(len(rows))
    ]
    assert_frames_close(
        batch.fdf_parameters, pl.concat([r.fdf_parameters for r in one_by_one])
    )
    assert_frames_close(
        run_rmclean_from_synth_batch(batch).fdf_parameters,
        pl.concat([run_rmclean_from_synth(r).fdf_parameters for r in one_by_one]),
    )


def test_rmsynth_batch_auto_shares_one_reference() -> None:
    """lam_sq_0_m2="auto" means what it does in 3D: one weighted mean over the
    batch, between the spectra's own."""
    data = noisy_batch()
    unflagged = [0, 2, 3]

    def references(**kwargs: Any) -> NDArray[np.float64]:
        return np.asarray(
            run_rmsynth_batch(
                data.freq_arr_hz,
                data.complex_pol_arr[unflagged],
                data.complex_pol_error[unflagged],
                stokes_i_arr=data.stokes_i_arr[unflagged],
                stokes_i_error_arr=data.stokes_i_error_arr[unflagged],
                d_phi_radm2=5.0,
                phi_max_radm2=1000.0,
                **kwargs,
            ).fdf_parameters["lam_sq_0_m2"],
            dtype=np.float64,
        )

    own = references()
    shared = references(lam_sq_0_m2="auto")
    assert np.ptp(own) > 0
    np.testing.assert_allclose(shared, shared[0])
    assert own.min() < shared[0] < own.max()


@pytest.mark.parametrize(
    ("pinned", "shared"),
    [
        ({}, False),
        ({"lam_sq_0_m2": 0.1}, False),
        ({"stokes_i_weight_alpha": -0.7}, True),
        ({"stokes_i_weight_alpha": "auto", "lam_sq_0_m2": "auto"}, True),
    ],
)
def test_rmsynth_batch_shares_one_rmsf_only_when_pinned(
    pinned: dict[str, Any], shared: bool
) -> None:
    """Spectra with the same flags and noise up to a scale share one RMSF, the
    fast case, once the weighting spectral index is pinned or "auto"; by default
    each has its own."""
    data = noisy_batch()
    unflagged = [0, 2, 3]
    batch = run_rmsynth_batch(
        data.freq_arr_hz,
        data.complex_pol_arr[unflagged],
        data.complex_pol_error[unflagged],
        stokes_i_arr=data.stokes_i_arr[unflagged],
        stokes_i_error_arr=data.stokes_i_error_arr[unflagged],
        **pinned,
    )
    assert (batch.rmsf_arrs.rmsf_complex_arr.strides[0] == 0) is shared


def test_rmsynth_batch_names_its_spectra() -> None:
    data = noisy_batch(n_spec=2)
    batch = run_rmsynth_batch(
        data.freq_arr_hz,
        data.complex_pol_arr,
        data.complex_pol_error,
        stokes_i_arr=data.stokes_i_arr,
        stokes_i_error_arr=data.stokes_i_error_arr,
        spectrum_ids=["src_a", "src_b"],
    )
    assert batch.fdf_parameters["spectrum"].to_list() == ["src_a", "src_b"]
    assert set(batch.stokes_i_terms["spectrum"]) == {"src_a", "src_b"}
    with pytest.raises(ValueError, match="spectrum_ids"):
        run_rmsynth_batch(
            data.freq_arr_hz,
            data.complex_pol_arr,
            data.complex_pol_error,
            spectrum_ids=["only_one"],
        )


@pytest.mark.parametrize(
    ("with_stokes_i", "multiscale", "do_fit_rmsf"),
    [
        (False, False, False),
        (True, False, False),
        (True, True, False),
        (False, False, True),
        (False, True, True),
    ],
)
def test_rmclean_batch_rows_are_the_1d_results(
    with_stokes_i: bool, multiscale: bool, do_fit_rmsf: bool
) -> None:
    """Each row and array of the batch clean is what `run_rmclean_from_synth`
    gives that spectrum's 1D synthesis, flagged one included, its fitted RMSF
    width too."""
    data = noisy_batch()
    kwargs: dict[str, Any] = {
        "d_phi_radm2": 5.0,
        "phi_max_radm2": 1000.0,
        "lam_sq_0_m2": 0.1,
        "stokes_i_weight_alpha": -0.7,
        "do_fit_rmsf": do_fit_rmsf,
    }
    stokes_i: dict[str, Any] = (
        {
            "stokes_i_arr": data.stokes_i_arr,
            "stokes_i_error_arr": data.stokes_i_error_arr,
        }
        if with_stokes_i
        else {}
    )
    batch = run_rmclean_from_synth_batch(
        run_rmsynth_batch(
            data.freq_arr_hz,
            data.complex_pol_arr,
            data.complex_pol_error,
            **stokes_i,
            **kwargs,
        ),
        auto_mask=5,
        multiscale=multiscale,
    )
    one_by_one = [
        run_rmclean_from_synth(
            run_rmsynth(
                data.freq_arr_hz,
                data.complex_pol_arr[row],
                data.complex_pol_error[row],
                **{name: arr[row] for name, arr in stokes_i.items()},
                **kwargs,
            ),
            auto_mask=5,
            multiscale=multiscale,
        )
        for row in range(4)
    ]
    assert batch.fdf_parameters["spectrum"].to_list() == [0, 1, 2, 3]
    assert batch.clean_parameters["spectrum"].to_list() == [0, 1, 2, 3]
    assert_frames_close(
        batch.fdf_parameters, pl.concat([r.fdf_parameters for r in one_by_one])
    )
    assert_frames_close(
        batch.clean_parameters, pl.concat([r.clean_parameters for r in one_by_one])
    )
    assert (batch.clean_parameters["n_iter"] > 0).all()
    for name in batch.fdf_arrs._fields:
        np.testing.assert_allclose(
            getattr(batch.fdf_arrs, name),
            np.stack([getattr(r.fdf_arrs, name) for r in one_by_one]),
            rtol=1e-6,
            atol=1e-9,
            err_msg=name,
        )


def test_sigma_add_skips_channels_synthesis_drops() -> None:
    """A channel with only Q flagged is dropped by synthesis, so sigma_add drops
    its U as well, in 1D and in a batch."""
    data = noisy_batch()
    q_only = data.complex_pol_arr.copy()
    q_only.real[2, :30] = np.nan
    both = data.complex_pol_arr.copy()
    both[2, :30] = complex(np.nan, np.nan)
    columns = sigma_add_schema.names()

    def one(pol: NDArray[np.complex128]) -> pl.DataFrame:
        return run_rmsynth(
            data.freq_arr_hz, pol[2], data.complex_pol_error[2]
        ).fdf_parameters.select(columns)

    def batch(pol: NDArray[np.complex128]) -> pl.DataFrame:
        return run_rmsynth_batch(
            data.freq_arr_hz, pol, data.complex_pol_error
        ).fdf_parameters.select(columns)

    assert one(q_only).equals(one(both))
    assert batch(q_only).equals(batch(both))


@pytest.mark.parametrize(
    "case",
    [
        "model_error",
        "supplied_model_error",
        "q_u_errors",
        "real_rmsf",
        "real_rmsf_own_reference",
    ],
)
def test_rmsynth_batch_rows_are_the_1d_results_with_the_noise_options(
    case: str,
) -> None:
    """The model error, separate Q and U errors and the real RMSF fit reach the
    batch as they do `run_rmsynth`."""
    data = noisy_batch()
    kwargs: dict[str, Any] = {
        "d_phi_radm2": 5.0,
        "phi_max_radm2": 1000.0,
        "lam_sq_0_m2": 0.1,
        "stokes_i_weight_alpha": -0.7,
    }
    per_spectrum: dict[str, Any] = {"complex_pol_error": data.complex_pol_error}
    batch_only: dict[str, Any] = {}
    if case == "model_error":
        kwargs["model_error"] = "linear"
        per_spectrum |= {
            "stokes_i_arr": data.stokes_i_arr,
            "stokes_i_error_arr": data.stokes_i_error_arr,
        }
    elif case == "supplied_model_error":
        per_spectrum |= {
            "stokes_i_model_arr": data.stokes_i_arr,
            "stokes_i_model_error": 0.02 * data.stokes_i_arr,
        }
    elif case == "q_u_errors":
        per_spectrum["complex_pol_error"] = data.complex_pol_error.real * (1 + 2j)
    else:
        # The flagged spectrum's own RMSF, and so its own fitted width
        kwargs |= {"do_fit_rmsf": True, "do_fit_rmsf_real": True}
        if case == "real_rmsf_own_reference":
            del kwargs["lam_sq_0_m2"]
            batch_only["lam_sq_0_m2"] = "per_pixel"
    batch = run_rmsynth_batch(
        data.freq_arr_hz,
        data.complex_pol_arr,
        **per_spectrum,
        **kwargs,
        **batch_only,
    )
    one_by_one = [
        run_rmsynth(
            data.freq_arr_hz,
            data.complex_pol_arr[row],
            **{name: arr[row] for name, arr in per_spectrum.items()},
            **kwargs,
        )
        for row in range(4)
    ]
    assert_frames_close(
        batch.fdf_parameters, pl.concat([r.fdf_parameters for r in one_by_one])
    )
    for name in batch.stokes_i_arrs._fields:
        np.testing.assert_allclose(
            getattr(batch.stokes_i_arrs, name),
            np.stack([getattr(r.stokes_i_arrs, name) for r in one_by_one]),
            rtol=1e-6,
            atol=1e-12,
            err_msg=name,
        )


@pytest.mark.parametrize("gap_in_axis", [True, False])
@pytest.mark.parametrize("supplied_model", [True, False])
def test_reference_flux_is_exact_in_a_band_gap(
    supplied_model: bool, gap_in_axis: bool
) -> None:
    """With the reference in a gap in the band, whether its channels are absent or
    blank, PI is the source's at that frequency, in 1D, a batch and their cleans."""
    freq_arr_hz = np.linspace(800e6, 1800e6, 288)
    in_gap = (freq_arr_hz > 1000e6) & (freq_arr_hz < 1290e6)
    if gap_in_axis:
        freq_arr_hz = freq_arr_hz[~in_gap]
        in_gap = np.zeros(freq_arr_hz.size, dtype=bool)
    lam_sq_0_m2 = float(freq_to_lambda2(1100e6))

    def stokes_i_at(freq_hz: Any) -> Any:
        return (freq_hz / 1.2e9) ** -1.1

    stokes_i = stokes_i_at(freq_arr_hz)
    angle = 40 * (freq_to_lambda2(freq_arr_hz) - lam_sq_0_m2)
    complex_pol = 0.1 * stokes_i * np.exp(2j * angle)
    complex_pol[in_gap] = np.nan
    error = np.full(freq_arr_hz.size, 1e-3)
    kwargs: dict[str, Any] = {
        "lam_sq_0_m2": lam_sq_0_m2,
        "phi_max_radm2": 300.0,
        "d_phi_radm2": 2.0,
    }
    if supplied_model:
        kwargs |= {"stokes_i_model_arr": stokes_i, "stokes_i_model_error": 0 * error}
    else:
        kwargs |= {"stokes_i_arr": stokes_i, "stokes_i_error_arr": error}

    synth = run_rmsynth(freq_arr_hz, complex_pol, error * (1 + 1j), **kwargs)
    clean = run_rmclean_from_synth(synth)
    for name in ("stokes_i_arr", "stokes_i_model_arr"):
        if name in kwargs:
            kwargs[name] = kwargs[name][np.newaxis]
    batch = run_rmsynth_batch(
        freq_arr_hz, complex_pol[np.newaxis], error * (1 + 1j), **kwargs
    )
    batch_clean = run_rmclean_from_synth_batch(batch)

    ref_flux = stokes_i_at(1100e6)
    for result in (synth, batch):
        assert result.stokes_i_arrs.stokes_i_ref_flux == pytest.approx(
            ref_flux, rel=1e-6
        )
        assert result.fdf_parameters["peak_pi_fit"].item() == pytest.approx(
            0.1 * ref_flux, rel=1e-3
        )
    for cleaned in (clean, batch_clean):
        row = cleaned.fdf_parameters.row(0, named=True)
        assert row["peak_pi_fit_debias"] / row["frac_pol"] == pytest.approx(
            ref_flux, rel=1e-6
        )


# Channels without Stokes I, by where the gap falls in the band
GAPS_HZ = {"edge": (1300e6, np.inf), "mid_band": (1100e6, 1400e6)}
# The same Faraday depths whichever channels are used, for exact comparison
PHI_GRID: dict[str, Any] = {"phi_max_radm2": 1000.0, "d_phi_radm2": 3.0}


def wide_batch() -> Batch:
    """Three sources over 125 channels, 800 to 1800 MHz, the first at 30 rad/m^2."""
    rng = np.random.default_rng(125)
    freq_arr_hz = np.linspace(800e6, 1800e6, 125)
    rm = np.array([[30.0], [-75.0], [140.0]])
    alpha = np.array([[-0.8], [-0.3], [-1.1]])
    stokes_i = (freq_arr_hz / 1.1e9) ** alpha
    sigma = 0.01
    complex_pol = 0.1 * stokes_i * np.exp(2j * rm * freq_to_lambda2(freq_arr_hz))
    noise = rng.normal(0, sigma, size=(3, *complex_pol.shape))
    return Batch(
        freq_arr_hz=freq_arr_hz,
        complex_pol_arr=complex_pol + noise[0] + 1j * noise[1],
        complex_pol_error=np.full(complex_pol.shape, sigma * (1 + 1j)),
        stokes_i_arr=stokes_i + noise[2],
        stokes_i_error_arr=np.full(stokes_i.shape, sigma),
    )


def in_gap(freq_arr_hz: NDArray[np.floating], gap: str) -> NDArray[np.bool_]:
    low, high = GAPS_HZ[gap]
    return (freq_arr_hz > low) & (freq_arr_hz < high)


def without_stokes_i(data: Batch, row: int, gap: str, blank: str = "both") -> Batch:
    """The batch with one spectrum's Stokes I, its error or both blank in the gap."""
    missing = in_gap(data.freq_arr_hz, gap)
    stokes_i, error = data.stokes_i_arr.copy(), data.stokes_i_error_arr.copy()
    if blank != "error":
        stokes_i[row, missing] = np.nan
    if blank != "stokes_i":
        error[row, missing] = np.nan
    return data._replace(stokes_i_arr=stokes_i, stokes_i_error_arr=error)


def one_spectrum(
    data: Batch, row: int, keep: NDArray[np.bool_] | None = None, **kwargs: Any
) -> RMSynth1DResults:
    """`run_rmsynth` on one row, with only the channels in `keep` if given."""
    chan = slice(None) if keep is None else keep
    return run_rmsynth(
        data.freq_arr_hz[chan],
        data.complex_pol_arr[row, chan],
        data.complex_pol_error[row, chan],
        stokes_i_arr=data.stokes_i_arr[row, chan],
        stokes_i_error_arr=data.stokes_i_error_arr[row, chan],
        **(PHI_GRID | kwargs),
    )


def whole_batch(data: Batch, **kwargs: Any) -> RMSynth1DBatchResults:
    return run_rmsynth_batch(
        data.freq_arr_hz,
        data.complex_pol_arr,
        data.complex_pol_error,
        stokes_i_arr=data.stokes_i_arr,
        stokes_i_error_arr=data.stokes_i_error_arr,
        **(PHI_GRID | kwargs),
    )


@pytest.mark.parametrize("gap", list(GAPS_HZ))
@pytest.mark.parametrize("blank", ["stokes_i", "error", "both"])
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"do_fit_rmsf": True},
        {"stokes_i_weighting": "per_pixel"},
        {"weight_type": "uniform"},
        {"weight_type": "briggs", "robust": 0.0},
        {"model_error": "linear"},
    ],
    ids=lambda options: "-".join(map(str, options.values())) or "defaults",
)
def test_channels_without_stokes_i_are_as_if_removed(
    gap: str, blank: str, options: dict[str, Any]
) -> None:
    """Every parameter, of the synthesis and the clean, is what the spectrum gives
    with those channels taken out before the call."""
    data = without_stokes_i(wide_batch(), 0, gap, blank)
    keep = ~in_gap(data.freq_arr_hz, gap)
    dropped = one_spectrum(data, 0, **options)
    removed = one_spectrum(data, 0, keep, **options)
    assert_frames_close(dropped.fdf_parameters, removed.fdf_parameters)
    assert_frames_close(dropped.stokes_i_terms, removed.stokes_i_terms)
    assert dropped.fdf_parameters["n_channels"].item() == keep.sum()
    np.testing.assert_array_equal(dropped.stokes_i_arrs.flag_arr, keep)
    np.testing.assert_allclose(
        dropped.rmsf_arrs.rmsf_complex_arr,
        removed.rmsf_arrs.rmsf_complex_arr,
        atol=1e-9,
    )
    assert_frames_close(
        run_rmclean_from_synth(dropped).fdf_parameters,
        run_rmclean_from_synth(removed).fdf_parameters,
    )


def test_channels_without_stokes_i_on_the_default_faraday_depths() -> None:
    """The Faraday depths follow the frequency axis given, so here they differ
    from the shorter axis's. The results still agree."""
    data = without_stokes_i(wide_batch(), 0, "edge")
    keep = ~in_gap(data.freq_arr_hz, "edge")
    default: dict[str, Any] = {"phi_max_radm2": None, "d_phi_radm2": None}
    dropped = one_spectrum(data, 0, **default).fdf_parameters
    removed = one_spectrum(data, 0, keep, **default).fdf_parameters
    for name in ("lam_sq_0_m2", "ref_freq_hz", "fwhm_rmsf_radm2"):
        assert dropped[name].item() == pytest.approx(removed[name].item(), rel=1e-9)
    rm_error = removed["peak_rm_fit_error"].item()
    assert dropped["peak_rm_fit_error"].item() == pytest.approx(rm_error, rel=1e-2)
    assert dropped["peak_rm_fit"].item() == pytest.approx(
        removed["peak_rm_fit"].item(), abs=0.1 * rm_error
    )
    assert dropped["ref_freq_hz"].item() < 1000e6


def test_channels_without_stokes_i_and_channels_without_qu() -> None:
    """Only channels with Q/U and Stokes I count, whichever the others lack."""
    data = without_stokes_i(wide_batch(), 0, "edge")
    data.complex_pol_arr[0, :10] = np.nan
    keep = ~in_gap(data.freq_arr_hz, "edge")
    keep[:10] = False
    dropped, removed = one_spectrum(data, 0), one_spectrum(data, 0, keep)
    assert_frames_close(dropped.fdf_parameters, removed.fdf_parameters)
    batch = whole_batch(data)
    assert_frames_close(batch.fdf_parameters[:1], removed.fdf_parameters)


@pytest.mark.parametrize("gap", list(GAPS_HZ))
@pytest.mark.parametrize("rows", [[0], [0, 1, 2]], ids=["alone", "among_others"])
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"do_fit_rmsf": True},
        {"stokes_i_weighting": "per_pixel"},
        {"stokes_i_weight_alpha": -0.7},
        {"weight_type": "uniform"},
        {"weight_type": "briggs", "robust": 0.0},
        {"model_error": "linear"},
    ],
    ids=lambda options: "-".join(map(str, options.values())) or "defaults",
)
def test_rmsynth_batch_drops_channels_without_stokes_i_as_1d(
    gap: str, rows: list[int], options: dict[str, Any]
) -> None:
    """A spectrum missing Stokes I gives its 1D results in a batch, alone or
    beside spectra with all of theirs, and so do they. Synthesis and clean."""
    full = without_stokes_i(wide_batch(), 0, gap)
    data = Batch(
        full.freq_arr_hz,
        full.complex_pol_arr[rows],
        full.complex_pol_error[rows],
        full.stokes_i_arr[rows],
        full.stokes_i_error_arr[rows],
    )
    batch = whole_batch(data, **options)
    one_by_one = [one_spectrum(data, row, **options) for row in range(len(rows))]
    assert_frames_close(
        batch.fdf_parameters, pl.concat([r.fdf_parameters for r in one_by_one])
    )
    assert_frames_close(
        batch.stokes_i_terms.drop("spectrum"),
        pl.concat([r.stokes_i_terms for r in one_by_one]),
    )
    for group in ("fdf_arrs", "rmsf_arrs", "stokes_i_arrs"):
        for name in getattr(batch, group)._fields:
            np.testing.assert_allclose(
                getattr(getattr(batch, group), name),
                np.stack([getattr(getattr(r, group), name) for r in one_by_one]),
                rtol=1e-6,
                atol=1e-9,
                err_msg=f"{group}.{name}",
            )
    assert_frames_close(
        run_rmclean_from_synth_batch(batch).fdf_parameters,
        pl.concat([run_rmclean_from_synth(r).fdf_parameters for r in one_by_one]),
    )


def test_rmsynth_batch_uses_a_model_only_good_where_stokes_i_is() -> None:
    """A fit that goes negative above the channels it has is still used below, in
    a batch as in 1D."""
    data = wide_batch()
    falling = 1.0 - (data.freq_arr_hz - 800e6) / 700e6
    data.stokes_i_arr[0] = falling
    data = without_stokes_i(data, 0, "edge")
    options: dict[str, Any] = {"fit_function": "linear", "fit_order": 1}
    batch = whole_batch(data, **options)
    assert np.isfinite(batch.fdf_parameters["peak_rm_fit"][0])
    assert_frames_close(
        batch.fdf_parameters[:1], one_spectrum(data, 0, **options).fdf_parameters
    )


def dropped_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING
        and "without finite Stokes I" in record.getMessage()
    ]


def test_a_spectrum_with_no_stokes_i_at_all() -> None:
    """Alone it is an error, in a batch only its own row is blank."""
    data = wide_batch()
    expected = whole_batch(data).fdf_parameters
    stokes_i = data.stokes_i_arr.copy()
    stokes_i[0] = np.nan
    data = data._replace(stokes_i_arr=stokes_i)
    with pytest.raises(ValueError, match="All channels have been masked"):
        one_spectrum(data, 0)
    parameters = whole_batch(data).fdf_parameters
    assert np.isnan(parameters["peak_rm_fit"][0])
    assert np.isnan(parameters["frac_pol"][0])
    assert_frames_close(parameters[1:], expected[1:])


def test_warns_once_of_channels_without_stokes_i(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """1D gives the channels dropped and the band left, a batch the spectra
    affected and the most channels one lost."""
    data = without_stokes_i(wide_batch(), 0, "edge")
    data = without_stokes_i(data, 2, "mid_band")
    # Already flagged in Q/U, so not dropped for want of Stokes I
    data.complex_pol_arr[0, -5:] = np.nan
    edge = in_gap(data.freq_arr_hz, "edge").sum()
    top_mhz = data.freq_arr_hz[~in_gap(data.freq_arr_hz, "edge")].max() / 1e6
    with caplog.at_level(logging.WARNING, logger="rm-lite"):
        one_spectrum(data, 0)
        (message,) = dropped_warnings(caplog)
        assert f"{edge - 5} of 120 channels" in message
        assert f"800.0 to {top_mhz:.1f} MHz" in message
        caplog.clear()
        whole_batch(data)
        (message,) = dropped_warnings(caplog)
        assert "2 of 3 spectra" in message
        assert f"{edge - 5} of 125 channels" in message


@pytest.mark.parametrize("case", ["complete", "not_given", "flagged_in_qu", "ignored"])
def test_no_warning_when_no_channel_lacks_stokes_i(
    case: str, caplog: pytest.LogCaptureFixture
) -> None:
    data = wide_batch()
    if case in ("flagged_in_qu", "ignored"):
        data = without_stokes_i(data, 0, "edge")
    if case == "flagged_in_qu":
        data.complex_pol_arr[0, in_gap(data.freq_arr_hz, "edge")] = np.nan
    with caplog.at_level(logging.WARNING, logger="rm-lite"):
        if case == "not_given":
            args = (data.freq_arr_hz, data.complex_pol_arr, data.complex_pol_error)
            run_rmsynth_batch(*args, **PHI_GRID)
            run_rmsynth(args[0], args[1][0], args[2][0], **PHI_GRID)
        elif case == "ignored":
            one_spectrum(data, 0, ignore_stokes_i=True)
        else:
            whole_batch(data)
            one_spectrum(data, 0)
    assert not dropped_warnings(caplog)


@pytest.mark.parametrize("model_gap", [False, True])
def test_supplied_stokes_i_model_uses_every_channel_it_covers(
    model_gap: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """A model given on each channel is used on all of them, whatever Stokes I
    lacks, and left out only where it is not finite."""
    data = without_stokes_i(wide_batch(), 0, "edge")
    model = (data.freq_arr_hz / 1.1e9) ** np.array([[-0.8], [-0.3], [-1.1]])
    keep = np.ones(data.freq_arr_hz.size, dtype=bool)
    if model_gap:
        keep = ~in_gap(data.freq_arr_hz, "mid_band")
        model[0, ~keep] = np.nan
    models: dict[str, Any] = {
        "stokes_i_model_arr": model,
        "stokes_i_model_error": np.zeros_like(model),
    }
    with caplog.at_level(logging.WARNING, logger="rm-lite"):
        batch = whole_batch(data, **models)
        one = one_spectrum(data, 0, **{name: arr[0] for name, arr in models.items()})
        assert len(dropped_warnings(caplog)) == (2 if model_gap else 0)
    expected = run_rmsynth(
        data.freq_arr_hz[keep],
        data.complex_pol_arr[0, keep],
        data.complex_pol_error[0, keep],
        **{name: arr[0, keep] for name, arr in models.items()},
        **PHI_GRID,
    )
    assert one.fdf_parameters["n_channels"].item() == keep.sum()
    for result in (one, batch):
        flags = np.atleast_2d(result.stokes_i_arrs.flag_arr)[0]
        np.testing.assert_array_equal(flags, keep)
        assert_frames_close(result.fdf_parameters[:1], expected.fdf_parameters)
    clean = run_rmclean_from_synth(expected).fdf_parameters
    assert_frames_close(run_rmclean_from_synth(one).fdf_parameters, clean)
    assert_frames_close(run_rmclean_from_synth_batch(batch).fdf_parameters[:1], clean)
