"""Tests for the synthesis utilities"""

from __future__ import annotations

import dask.array as da
import numpy as np
import pytest
from numpy.random import Generator
from numpy.typing import NDArray
from rm_lite.utils.clean import restore_model
from rm_lite.utils.fitting import (
    StokesIFitOptions,
    fit_rmsf,
    fit_sampled_peak,
    gaussian,
    gaussian_integrand,
)
from rm_lite.utils.spectra import faraday_simple_spectrum
from rm_lite.utils.synthesis import (
    FDFOptions,
    StokesData,
    calc_faraday_moments,
    calc_faraday_peaks,
    calc_peak_stats,
    calculate_sigma_add,
    cdf_percentile,
    compute_rmsynth_params,
    compute_theoretical_noise,
    create_fractional_spectra,
    debias_fdf,
    debias_polarised_intensity,
    freq_to_lambda2,
    get_fwhm_rmsf,
    intrinsic_angle_error_deg,
    lambda2_to_freq,
    make_double_phi_arr,
    make_phi_arr,
    measure_qu_complexity,
    polarisation_angle_deg,
    rmsynth_nufft,
)


def test_freq_lsq_freq():
    rng = np.random.default_rng(0)
    freqs = rng.uniform(1e6, 10e9, 1000)

    assert np.allclose(lambda2_to_freq(freq_to_lambda2(freqs)), freqs)


def test_lsq_freq_lsq():
    rng = np.random.default_rng(0)
    lambda2s = rng.uniform(1e-6, 1, 1000)

    assert np.allclose(freq_to_lambda2(lambda2_to_freq(lambda2s)), lambda2s)


@pytest.mark.parametrize("max_val", [100, 1000, 10000])
@pytest.mark.parametrize("step_val", [1, 10, 100])
def test_phi_arr(max_val: int, step_val: int):
    phi_one = make_phi_arr(max_val, step_val)
    assert len(phi_one) == max_val // step_val * 2 + 1
    assert np.isclose(np.max(phi_one), max_val)
    assert np.isclose(np.min(phi_one), -max_val)
    # Check that middle pixel is 0
    assert phi_one[len(phi_one) // 2] == 0


@pytest.mark.parametrize("max_val", [100, 1000, 10000])
@pytest.mark.parametrize("step_val", [1, 10, 100])
def test_double_phi_arr(max_val: int, step_val: int):
    phi_arr = make_phi_arr(max_val, step_val)
    phi_double_arr = make_double_phi_arr(phi_arr)
    assert len(phi_double_arr) == len(phi_arr) * 2 + 1
    assert np.isclose(np.max(phi_double_arr), (max_val * 2) + step_val)
    assert np.isclose(np.min(phi_double_arr), -(max_val * 2) - step_val)
    # Check that middle pixel is 0
    assert phi_double_arr[len(phi_double_arr) // 2] == 0


def test_moments_unresolved_gaussian():
    phi_arr = make_phi_arr(1000, 1)
    fwhm = 60.0
    amplitude = 3.0
    center = 123.0
    fdf = gaussian(phi_arr, amplitude, center, fwhm=fwhm).astype(np.complex128)

    moments = calc_faraday_moments(fdf, phi_arr, fwhm, fdf_units="per_rmsf")

    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    assert np.isclose(float(moments.mom0), amplitude, rtol=1e-3)
    assert np.isclose(float(moments.mom1), center, rtol=1e-3)
    assert np.isclose(float(moments.mom2), sigma, rtol=1e-3)


def test_moments_ignore_phase():
    # The amplitude-weighted moments discard the FDF phase; the coherent
    # quantities are defined by it, so a phase ramp must move them and only them.
    phi_arr = make_phi_arr(1000, 1)
    fwhm = 60.0
    fdf_real = gaussian(phi_arr, 2.0, -50.0, fwhm=fwhm).astype(np.complex128)
    fdf_rotated = fdf_real * np.exp(2j * 0.5 * phi_arr)

    moments_real = calc_faraday_moments(fdf_real, phi_arr, fwhm, fdf_units="per_rmsf")
    moments_rotated = calc_faraday_moments(
        fdf_rotated, phi_arr, fwhm, fdf_units="per_rmsf"
    )

    assert np.allclose(
        [moments_real.mom0, moments_real.mom1, moments_real.mom2],
        [moments_rotated.mom0, moments_rotated.mom1, moments_rotated.mom2],
    )
    assert float(moments_rotated.pi_lam_sq_0) < 0.5 * float(moments_real.pi_lam_sq_0)


def test_moments_delta_function():
    phi_arr = make_phi_arr(100, 2)
    fwhm = 20.0
    amplitude = 5.0
    fdf = np.zeros_like(phi_arr, dtype=np.complex128)
    index = 60
    fdf[index] = amplitude

    moments = calc_faraday_moments(fdf, phi_arr, fwhm, fdf_units="per_rmsf")

    delta_phi = phi_arr[1] - phi_arr[0]
    assert np.isclose(
        float(moments.mom0),
        amplitude * delta_phi / gaussian_integrand(1.0, fwhm=fwhm),
    )
    assert np.isclose(float(moments.mom1), phi_arr[index])
    assert np.isclose(float(moments.mom2), 0.0)


def test_moments_nd_and_axis():
    phi_arr = make_phi_arr(1000, 1)
    fwhm = 60.0
    fdf_1d = gaussian(phi_arr, 3.0, 123.0, fwhm=fwhm).astype(np.complex128)
    moments_1d = calc_faraday_moments(
        fdf_1d, phi_arr, fwhm, fdf_error=0.01, fdf_units="per_rmsf"
    )

    fdf_3d = np.tile(fdf_1d[:, np.newaxis, np.newaxis], (1, 2, 3))
    moments_3d = calc_faraday_moments(
        fdf_3d, phi_arr, fwhm, fdf_error=0.01, fdf_units="per_rmsf"
    )
    for moment_3d, moment_1d in zip(moments_3d, moments_1d, strict=True):
        assert moment_3d.shape == (2, 3)
        assert np.allclose(moment_3d, moment_1d, equal_nan=True)

    fdf_last = np.moveaxis(fdf_3d, 0, -1)
    moments_last = calc_faraday_moments(
        fdf_last, phi_arr, fwhm, axis=-1, fdf_error=0.01, fdf_units="per_rmsf"
    )
    for moment_last, moment_3d in zip(moments_last, moments_3d, strict=True):
        assert np.allclose(moment_last, moment_3d, equal_nan=True)


def test_moments_threshold():
    phi_arr = make_phi_arr(1000, 1)
    fwhm = 60.0
    strong = gaussian(phi_arr, 3.0, 100.0, fwhm=fwhm)
    weak = gaussian(phi_arr, 0.05, -300.0, fwhm=fwhm)
    fdf = (strong + weak).astype(np.complex128)

    moments = calc_faraday_moments(
        fdf, phi_arr, fwhm, threshold=0.5, fdf_units="per_rmsf"
    )
    moments_clean = calc_faraday_moments(
        strong.astype(np.complex128), phi_arr, fwhm, threshold=0.5, fdf_units="per_rmsf"
    )

    assert np.allclose(
        [moments.mom0, moments.mom1, moments.mom2],
        [moments_clean.mom0, moments_clean.mom1, moments_clean.mom2],
    )
    assert np.isclose(float(moments.mom1), 100.0, atol=1.0)


def test_moments_auto_threshold():
    rng = np.random.default_rng(42)
    phi_arr = make_phi_arr(1000, 1)
    fwhm = 60.0
    center = 100.0
    noise_sigma = 0.1
    signal = gaussian(phi_arr, 5.0, center, fwhm=fwhm)
    noise = rng.normal(0, noise_sigma, phi_arr.shape) + 1j * rng.normal(
        0, noise_sigma, phi_arr.shape
    )
    fdf = signal + noise

    moments = calc_faraday_moments(
        fdf, phi_arr, fwhm, auto_threshold_sigma=5.0, fdf_units="per_rmsf"
    )

    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    assert np.isclose(float(moments.mom1), center, atol=1.0)
    assert np.isclose(float(moments.mom2), sigma, rtol=0.2)


def test_moments_mutually_exclusive_thresholds():
    phi_arr = make_phi_arr(100, 1)
    fdf = np.ones_like(phi_arr, dtype=np.complex128)
    with pytest.raises(ValueError, match="mutually exclusive"):
        calc_faraday_moments(
            fdf,
            phi_arr,
            20.0,
            threshold=1.0,
            auto_threshold_sigma=5.0,
            fdf_units="per_rmsf",
        )


def test_moments_shape_mismatch():
    phi_arr = make_phi_arr(100, 1)
    fdf = np.ones(len(phi_arr) + 1, dtype=np.complex128)
    with pytest.raises(ValueError, match="length"):
        calc_faraday_moments(fdf, phi_arr, 20.0, fdf_units="per_rmsf")


def test_moments_empty_spectrum():
    phi_arr = make_phi_arr(100, 1)
    fdf = np.zeros((len(phi_arr), 2), dtype=np.complex128)
    fdf[:, 1] = gaussian(phi_arr, 1.0, 0.0, fwhm=20.0)

    moments = calc_faraday_moments(fdf, phi_arr, 20.0, fdf_units="per_rmsf")

    assert moments.mom0[0] == 0.0
    assert np.isnan(moments.mom1[0])
    assert np.isnan(moments.mom2[0])
    assert np.isfinite(moments.mom1[1])


def test_moments_dask():
    phi_arr = make_phi_arr(1000, 1)
    fwhm = 60.0
    fdf_1d = gaussian(phi_arr, 3.0, 123.0, fwhm=fwhm).astype(np.complex128)
    fdf_3d = np.tile(fdf_1d[:, np.newaxis, np.newaxis], (1, 4, 4))
    fdf_dask = da.from_array(fdf_3d, chunks=(len(phi_arr), 2, 2))

    moments_numpy = calc_faraday_moments(
        fdf_3d, phi_arr, fwhm, fdf_error=0.01, fdf_units="per_rmsf"
    )
    moments_dask = calc_faraday_moments(
        fdf_dask, phi_arr, fwhm, fdf_error=0.01, fdf_units="per_rmsf"
    )

    for moment_dask, moment_numpy in zip(moments_dask, moments_numpy, strict=True):
        assert isinstance(moment_dask, da.Array)
        assert np.allclose(moment_dask.compute(), moment_numpy, equal_nan=True)

    moments_dask_auto = calc_faraday_moments(
        fdf_dask,
        phi_arr,
        fwhm,
        auto_threshold_sigma=5.0,
        fdf_error=0.01,
        fdf_units="per_rmsf",
    )
    moments_numpy_auto = calc_faraday_moments(
        fdf_3d,
        phi_arr,
        fwhm,
        auto_threshold_sigma=5.0,
        fdf_error=0.01,
        fdf_units="per_rmsf",
    )
    for moment_dask, moment_numpy in zip(
        moments_dask_auto, moments_numpy_auto, strict=True
    ):
        assert isinstance(moment_dask, da.Array)
        assert np.allclose(moment_dask.compute(), moment_numpy, equal_nan=True)


def test_debias_polarised_intensity():
    # A peak well above the noise barely moves; noise-dominated goes to zero.
    assert np.isclose(debias_polarised_intensity(10.0, 0.1), 10.0, rtol=1e-3)
    assert debias_polarised_intensity(1.0, 0.1) < 1.0
    assert debias_polarised_intensity(0.1, 1.0) == 0.0

    amplitudes = np.array([10.0, 1.0, 0.1])
    debiased = debias_polarised_intensity(amplitudes, 0.1)
    assert (debiased <= amplitudes).all()


def test_fit_sampled_peak_interpolates_between_samples():
    def parabola(offset: float) -> float:
        return 2.0 - 0.5 * (offset - 0.25) ** 2

    below, at, above = (
        np.array(parabola(offset), dtype=np.complex128) for offset in (-1.0, 0.0, 1.0)
    )
    peak = fit_sampled_peak(below, at, above)

    # An exact parabola is recovered exactly, peak a quarter sample along.
    assert np.isclose(float(peak.offset), 0.25)
    assert np.isclose(float(peak.amplitude), 2.0)
    # The value is interpolated a quarter of the way to the upper neighbour.
    assert np.isclose(peak.value, 0.75 * parabola(0.0) + 0.25 * parabola(1.0))


def test_fit_sampled_peak_without_a_maximum():
    # Convex, flat, and a hole where the peak sample should be.
    for samples in ([1.0, 2.0, 4.0], [1.0, 1.0, 1.0], [1.0, np.nan, 1.0]):
        below, at, above = np.array(samples, dtype=np.complex128)
        peak = fit_sampled_peak(below, at, above)
        for field in peak:
            assert np.isnan(field)


def test_peaks_recover_a_thin_source():
    phi_arr = make_phi_arr(300.0, 5.0)
    fwhm, amplitude, rm, pa0, lam_sq_0 = 40.0, 2.0, 37.3, 30.0, 0.05
    # A Faraday-thin FDF: an RMSF-shaped lobe at the source's reference angle.
    fdf = gaussian(
        phi_arr,
        amplitude * np.exp(2j * (np.deg2rad(pa0) + rm * lam_sq_0)),
        rm,
        fwhm=fwhm,
    ).astype(np.complex128)

    peaks = calc_faraday_peaks(
        fdf,
        phi_arr,
        fwhm,
        fdf_error=0.01,
        lam_sq_0_m2=lam_sq_0,
        lambda_sq_arr_m2=np.linspace(0.03, 0.07, 36),
    )

    # The parabola is sub-sample: the RM lands well inside the 5 rad/m^2 grid.
    assert np.isclose(float(peaks.peak_pi), amplitude, rtol=1e-3)
    assert np.isclose(float(peaks.peak_rm_radm2), rm, atol=0.5)
    assert np.isclose(float(peaks.peak_pa0_deg), pa0, atol=0.5)
    # Angle at the reference lambda^2 is the intrinsic angle plus the rotation.
    assert np.isclose(
        float(peaks.peak_pa_deg), (pa0 + np.degrees(rm * lam_sq_0)) % 180, atol=0.5
    )
    # Errors all scale as 1/SNR, so a 200-sigma peak is pinned down tightly.
    assert np.isclose(float(peaks.peak_pi_error), 0.01)
    assert 0 < float(peaks.peak_rm_error_radm2) < 1.0
    assert 0 < float(peaks.peak_pa_error_deg) < 1.0
    assert 0 < float(peaks.peak_pa0_error_deg) < 5.0
    # Debiasing a high-SNR peak barely moves it, and never up.
    assert 0 < float(peaks.peak_pi_debias) <= float(peaks.peak_pi)


def test_peaks_nd_and_axis():
    phi_arr = make_phi_arr(300.0, 5.0)
    fwhm = 40.0
    fdf_1d = gaussian(phi_arr, 2.0, 37.3, fwhm=fwhm).astype(np.complex128)
    peaks_1d = calc_faraday_peaks(fdf_1d, phi_arr, fwhm, fdf_error=0.01)

    fdf_3d = np.tile(fdf_1d[:, np.newaxis, np.newaxis], (1, 2, 3))
    peaks_3d = calc_faraday_peaks(fdf_3d, phi_arr, fwhm, fdf_error=0.01)
    for peak_3d, peak_1d in zip(peaks_3d, peaks_1d, strict=True):
        assert peak_3d.shape == (2, 3)
        assert np.allclose(peak_3d, peak_1d, equal_nan=True)

    fdf_last = np.moveaxis(fdf_3d, 0, -1)
    peaks_last = calc_faraday_peaks(fdf_last, phi_arr, fwhm, fdf_error=0.01, axis=-1)
    for peak_last, peak_3d in zip(peaks_last, peaks_3d, strict=True):
        assert np.allclose(peak_last, peak_3d, equal_nan=True)


def test_peaks_dask_matches_numpy():
    phi_arr = make_phi_arr(300.0, 5.0)
    fwhm = 40.0
    fdf_1d = gaussian(phi_arr, 2.0, 37.3, fwhm=fwhm).astype(np.complex128)
    fdf_3d = np.tile(fdf_1d[:, np.newaxis, np.newaxis], (1, 4, 4))
    # Chunked along Faraday depth too: the peak is a reduction, not a per-chunk
    # search, so a split axis must give the same answer.
    fdf_dask = da.from_array(fdf_3d, chunks=(len(phi_arr) // 2, 2, 2))

    peaks_numpy = calc_faraday_peaks(fdf_3d, phi_arr, fwhm, fdf_error=0.01)
    peaks_dask = calc_faraday_peaks(fdf_dask, phi_arr, fwhm, fdf_error=0.01)

    for peak_dask, peak_numpy in zip(peaks_dask, peaks_numpy, strict=True):
        assert isinstance(peak_dask, da.Array)
        assert np.allclose(peak_dask.compute(), peak_numpy, equal_nan=True)


def test_peaks_without_a_peak():
    """A spectrum with nothing to peak at, as against one the fit cannot refine."""
    phi_arr = make_phi_arr(100.0, 1.0)
    flat = np.zeros((len(phi_arr), 3), dtype=np.complex128)
    all_nan = np.full((len(phi_arr), 3), np.nan, dtype=np.complex128)
    constant = np.full((len(phi_arr), 3), 3.0, dtype=np.complex128)

    for fdf in (flat, all_nan, constant):
        peaks = calc_faraday_peaks(fdf, phi_arr, 20.0, fdf_error=0.01)
        for name, peak in peaks._asdict().items():
            # The noise is a property of the observation, not of a detection,
            # so it is reported whether or not there is a peak to go with it.
            if name == "peak_pi_error":
                assert (peak == 0.01).all()
            else:
                assert np.isnan(peak).all()


@pytest.mark.parametrize("end", [0, -1])
def test_peaks_on_an_end_sample_are_reported_unrefined(end: int):
    """A peak with no neighbour on one side is reported where it sits.

    Blanking it instead left holes scattered over the noise of every peak map,
    since an FDF's ends carry more power than its middle.
    """
    phi_arr = make_phi_arr(100.0, 1.0)
    fdf = np.zeros((len(phi_arr), 3), dtype=np.complex128)
    fdf[:] = np.arange(len(phi_arr))[:, np.newaxis] * 1e-3
    fdf[end] = 5.0

    peaks = calc_faraday_peaks(fdf, phi_arr, 20.0, fdf_error=0.01)
    # The sample itself, at its own Faraday depth, with no sub-sample shift.
    np.testing.assert_allclose(peaks.peak_pi, 5.0)
    np.testing.assert_allclose(peaks.peak_rm_radm2, phi_arr[end])
    assert np.isfinite(peaks.peak_pa_deg).all()
    assert np.isfinite(peaks.peak_rm_error_radm2).all()


def test_peaks_survive_a_non_finite_neighbour():
    """A NaN beside the peak costs the refinement, not the pixel."""
    phi_arr = make_phi_arr(100.0, 1.0)
    fdf = gaussian(phi_arr, 2.0, 10.0, fwhm=20.0).astype(np.complex128)
    peak_index = int(np.argmax(np.abs(fdf)))
    fdf[peak_index + 1] = np.nan

    peaks = calc_faraday_peaks(fdf, phi_arr, 20.0, fdf_error=0.01)
    np.testing.assert_allclose(float(peaks.peak_pi), np.abs(fdf[peak_index]))
    np.testing.assert_allclose(float(peaks.peak_rm_radm2), phi_arr[peak_index])


def test_peaks_report_faint_peaks_with_their_snr():
    # Peaks carry no detection cut; the caller selects on peak_pi / peak_pi_error.
    phi_arr = make_phi_arr(300.0, 5.0)
    fwhm = 40.0
    bright = gaussian(phi_arr, 2.0, 37.3, fwhm=fwhm).astype(np.complex128)
    faint = gaussian(phi_arr, 0.05, -100.0, fwhm=fwhm).astype(np.complex128)
    fdf = np.stack([bright, faint], axis=-1)

    peaks = calc_faraday_peaks(fdf, phi_arr, fwhm, fdf_error=0.1)

    assert np.isfinite(peaks.peak_pi).all()
    assert np.isfinite(peaks.peak_rm_radm2).all()
    snr = peaks.peak_pi / peaks.peak_pi_error
    assert snr[0] > 5.0
    assert snr[1] < 5.0


def test_peaks_blank_what_they_were_not_given():
    phi_arr = make_phi_arr(300.0, 5.0)
    fwhm = 40.0
    fdf = gaussian(phi_arr, 2.0, 37.3, fwhm=fwhm).astype(np.complex128)

    bare = calc_faraday_peaks(fdf, phi_arr, fwhm)
    assert np.isfinite(bare.peak_pi)
    assert np.isfinite(bare.peak_rm_radm2)
    assert np.isnan(bare.peak_pi_error)
    assert np.isnan(bare.peak_pi_debias)
    assert np.isnan(bare.peak_rm_error_radm2)
    assert np.isnan(bare.peak_pa_error_deg)
    # An angle needs no noise estimate, an intrinsic angle needs a reference.
    assert np.isfinite(bare.peak_pa_deg)
    assert np.isnan(bare.peak_pa0_deg)

    no_channels = calc_faraday_peaks(
        fdf, phi_arr, fwhm, fdf_error=0.01, lam_sq_0_m2=0.05
    )
    assert np.isfinite(no_channels.peak_pa0_deg)
    assert np.isnan(no_channels.peak_pa0_error_deg)


def test_intrinsic_angle_error_of_equally_weighted_channels():
    """Is Brentjens & de Bruyn's, but for the degrees of freedom they take off."""
    n_chan = 125
    lambda_sq_arr_m2 = freq_to_lambda2(np.linspace(800e6, 1800e6, n_chan))
    lam_sq_0_m2 = float(np.mean(lambda_sq_arr_m2))
    peaks = calc_peak_stats(
        peak_pi=2.0,
        peak_rm_radm2=37.3,
        peak_fdf=2.0 + 0.0j,
        fwhm_rmsf_radm2=40.0,
        fdf_error=0.1,
        lam_sq_0_m2=lam_sq_0_m2,
        lambda_sq_arr_m2=lambda_sq_arr_m2,
    )
    np.testing.assert_allclose(
        intrinsic_angle_error_deg(2.0, 0.1, lam_sq_0_m2, lambda_sq_arr_m2),
        peaks.peak_pa0_error_deg * np.sqrt((n_chan - 1) / (n_chan - 2)),
        rtol=1e-12,
    )


def test_peaks_debias_leaves_low_snr_peaks_alone():
    phi_arr = make_phi_arr(300.0, 5.0)
    fwhm = 40.0
    fdf = gaussian(phi_arr, 2.0, 37.3, fwhm=fwhm).astype(np.complex128)

    # Noise a third of the peak: below the 5-sigma cut, so no correction.
    peaks = calc_faraday_peaks(fdf, phi_arr, fwhm, fdf_error=0.67)
    assert float(peaks.peak_pi_debias) == float(peaks.peak_pi)

    peaks = calc_faraday_peaks(fdf, phi_arr, fwhm, fdf_error=0.1)
    assert float(peaks.peak_pi_debias) < float(peaks.peak_pi)


def test_peaks_reject_real_input():
    phi_arr = make_phi_arr(100.0, 1.0)
    fdf = np.abs(gaussian(phi_arr, 1.0, 0.0, fwhm=20.0))
    with pytest.raises(ValueError, match="must be complex"):
        calc_faraday_peaks(fdf, phi_arr, 20.0)


def test_peaks_reject_a_bad_phi_arr():
    fdf = np.ones(4, dtype=np.complex128)
    for phi_arr in (np.array([1.0]), np.ones((4, 2))):
        with pytest.raises(ValueError, match="1D with at least two samples"):
            calc_faraday_peaks(fdf, phi_arr, 20.0)


def test_peaks_shape_mismatch():
    phi_arr = make_phi_arr(100.0, 1.0)
    fdf = np.ones(len(phi_arr) + 1, dtype=np.complex128)
    with pytest.raises(ValueError, match="length"):
        calc_faraday_peaks(fdf, phi_arr, 20.0)


def test_debias_fdf_noise_only():
    rng = np.random.default_rng(1234)
    sigma = 0.1
    noise = rng.normal(0, sigma, (2, 100, 100)) + 1j * rng.normal(
        0, sigma, (2, 100, 100)
    )
    phi_arr = np.array([-10.0, 10.0])

    debiased = debias_fdf(noise, phi_arr, lam_sq_0_m2=0.0)

    # abs() has a Rayleigh mean of sigma*sqrt(pi/2); the projection should be
    # near-zero-mean noise (a small residual bias remains, per the paper)
    rayleigh_mean = float(np.mean(np.abs(noise)))
    assert np.isclose(rayleigh_mean, sigma * np.sqrt(np.pi / 2), rtol=0.05)
    assert np.abs(np.mean(debiased)) < 0.1 * rayleigh_mean
    assert np.isclose(np.std(debiased), sigma, rtol=0.1)


def test_debias_fdf_recovers_signal():
    rng = np.random.default_rng(1234)
    sigma = 0.05
    signal = 2.0
    phi_arr = np.array([-10.0, 10.0])
    # Angles either side of the -pi/pi wrap; theta = 0 also catches a Q/U swap.
    for theta in [0.0, np.pi / 3, np.pi - 0.05, -np.pi + 0.05]:
        fdf = signal * np.exp(1j * theta) + (
            rng.normal(0, sigma, (2, 64, 64)) + 1j * rng.normal(0, sigma, (2, 64, 64))
        )
        debiased = debias_fdf(fdf, phi_arr, lam_sq_0_m2=0.0)
        assert np.isclose(np.mean(debiased), signal, rtol=0.02)


def gradient_rm_cube(
    rng: Generator,
) -> tuple[NDArray[np.complex128], NDArray[np.floating], float, NDArray[np.floating]]:
    """Thin-source FDF cube with a steep RM gradient across the map."""
    lam_sq_0_m2 = 0.1
    fwhm = 60.0
    phi_arr = make_phi_arr(150, 10)
    ny = nx = 32
    # RM gradient of ~5 rad/m^2 per pixel: the FDF angle spins ~1 rad per
    # pixel, breaking the smooth-angle assumption of the underotated filter
    rm_map = np.broadcast_to(np.linspace(-80, 80, nx), (ny, nx))
    psi0 = 0.5
    profile = gaussian(phi_arr[:, None, None], 1.0, rm_map[None], fwhm=fwhm)
    fdf = profile * np.exp(2j * (psi0 + rm_map[None] * lam_sq_0_m2))
    fdf += rng.normal(0, 0.02, fdf.shape) + 1j * rng.normal(0, 0.02, fdf.shape)
    return fdf, phi_arr, lam_sq_0_m2, np.sum(profile, axis=0)


def test_debias_fdf_rm_gradient():
    rng = np.random.default_rng(1234)
    fdf, phi_arr, lam_sq_0_m2, signal_total = gradient_rm_cube(rng)

    debiased = debias_fdf(fdf, phi_arr, lam_sq_0_m2=lam_sq_0_m2)
    plain = debias_fdf(fdf, phi_arr, lam_sq_0_m2=0.0)

    # The peak-RM derotation makes the filtered angle spatially smooth, so
    # the signed sum recovers the true signal despite the RM gradient...
    assert np.allclose(np.sum(debiased, axis=0), signal_total, rtol=0.07)
    # ...while the original (underotated) method depolarises here
    assert np.median(np.sum(plain, axis=0) / signal_total) < 0.9


def test_debias_fdf_dask_matches_numpy():
    rng = np.random.default_rng(1234)
    fdf = rng.normal(0, 1, (4, 32, 32)) + 1j * rng.normal(0, 1, (4, 32, 32))
    fdf[:2] += 3.0 * np.exp(1j * 1.0)
    phi_arr = np.arange(4, dtype=np.float64) * 10.0

    debiased_numpy = debias_fdf(fdf, phi_arr, lam_sq_0_m2=0.1)
    debiased_dask = debias_fdf(
        da.from_array(fdf, chunks=(4, 16, 16)), phi_arr, lam_sq_0_m2=0.1
    )

    assert isinstance(debiased_dask, da.Array)
    assert np.allclose(debiased_dask.compute(), debiased_numpy)

    with pytest.raises(ValueError, match="single chunk"):
        debias_fdf(da.from_array(fdf, chunks=(2, 16, 16)), phi_arr, lam_sq_0_m2=0.1)


def test_debias_fdf_validation():
    fdf = np.ones((4, 8, 8), dtype=np.complex128)
    phi_arr = np.arange(4, dtype=np.float64) * 10.0
    with pytest.raises(ValueError, match="odd"):
        debias_fdf(fdf, phi_arr, lam_sq_0_m2=0.0, filter_size=4)
    with pytest.raises(ValueError, match="spatial"):
        debias_fdf(np.ones(4, dtype=np.complex128), phi_arr, lam_sq_0_m2=0.0)
    with pytest.raises(ValueError, match="length"):
        debias_fdf(fdf, np.arange(5, dtype=np.float64) * 10.0, lam_sq_0_m2=0.0)


def test_moments_signed_real_input():
    phi_arr = make_phi_arr(100, 1)
    fwhm = 20.0
    signed = gaussian(phi_arr, 2.0, 0.0, fwhm=fwhm) - 0.5

    moments = calc_faraday_moments(signed, phi_arr, fwhm, fdf_units="per_rmsf")

    delta_phi = phi_arr[1] - phi_arr[0]
    expected = np.sum(signed) * delta_phi / gaussian_integrand(1.0, fwhm=fwhm)
    assert np.isclose(float(moments.mom0), expected)
    # abs() of the same values gives a strictly larger mom0
    folded = calc_faraday_moments(
        np.abs(signed).astype(np.complex128), phi_arr, fwhm, fdf_units="per_rmsf"
    )
    assert float(folded.mom0) > float(moments.mom0)


def test_moments_debias_option():
    rng = np.random.default_rng(1234)
    fdf, phi_arr, lam_sq_0_m2, signal_total = gradient_rm_cube(rng)
    fwhm = 60.0

    moments = calc_faraday_moments(
        fdf, phi_arr, fwhm, debias=True, lam_sq_0_m2=lam_sq_0_m2, fdf_units="per_rmsf"
    )
    manual = calc_faraday_moments(
        debias_fdf(fdf, phi_arr, lam_sq_0_m2=lam_sq_0_m2),
        phi_arr,
        fwhm,
        fdf_units="per_rmsf",
    )

    assert np.allclose(moments.mom0, manual.mom0, equal_nan=True)
    delta_phi = phi_arr[1] - phi_arr[0]
    expected_mom0 = signal_total * delta_phi / gaussian_integrand(1.0, fwhm=fwhm)
    assert np.allclose(moments.mom0, expected_mom0, rtol=0.1)

    with pytest.raises(ValueError, match="required"):
        calc_faraday_moments(fdf, phi_arr, fwhm, debias=True, fdf_units="per_rmsf")
    with pytest.raises(ValueError, match="not supported"):
        calc_faraday_moments(
            fdf,
            phi_arr,
            fwhm,
            debias=True,
            lam_sq_0_m2=lam_sq_0_m2,
            auto_threshold_sigma=5.0,
            fdf_units="per_rmsf",
        )


def test_moments_auto_threshold_dask_multichunk_guard():
    # The auto-threshold estimate reduces over Faraday depth, which dask cannot do
    # across chunks, so it must raise clearly rather than fail opaquely.
    phi_arr = make_phi_arr(200, 1)
    fdf = np.zeros((len(phi_arr), 4, 4), dtype=np.complex128)
    fdf_dask = da.from_array(fdf, chunks=(50, 4, 4))
    with pytest.raises(ValueError, match="single chunk"):
        calc_faraday_moments(
            fdf_dask, phi_arr, 20.0, auto_threshold_sigma=5.0, fdf_units="per_rmsf"
        )


def test_moments_auto_threshold_broad_source():
    # A broad component dominates median(|FDF|) and would mask the source; mad_std
    # on the real/imag parts stays robust.
    rng = np.random.default_rng(7)
    phi_arr = make_phi_arr(150, 1)
    fwhm = 200.0
    noise_sigma = 0.05
    signal = gaussian(phi_arr, 5.0, 0.0, fwhm=fwhm)
    noise = rng.normal(0, noise_sigma, phi_arr.shape) + 1j * rng.normal(
        0, noise_sigma, phi_arr.shape
    )
    fdf = signal + noise

    moments = calc_faraday_moments(
        fdf, phi_arr, fwhm, auto_threshold_sigma=5.0, fdf_units="per_rmsf"
    )

    assert np.isfinite(moments.mom1)
    assert float(moments.mom0) > 0
    assert abs(float(moments.mom1)) < 30.0


def test_moments_debias_threshold_guard():
    # A positive threshold on the signed debiased amplitudes would clip the
    # negative noise samples the debias relies on, so it must be rejected.
    phi_arr = make_phi_arr(50, 1)
    fdf = np.ones((len(phi_arr), 4, 4), dtype=np.complex128)
    with pytest.raises(ValueError, match="not supported"):
        calc_faraday_moments(
            fdf,
            phi_arr,
            20.0,
            debias=True,
            lam_sq_0_m2=0.1,
            threshold=0.5,
            fdf_units="per_rmsf",
        )


def test_moments_min_weight_fraction_signed():
    phi_arr = make_phi_arr(100, 1)
    fwhm = 20.0
    # Signed spectrum that nearly cancels: net weight is a tiny positive value
    signed = np.zeros_like(phi_arr)
    signed[10] = 1.0
    signed[20] = -0.999

    # Default guard (weight_sum > 0) admits the tiny positive sum -> the mean
    # Faraday depth is a finite but meaningless value.
    default = calc_faraday_moments(signed, phi_arr, fwhm, fdf_units="per_rmsf")
    assert np.isfinite(default.mom1)

    # Opt-in floor masks the near-cancelling spectrum symmetrically.
    guarded = calc_faraday_moments(
        signed, phi_arr, fwhm, min_weight_fraction=0.1, fdf_units="per_rmsf"
    )
    assert np.isnan(guarded.mom1)
    assert np.isnan(guarded.mom2)
    # mom0 (integrated flux) is unaffected by the guard.
    assert np.isclose(float(guarded.mom0), float(default.mom0))

    # For non-negative |FDF| input the guard is a no-op (ratio == 1).
    pos = gaussian(phi_arr, 2.0, 0.0, fwhm=fwhm).astype(np.complex128)
    plain = calc_faraday_moments(pos, phi_arr, fwhm, fdf_units="per_rmsf")
    floored = calc_faraday_moments(
        pos, phi_arr, fwhm, min_weight_fraction=0.5, fdf_units="per_rmsf"
    )
    assert np.allclose(
        [plain.mom0, plain.mom1, plain.mom2],
        [floored.mom0, floored.mom1, floored.mom2],
    )


def stokes_data(
    stokes_i: NDArray[np.floating],
    stokes_i_error: NDArray[np.floating],
    freq_arr_hz: NDArray[np.floating],
) -> StokesData:
    """A StokesData with flat, noiseless Q/U, so only the Stokes I fit matters."""
    pol = np.full(freq_arr_hz.size, 0.1 + 0.0j, dtype=np.complex128)
    return StokesData(
        complex_pol_arr=pol,
        complex_pol_error=np.full_like(pol, 1e-3),
        freq_arr_hz=freq_arr_hz,
        stokes_i_arr=stokes_i,
        stokes_i_error_arr=stokes_i_error,
    )


def test_fractional_spectra_snr_cut_needs_an_error() -> None:
    """The 1D path rejects the same silent no-op the cube path does."""
    freq = np.linspace(800e6, 1800e6, 64)
    stokes_i = np.full(freq.size, 1.0)
    data = stokes_data(stokes_i, np.zeros(freq.size), freq)

    with pytest.raises(ValueError, match="needs a Stokes I error"):
        create_fractional_spectra(data, float(freq.mean()), StokesIFitOptions())

    # No cut, no requirement: an unweighted fit is fine when nothing depends on SNR.
    result = create_fractional_spectra(
        data, float(freq.mean()), StokesIFitOptions(snr_cut=None)
    )
    assert result is not None


def test_fractional_spectra_falls_back_rather_than_raising() -> None:
    """An unusable model is a data condition, so 1D warns and carries on."""
    rng = np.random.default_rng(20260826)
    freq = np.linspace(800e6, 1800e6, 125)
    stokes_i = rng.normal(0, 0.05, freq.size) + 0.01
    data = stokes_data(stokes_i, np.full(freq.size, 0.05), freq)

    options = StokesIFitOptions(snr_cut=None, fit_function="linear")
    result = create_fractional_spectra(data, float(freq.mean()), options)
    assert result is not None
    model = result.stokes_data.stokes_i_model_arr
    assert model is not None
    assert np.all(np.isfinite(model))
    assert np.allclose(model, np.mean(stokes_i)), "not the flat fallback"
    assert np.all(np.isfinite(result.stokes_data.complex_pol_arr))

    # And it is the gate doing it, not a fit that happened to come out flat:
    # the same fit on data shifted clear of zero keeps its spectral shape.
    lifted = stokes_data(stokes_i + 1.0, np.full(freq.size, 0.05), freq)
    ungated = create_fractional_spectra(lifted, float(freq.mean()), options)
    assert ungated is not None
    ungated_model = ungated.stokes_data.stokes_i_model_arr
    assert ungated_model is not None
    assert not np.allclose(ungated_model, np.mean(stokes_i + 1.0))


def test_moments_noise_flux_closed_form():
    # abs() rectifies, so mom0 grows with the summed range; mom0_debias removes
    # exactly that.
    rng = np.random.default_rng(20240904)
    fwhm = 57.4
    sigma = 0.05
    for phi_max in (250.0, 1000.0):
        phi_arr = make_phi_arr(phi_max, 2.0)
        noise = rng.normal(0, sigma, (phi_arr.size, 24, 24)) + 1j * rng.normal(
            0, sigma, (phi_arr.size, 24, 24)
        )
        moments = calc_faraday_moments(
            noise, phi_arr, fwhm, fdf_error=sigma, fdf_units="per_rmsf"
        )

        areas = phi_arr.size * 2.0 / (fwhm * gaussian_integrand(1.0, fwhm=1.0))
        expected = np.sqrt(np.pi / 2) * sigma * areas
        assert np.isclose(float(np.mean(moments.mom0)), expected, rtol=0.02)
        # and the correction lands on zero, well inside its own error
        assert abs(float(np.mean(moments.mom0_debias))) < 0.2 * float(
            np.mean(moments.mom0_error)
        )


def test_moments_pi_lam_sq_0_is_polarisation_at_reference():
    # Summing the complex FDF keeps the phase, giving the polarisation at lam_sq_0.
    phi_arr = make_phi_arr(600.0, 1.0)
    fwhm = 60.0
    lam_sq_0_m2 = 0.1
    components = ((10.0, -90.0, 0.0), (6.0, 30.0, 0.7), (4.0, 200.0, 2.0))

    fdf = np.zeros_like(phi_arr, dtype=np.complex128)
    for amp, rm, psi0 in components:
        phase = 2.0 * (psi0 + rm * lam_sq_0_m2)
        fdf += amp * np.exp(1j * phase) * gaussian(phi_arr, 1.0, rm, fwhm=fwhm)

    moments = calc_faraday_moments(fdf, phi_arr, fwhm, fdf_units="per_rmsf")

    expected = sum(
        amp * np.exp(2j * (psi0 + rm * lam_sq_0_m2)) for amp, rm, psi0 in components
    )
    assert np.isclose(float(moments.pi_lam_sq_0), abs(expected), rtol=1e-3)
    assert np.isclose(
        float(moments.pa_lam_sq_0), polarisation_angle_deg(expected), atol=0.1
    )
    # mom0 is angle-blind, so it recovers the scalar total instead
    assert np.isclose(
        float(moments.mom0), sum(amp for amp, _, _ in components), rtol=1e-3
    )


def test_moments_pi_lam_sq_0_cancels_where_mom0_does_not():
    # Polarisation phase is 2*psi, so components 90 deg apart cancel in the coherent
    # sum while the amplitude sum is unchanged.
    phi_arr = make_phi_arr(600.0, 1.0)
    fwhm = 60.0

    def restored(psi_second: float) -> NDArray[np.complex128]:
        fdf = 10.0 * gaussian(phi_arr, 1.0, -90.0, fwhm=fwhm).astype(np.complex128)
        second = (
            10.0 * np.exp(2j * psi_second) * gaussian(phi_arr, 1.0, 90.0, fwhm=fwhm)
        )
        return np.asarray(fdf + second, dtype=np.complex128)

    aligned = calc_faraday_moments(restored(0.0), phi_arr, fwhm, fdf_units="per_rmsf")
    crossed = calc_faraday_moments(
        restored(np.pi / 2), phi_arr, fwhm, fdf_units="per_rmsf"
    )
    square = calc_faraday_moments(
        restored(np.pi / 4), phi_arr, fwhm, fdf_units="per_rmsf"
    )

    for other in (crossed, square):
        assert np.isclose(float(aligned.mom0), float(other.mom0), rtol=1e-3)
        assert np.isclose(float(aligned.mom2), float(other.mom2), rtol=1e-3)
    assert np.isclose(float(aligned.pi_lam_sq_0), 20.0, rtol=1e-2)
    assert float(crossed.pi_lam_sq_0) < 0.02 * float(aligned.pi_lam_sq_0)
    # a quarter turn puts them perpendicular, so they add in quadrature
    assert np.isclose(float(square.pi_lam_sq_0), 20.0 / np.sqrt(2), rtol=1e-2)


def test_moments_real_input_has_no_coherent_quantities():
    # Signed real input carries no phase, so there is no polarisation at the
    # reference wavelength to report, and nothing rectified to debias.
    phi_arr = make_phi_arr(100.0, 1.0)
    fwhm = 20.0
    signed = gaussian(phi_arr, 2.0, 0.0, fwhm=fwhm) - 0.5

    moments = calc_faraday_moments(
        signed, phi_arr, fwhm, fdf_error=0.05, fdf_units="per_rmsf"
    )

    assert np.isnan(moments.pi_lam_sq_0)
    assert np.isnan(moments.pa_lam_sq_0)
    assert np.isclose(float(moments.mom0_debias), float(moments.mom0))


def test_moments_errors_need_fdf_error():
    phi_arr = make_phi_arr(200.0, 1.0)
    fwhm = 40.0
    fdf = gaussian(phi_arr, 2.0, 10.0, fwhm=fwhm).astype(np.complex128)

    bare = calc_faraday_moments(fdf, phi_arr, fwhm, fdf_units="per_rmsf")
    for field in (
        "mom0_debias",
        "mom0_error",
        "mom1_error",
        "mom2_error",
        "pi_lam_sq_0_debias",
        "pi_lam_sq_0_error",
        "pa_lam_sq_0_error",
    ):
        assert np.isnan(getattr(bare, field)), field

    witherr = calc_faraday_moments(
        fdf, phi_arr, fwhm, fdf_error=0.02, fdf_units="per_rmsf"
    )
    for field in (
        "mom0_debias",
        "mom0_error",
        "mom1_error",
        "mom2_error",
        "pi_lam_sq_0_debias",
        "pi_lam_sq_0_error",
        "pa_lam_sq_0_error",
    ):
        assert np.isfinite(getattr(witherr, field)), field


def clean_fdf_realisation(
    rng: Generator, amplitude: float, rm_radm2: float = 40.0
) -> tuple[NDArray[np.complex128], NDArray[np.floating], float, float]:
    """Restored component plus RM-synthesis residual noise."""
    freq_arr_hz = np.linspace(0.8e9, 1.1e9, 288)
    n_chan = freq_arr_hz.size
    complex_pol_error = np.full(n_chan, 1.0 + 1.0j, dtype=np.complex128)
    params = compute_rmsynth_params(
        freq_arr_hz,
        np.zeros(n_chan, dtype=np.complex128),
        complex_pol_error,
        FDFOptions(phi_max_radm2=500.0, d_phi_radm2=2.0, weight_type="variance"),
    )
    fwhm = get_fwhm_rmsf(params.lambda_sq_arr_m2).fwhm_rmsf_radm2
    sigma = compute_theoretical_noise(
        complex_pol_error, params.weight_arr
    ).fdf_error_noise
    channel_noise = rng.normal(0, 1.0, n_chan) + 1j * rng.normal(0, 1.0, n_chan)
    residual = rmsynth_nufft(
        channel_noise,
        params.lambda_sq_arr_m2,
        params.phi_arr_radm2,
        params.weight_arr,
        params.lam_sq_0_m2,
    )
    restored = amplitude * gaussian(
        params.phi_arr_radm2, 1.0, rm_radm2, fwhm=fwhm
    ).astype(np.complex128)
    return restored + residual, params.phi_arr_radm2, float(fwhm), float(sigma)


def test_moments_errors_track_monte_carlo_scatter():
    # With a threshold the errors track the realised scatter to ~25%. Near the limit,
    # which samples clear the cut dominates, which propagation cannot see: mom1 ~1.5x.
    def ratios(amplitude: float) -> NDArray[np.floating]:
        rng = np.random.default_rng(4)
        realised = []
        reported = []
        for _ in range(120):
            fdf, phi_arr, fwhm, sigma = clean_fdf_realisation(rng, amplitude)
            moments = calc_faraday_moments(
                fdf,
                phi_arr,
                fwhm,
                fdf_error=sigma,
                threshold=5 * sigma,
                fdf_units="per_rmsf",
            )
            realised.append(
                [float(moments.mom0), float(moments.mom1), float(moments.mom2)]
            )
            reported.append(
                [
                    float(moments.mom0_error),
                    float(moments.mom1_error),
                    float(moments.mom2_error),
                ]
            )
        ratio = np.std(np.array(realised), axis=0) / np.mean(np.array(reported), axis=0)
        return np.asarray(ratio, dtype=np.float64)

    # peak SNR ~ 85
    assert np.allclose(ratios(5.0), 1.0, atol=0.25)
    # peak SNR ~ 17
    assert np.all(ratios(1.0) < 1.5)


def test_moments_errors_are_conservative_without_a_cut():
    # Noise-only amplitudes scatter by sqrt(2 - pi/2) sigma, so no cut over-reports.
    # That is the safe direction, but pin the margin.
    rng = np.random.default_rng(5)

    realised = []
    reported = []
    for _ in range(120):
        fdf, phi_arr, fwhm, sigma = clean_fdf_realisation(rng, amplitude=1.0)
        moments = calc_faraday_moments(
            fdf, phi_arr, fwhm, fdf_error=sigma, fdf_units="per_rmsf"
        )
        realised.append([float(moments.mom0), float(moments.pi_lam_sq_0)])
        reported.append([float(moments.mom0_error), float(moments.pi_lam_sq_0_error)])
    ratio = np.std(np.array(realised), axis=0) / np.mean(np.array(reported), axis=0)
    assert ((ratio > 0.4) & (ratio < 1.0)).all()


def test_moments_span_sets_the_noise_terms():
    # The noise flux and the errors scale with the Faraday depth actually
    # summed, not the grid, so a threshold that keeps fewer samples shrinks them.
    rng = np.random.default_rng(11)
    phi_arr = make_phi_arr(500.0, 2.0)
    fwhm = 60.0
    sigma = 0.05
    fdf = 2.0 * gaussian(phi_arr, 1.0, 40.0, fwhm=fwhm).astype(np.complex128)
    fdf = (
        fdf
        + rng.normal(0, sigma, phi_arr.shape)
        + 1j * rng.normal(0, sigma, phi_arr.shape)
    )

    wide = calc_faraday_moments(
        fdf, phi_arr, fwhm, fdf_error=sigma, fdf_units="per_rmsf"
    )
    narrow = calc_faraday_moments(
        fdf, phi_arr, fwhm, fdf_error=sigma, threshold=5 * sigma, fdf_units="per_rmsf"
    )

    assert float(narrow.mom0_error) < 0.5 * float(wide.mom0_error)
    assert float(narrow.mom2_error) < 0.1 * float(wide.mom2_error)
    # Over the whole grid the removed noise flux matches the closed form; the cut
    # keeps only the samples around the peak, so it scales down with them.
    areas = phi_arr.size * 2.0 / (fwhm * gaussian_integrand(1.0, fwhm=1.0))
    removed_wide = float(wide.mom0) - float(wide.mom0_debias)
    removed_narrow = float(narrow.mom0) - float(narrow.mom0_debias)
    assert np.isclose(removed_wide, np.sqrt(np.pi / 2) * sigma * areas, rtol=1e-6)
    assert removed_narrow < 0.15 * removed_wide


def test_moments_integrated_units_sum_components():
    # A CLEAN model is a list of point masses already carrying their own flux,
    # so mom0 is their sum with no RMSF area divided out.
    phi_arr = make_phi_arr(1000, 4)
    fwhm = 48.0
    model = np.zeros_like(phi_arr, dtype=np.complex128)
    for centre, flux in ((-200.0, 0.008), (300.0, 0.004)):
        model[np.argmin(np.abs(phi_arr - centre))] = flux

    moments = calc_faraday_moments(model, phi_arr, fwhm, fdf_units="integrated")

    assert np.isclose(float(moments.mom0), 0.012)


def test_moments_integrated_matches_restored_model():
    # The two units describe the same source: summing a delta model and
    # integrating that model convolved with the clean beam must agree.
    phi_arr = make_phi_arr(1000, 4)
    fwhm = 48.0
    flux = 0.012
    model = np.zeros_like(phi_arr, dtype=np.complex128)
    model[np.argmin(np.abs(phi_arr - 30.0))] = flux
    restored = restore_model(model, phi_arr, fwhm)

    from_model = calc_faraday_moments(model, phi_arr, fwhm, fdf_units="integrated")
    from_restored = calc_faraday_moments(restored, phi_arr, fwhm, fdf_units="per_rmsf")

    assert np.isclose(float(from_model.mom0), flux)
    assert np.isclose(float(from_restored.mom0), flux, rtol=1e-3)


def test_moments_per_rmsf_on_a_model_is_out_by_the_rmsf_area():
    # The bug this guards: a model read as per-RMSF amplitudes is divided by
    # the RMSF area a second time.
    phi_arr = make_phi_arr(1000, 4)
    fwhm = 48.0
    delta_phi = float(phi_arr[1] - phi_arr[0])
    model = np.zeros_like(phi_arr, dtype=np.complex128)
    model[len(phi_arr) // 2] = 0.012

    integrated = calc_faraday_moments(model, phi_arr, fwhm, fdf_units="integrated")
    per_rmsf = calc_faraday_moments(model, phi_arr, fwhm, fdf_units="per_rmsf")

    rmsf_area = fwhm * gaussian_integrand(amplitude=1.0, fwhm=1.0)
    assert np.isclose(
        float(integrated.mom0) / float(per_rmsf.mom0), rmsf_area / delta_phi
    )


def test_moments_units_leave_mom1_and_mom2_alone():
    # mom1 and mom2 are weight-normalised ratios, so the flux scale cancels.
    phi_arr = make_phi_arr(1000, 4)
    fwhm = 48.0
    fdf = gaussian(phi_arr, 2.0, 40.0, fwhm=fwhm).astype(np.complex128)

    per_rmsf = calc_faraday_moments(fdf, phi_arr, fwhm, fdf_units="per_rmsf")
    integrated = calc_faraday_moments(fdf, phi_arr, fwhm, fdf_units="integrated")

    assert np.isclose(float(per_rmsf.mom1), float(integrated.mom1))
    assert np.isclose(float(per_rmsf.mom2), float(integrated.mom2))


def test_moments_reject_unknown_units():
    phi_arr = make_phi_arr(100, 1)
    fdf = gaussian(phi_arr, 1.0, 0.0, fwhm=20.0).astype(np.complex128)
    with pytest.raises(ValueError, match="fdf_units"):
        calc_faraday_moments(fdf, phi_arr, 20.0, fdf_units="jy/beam")  # type: ignore[arg-type]


def _abs_rmsf(
    lambda_sq_arr_m2: NDArray[np.floating],
    weight_arr: NDArray[np.floating],
    fwhm_radm2: float,
    n_samples: float,
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """|RMSF| on a double phi grid, summed directly."""
    weight_arr = weight_arr / weight_arr.sum()
    lam_sq_0_m2 = np.sum(weight_arr * lambda_sq_arr_m2)
    phi_double = make_double_phi_arr(
        make_phi_arr(20 * fwhm_radm2, fwhm_radm2 / n_samples)
    )
    kernel = np.exp(-2j * np.outer(phi_double, lambda_sq_arr_m2 - lam_sq_0_m2))
    return phi_double, np.abs(kernel @ weight_arr)


def test_fit_rmsf_is_exact_on_a_gaussian_rmsf():
    # Gaussian weights in lambda^2 give exp(-2 phi^2 s^2): sigma_phi = 1 / (2 s).
    lambda_sq = np.linspace(0.01, 0.2, 4000)
    s = 0.02
    weights = np.exp(-0.5 * ((lambda_sq - 0.1) / s) ** 2)
    expected = 2 * np.sqrt(2 * np.log(2)) / (2 * s)
    phi_double, rmsf = _abs_rmsf(lambda_sq, weights, expected, 10)
    assert np.isclose(fit_rmsf(rmsf, phi_double, expected), expected, rtol=1e-3)


@pytest.mark.parametrize("n_samples", [10, 100])
def test_fit_rmsf_matches_the_boxcar_half_max(n_samples: int):
    # A boxcar in lambda^2 gives |sinc|, which is at half max 3.791 / range apart.
    lambda_sq = np.linspace(0.01, 0.2, 4000)
    expected = 3.791 / np.ptp(lambda_sq)
    phi_double, rmsf = _abs_rmsf(
        lambda_sq, np.ones_like(lambda_sq), expected, n_samples
    )
    assert np.isclose(fit_rmsf(rmsf, phi_double, expected), expected, rtol=0.015)


def test_fit_rmsf_window_stops_at_the_main_lobe():
    # Past the first minimum the window cannot grow, so no sidelobe gets in.
    lambda_sq = np.linspace(0.01, 0.2, 4000)
    fwhm = 3.8 / np.ptp(lambda_sq)
    phi_double, rmsf = _abs_rmsf(lambda_sq, np.ones_like(lambda_sq), fwhm, 10)
    at_lobe = fit_rmsf(rmsf, phi_double, fwhm, fitting_size=2.0)
    assert fit_rmsf(rmsf, phi_double, fwhm, fitting_size=50.0) == at_lobe


def test_rmsf_fitting_size_must_be_positive():
    with pytest.raises(ValueError, match="rmsf_fitting_size"):
        FDFOptions(rmsf_fitting_size=0)


def rm_tools_sigma_add(
    norm_resid: NDArray[np.floating], n_samples: int = 1000
) -> tuple[float, float, float]:
    """RM-Tools' `RMutils/util_RM.py::calc_sigma_add` at unit noise and zero
    mean, loop and all: median, 15.72nd and 84.27th percentiles."""
    y = norm_resid
    y_range = np.nanmax(y + 1.0) - np.nanmin(y - 1.0)
    grid = np.linspace(y_range / n_samples, y_range, n_samples)
    ln_sigma_sum = np.zeros_like(grid)
    chi_sq = np.zeros_like(grid)
    for i, sigma_add in enumerate(grid):
        var_total = np.ones_like(y) + sigma_add**2
        ln_sigma_sum[i] = np.nansum(np.log(np.sqrt(var_total)))
        chi_sq[i] = np.nansum(y**2 / var_total)
    ln_prob = -np.log(grid) - y.size * np.log(2 * np.pi) / 2 - ln_sigma_sum - chi_sq / 2
    prob = np.exp(ln_prob - np.nanmax(ln_prob))
    cdf = np.cumsum(prob) / np.nansum(prob)
    return (
        float(np.interp(0.5, cdf, grid)),
        float(np.interp(0.1572, cdf, grid)),
        float(np.interp(0.8427, cdf, grid)),
    )


def test_sigma_add_matches_rm_tools() -> None:
    rng = np.random.default_rng(11)
    norm_resid = rng.normal(size=(6, 288)) * rng.uniform(0.8, 3.0, size=(6, 1))
    result = calculate_sigma_add(norm_resid)
    for row, resid in enumerate(norm_resid):
        median, minus, plus = rm_tools_sigma_add(resid)
        assert result.sigma_add[row] == pytest.approx(median, rel=1e-10)
        assert result.sigma_add_minus[row] == pytest.approx(minus, rel=1e-10)
        assert result.sigma_add_plus[row] == pytest.approx(plus, rel=1e-10)


def test_flagged_channels_are_left_out_of_sigma_add() -> None:
    """A NaN channel is no data, as if it had never been observed."""
    rng = np.random.default_rng(12)
    norm_resid = rng.normal(size=288) * 1.5
    flagged = norm_resid.copy()
    flagged[:40] = np.nan
    np.testing.assert_allclose(
        calculate_sigma_add(flagged).sigma_add,
        calculate_sigma_add(norm_resid[40:]).sigma_add,
        rtol=1e-12,
    )


def test_cdf_percentile_matches_interp() -> None:
    rng = np.random.default_rng(13)
    values = np.sort(rng.uniform(0, 5, size=(4, 50)), axis=-1)
    cdf = np.cumsum(rng.uniform(size=(4, 50)), axis=-1)
    cdf /= cdf[:, -1:]
    for q in (0.0, 1.0, 15.72, 50.0, 84.27, 100.0):
        expected = [np.interp(q / 100, c, v) for c, v in zip(cdf, values, strict=True)]
        np.testing.assert_allclose(cdf_percentile(values, cdf, q), expected)


def thin_spectra(
    excess: float, n_spec: int = 8, seed: int = 14
) -> tuple[NDArray[np.floating], NDArray[np.complex128], NDArray[np.complex128]]:
    """Faraday-thin spectra at unit Q/U error, plus `excess` sigma of extra scatter."""
    rng = np.random.default_rng(seed)
    freq_arr_hz = np.linspace(800e6, 1088e6, 288)
    model = faraday_simple_spectrum(freq_to_lambda2(freq_arr_hz), 20.0, 30.0, 50.0)
    scale = np.sqrt(1.0 + excess**2)
    noise = rng.normal(size=(n_spec, 288)) + 1j * rng.normal(size=(n_spec, 288))
    error = np.full(288, 1.0 + 1.0j)
    return freq_arr_hz, model + scale * noise, error


def test_batched_sigma_add_matches_one_at_a_time() -> None:
    freq_arr_hz, data, error = thin_spectra(excess=0.5)
    batch = measure_qu_complexity(freq_arr_hz, data, error, 20.0, 30.0, 50.0)
    for row, spectrum in enumerate(data):
        one = measure_qu_complexity(freq_arr_hz, spectrum, error, 20.0, 30.0, 50.0)
        for field in ("sigma_add_q", "sigma_add_u", "sigma_add_p"):
            assert getattr(batch, field).sigma_add[row] == pytest.approx(
                float(getattr(one, field).sigma_add), rel=1e-12
            )


def test_joint_sigma_add_recovers_the_injected_scatter() -> None:
    """q and u share one likelihood (Van Eck et al. 2026, sec. 3.6.1): two sigma
    of excess reads as two, where combining q and u in quadrature reads 2.8."""
    freq_arr_hz, data, error = thin_spectra(excess=2.0)
    joint = measure_qu_complexity(freq_arr_hz, data, error, 20.0, 30.0, 50.0)
    np.testing.assert_allclose(joint.sigma_add_p.sigma_add, 2.0, rtol=0.1)
    assert np.median(joint.sigma_add_p.sigma_add_minus) < 2.0
    assert np.median(joint.sigma_add_p.sigma_add_plus) > 2.0


def test_a_zero_error_gives_nan_sigma_add() -> None:
    """Q and U errors of zero leave nothing to normalise by: NaN, quietly."""
    freq_arr_hz, data, _ = thin_spectra(excess=0.0, n_spec=1)
    result = measure_qu_complexity(
        freq_arr_hz, data[0], np.full(288, 1.0 + 0.0j), 20.0, 30.0, 50.0
    )
    assert np.isfinite(result.sigma_add_q.sigma_add)
    assert np.isnan(result.sigma_add_u.sigma_add)
    assert np.isnan(result.sigma_add_p.sigma_add)
