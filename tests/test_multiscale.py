"""Tests for multiscale RM-CLEAN."""

from __future__ import annotations

import logging
from contextlib import nullcontext
from typing import Any, cast

import numpy as np
import pytest
from numpy.typing import NDArray

from rm_lite.tools_1d.rmclean import run_rmclean_from_synth
from rm_lite.tools_1d.rmsynth import run_rmsynth
from rm_lite.utils import clean
from rm_lite.utils.clean import (
    KernelType,
    MultiscaleOptions,
    RMCleanOptions,
    RMCleanResults,
    RMSynthArrays,
    _reconvolve_model,
    compute_scale_kernels,
    convolve_fdf_scale,
    default_scales,
    multiscale_clean_spectrum,
    rmclean,
)
from rm_lite.utils.logging import quiet_logs
from rm_lite.utils.simulate import (
    build_geometry,
    build_model_fdf,
    delta,
    gauss,
    simulate_fdf,
)
from rm_lite.utils.synthesis import (
    calc_faraday_moments,
    freq_to_lambda2,
    get_fwhm_rmsf,
    get_rmsf_nufft,
    make_phi_arr,
)


def coverage_grid(
    freq_lo_hz: float,
    freq_hi_hz: float,
    phi_max_radm2: float = 250.0,
    quiet: bool = True,
) -> NDArray[np.float64]:
    """Auto multiscale grid for a contiguous band, from the band's own RMSF."""
    freq = np.linspace(freq_lo_hz, freq_hi_hz, 200)
    lsq = freq_to_lambda2(freq)
    fwhm = float(get_fwhm_rmsf(lsq).fwhm_rmsf_radm2)
    phi = make_phi_arr(phi_max_radm2=phi_max_radm2, d_phi_radm2=fwhm / 10)
    phi_max_scale = float(np.pi / lsq.min())

    with quiet_logs(logging.ERROR) if quiet else nullcontext():
        return default_scales(
            phi, fwhm, MultiscaleOptions(), phi_max_scale_radm2=phi_max_scale
        )


def burn_slab(
    lsq: NDArray[np.float64],
    frac_pol: float,
    psi0_deg: float,
    rm_radm2: float,
    delta_rm_radm2: float,
) -> NDArray[np.complexfloating]:
    """Burn slab P(lambda^2): a Faraday-thick component (top-hat in phi)."""
    return cast(
        "NDArray[np.complexfloating]",
        (
            frac_pol
            * np.exp(2j * (np.deg2rad(psi0_deg) + rm_radm2 * lsq))
            * np.sinc(delta_rm_radm2 * lsq / np.pi)
        ).astype(np.complex128),
    )


def run_synth(complex_pol: NDArray[np.complexfloating], freq_hz: NDArray[np.float64]):
    rms = 0.02
    err = np.ones_like(complex_pol) * (rms + 1j * rms)
    with quiet_logs(logging.ERROR):
        return run_rmsynth(freq_hz, complex_pol, err, n_samples=10, phi_max_radm2=250.0)


def test_default_scales_capped_to_phi_window() -> None:
    """A scale kernel wider than the phi window is meaningless, so the grid is capped."""
    fwhm = 6.0
    phi = make_phi_arr(120.0, fwhm / 10)  # window = 240 rad/m^2
    window = float(phi.max() - phi.min())
    scales = default_scales(phi, fwhm, MultiscaleOptions(), phi_max_scale_radm2=1.0e5)
    # Every scale kernel (scale * fwhm) fits inside the window.
    assert scales.max() * fwhm <= window
    # And the huge phi_max did not win over the window bound.
    assert scales.max() * fwhm <= 1.0e5 / 2


def test_multiscale_oversized_scales_do_not_diverge() -> None:
    """Oversized explicit scales stay finite: the divergence guard reverts to the best state."""
    rng = np.random.default_rng(1234)
    freq_hz = np.linspace(0.8e9, 2.2e9, 400)
    lsq = freq_to_lambda2(freq_hz)
    model = burn_slab(lsq, 0.5, 20, 30, 12.0)
    noisy = (
        model
        + rng.normal(0, 0.02, freq_hz.size)
        + 1j * rng.normal(0, 0.02, freq_hz.size)
    ).astype(np.complex128)
    synth = run_synth(noisy, freq_hz)
    phi = synth.fdf_arrs["phi_arr_radm2"].to_numpy().astype(float)
    fwhm = float(synth.fdf_parameters["fwhm_rmsf_radm2"][0])
    phi2 = synth.rmsf_arrs["phi2_arr_radm2"].to_numpy().astype(float)
    dirty = synth.fdf_arrs["fdf_dirty_complex_arr"].to_numpy().astype(complex)
    rmsf = synth.rmsf_arrs["rmsf_complex_arr"].to_numpy().astype(complex)
    noise = float(synth.fdf_parameters["fdf_error_noise"][0])

    window = float(phi.max() - phi.min())
    # Scales up to ~10x the phi window: without the guard these over-subtract and
    # grow spurious features outside the source region.
    oversized = np.array([0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]) * window / fwhm / 4
    oversized[0] = 0.0
    with quiet_logs(logging.ERROR):
        result = rmclean(
            RMSynthArrays(
                dirty_fdf_arr=dirty,
                phi_arr_radm2=phi,
                rmsf_arr=rmsf,
                phi_double_arr_radm2=phi2,
                fwhm_rmsf_arr=np.array(fwhm),
            ),
            RMCleanOptions(mask=8 * noise, threshold=3 * noise, fdf_noise=noise),
            multiscale_options=MultiscaleOptions(
                scales=oversized,
                max_iter_sub_minor=2000,
            ),
        )
    clean_peak = float(np.nanmax(np.abs(result.clean_fdf_arr)))
    dirty_peak = float(np.nanmax(np.abs(dirty)))
    assert np.all(np.isfinite(result.clean_fdf_arr))
    # Guard keeps the clean FDF from exceeding the dirty peak by a large factor.
    assert clean_peak < 2 * dirty_peak


def test_multiscale_stall_terminates() -> None:
    """The stall guard stops once the residual peak stops improving."""
    rng = np.random.default_rng(1234)
    freq_hz = np.linspace(0.8e9, 2.2e9, 400)
    lsq = freq_to_lambda2(freq_hz)
    model = burn_slab(lsq, 0.5, 30, 20, 8.0)
    noisy = (
        model
        + rng.normal(0, 0.02, freq_hz.size)
        + 1j * rng.normal(0, 0.02, freq_hz.size)
    ).astype(np.complex128)
    synth = run_synth(noisy, freq_hz)
    phi = synth.fdf_arrs["phi_arr_radm2"].to_numpy().astype(float)
    fwhm = float(synth.fdf_parameters["fwhm_rmsf_radm2"][0])
    phi2 = synth.rmsf_arrs["phi2_arr_radm2"].to_numpy().astype(float)
    dirty = synth.fdf_arrs["fdf_dirty_complex_arr"].to_numpy().astype(complex)
    rmsf = synth.rmsf_arrs["rmsf_complex_arr"].to_numpy().astype(complex)
    noise = float(synth.fdf_parameters["fdf_error_noise"][0])

    max_iter = 300
    with quiet_logs(logging.ERROR):
        result = rmclean(
            RMSynthArrays(
                dirty_fdf_arr=dirty,
                phi_arr_radm2=phi,
                rmsf_arr=rmsf,
                phi_double_arr_radm2=phi2,
                fwhm_rmsf_arr=np.array(fwhm),
            ),
            RMCleanOptions(
                mask=8 * noise,
                # unreachable threshold: forces a stall, not convergence
                threshold=1e-4 * noise,
                max_iter=max_iter,
                fdf_noise=noise,
            ),
            multiscale_options=MultiscaleOptions(max_iter_sub_minor=2000),
        )
    n_iter = int(np.ravel(result.clean_iter_arr)[0])
    assert 0 < n_iter < max_iter  # stalled early, did not grind to the cap
    assert np.all(np.isfinite(result.clean_fdf_arr))


def test_iteration_counts_reported_fairly() -> None:
    """The 1D tool reports both `n_iter` and `n_sub_minor_iter`."""
    rng = np.random.default_rng(1234)
    freq_hz = np.linspace(0.8e9, 2.2e9, 400)
    lsq = freq_to_lambda2(freq_hz)
    model = burn_slab(lsq, 0.5, 20, 30, 12.0)
    noisy = (
        model
        + rng.normal(0, 0.02, freq_hz.size)
        + 1j * rng.normal(0, 0.02, freq_hz.size)
    ).astype(np.complex128)
    synth = run_synth(noisy, freq_hz)
    with quiet_logs(logging.ERROR):
        single = run_rmclean_from_synth(synth, auto_mask=8, auto_threshold=1)
        multi = run_rmclean_from_synth(
            synth, auto_mask=8, auto_threshold=1, multiscale=True
        )

    single_n = int(single.clean_parameters["n_iter"][0])
    single_sub = int(single.clean_parameters["n_sub_minor_iter"][0])
    multi_n = int(multi.clean_parameters["n_iter"][0])
    multi_sub = int(multi.clean_parameters["n_sub_minor_iter"][0])
    assert single_sub == single_n
    assert multi_sub >= multi_n


def test_multiscale_options_validation() -> None:
    with pytest.raises(ValueError, match="sub_minor_fraction"):
        MultiscaleOptions(sub_minor_fraction=1.5)
    with pytest.raises(ValueError, match="max_iter_sub_minor"):
        MultiscaleOptions(max_iter_sub_minor=0)
    with pytest.raises(ValueError, match="hybrid_width_factor"):
        MultiscaleOptions(hybrid_width_factor=0.0)
    with pytest.raises(ValueError, match="hybrid_score_factor"):
        MultiscaleOptions(hybrid_score_factor=-1.0)
    with pytest.raises(ValueError, match="hybrid_engage_factor"):
        MultiscaleOptions(hybrid_engage_factor=-1.0)


def test_coupling_identity() -> None:
    """A pure scale-s component is recovered exactly (amplitude and footprint)."""
    freq_hz = np.linspace(0.8e9, 2.2e9, 300)
    lsq = freq_to_lambda2(freq_hz)
    weight = np.ones_like(freq_hz)
    lam0 = float(np.sum(weight * lsq) / np.sum(weight))
    fwhm = float(get_fwhm_rmsf(lsq).fwhm_rmsf_radm2)
    phi = make_phi_arr(250.0, fwhm / 10)
    rmsf_res = get_rmsf_nufft(lsq, phi, weight, lam0)
    rmsf = rmsf_res.rmsf_cube.astype(complex)
    phi2 = rmsf_res.phi_double_arr_radm2

    scales = np.array([0.0, 2.0, 4.0])
    kernels = compute_scale_kernels(scales, rmsf, fwhm, phi2, "tapered_quad")
    si = 2
    peak_response = kernels.peak_response[si]

    # Unit scale-si component -> its dirty footprint.
    deltas = np.zeros(phi.size, dtype=complex)
    deltas[phi.size // 2] = 1.0
    dirty = _reconvolve_model(deltas, kernels.rmsf_conv_scale[si], phi, phi2)
    r_s = np.asarray(
        convolve_fdf_scale(scales[si], fwhm, dirty, phi2, "tapered_quad"), complex
    )
    peak = int(np.argmax(np.abs(r_s)))
    # Recovered amplitude R_s_peak / peak_response == 1 for a unit component.
    assert np.isclose(np.abs(r_s[peak]) / peak_response, 1.0, atol=1e-3)
    # Subtracting the recovered footprint zeroes the residual.
    d2 = np.zeros(phi.size, dtype=complex)
    d2[peak] = r_s[peak] / peak_response
    resid = dirty - _reconvolve_model(d2, kernels.rmsf_conv_scale[si], phi, phi2)
    assert np.nanmax(np.abs(resid)) < 1e-6


def test_multiscale_recovers_thick_flux() -> None:
    """Multiscale recovers a thin+thick source; converges without diverging."""
    rng = np.random.default_rng(1234)
    freq_hz = np.linspace(0.8e9, 2.2e9, 400)
    lsq = freq_to_lambda2(freq_hz)
    model = burn_slab(lsq, 0.4, 10, -40, 0.0) + burn_slab(lsq, 0.5, 50, 30, 15.0)
    noisy = (
        model
        + rng.normal(0, 0.02, freq_hz.size)
        + 1j * rng.normal(0, 0.02, freq_hz.size)
    ).astype(np.complex128)
    synth = run_synth(noisy, freq_hz)

    params = synth.fdf_parameters
    noise = float(params["fdf_error_noise"][0])
    fwhm = float(params["fwhm_rmsf_radm2"][0])
    phi = synth.fdf_arrs["phi_arr_radm2"].to_numpy().astype(float)
    phi2 = synth.rmsf_arrs["phi2_arr_radm2"].to_numpy().astype(float)
    dirty = synth.fdf_arrs["fdf_dirty_complex_arr"].to_numpy().astype(complex)
    rmsf = synth.rmsf_arrs["rmsf_complex_arr"].to_numpy().astype(complex)

    with quiet_logs(logging.ERROR):
        result = rmclean(
            RMSynthArrays(
                dirty_fdf_arr=dirty,
                phi_arr_radm2=phi,
                rmsf_arr=rmsf,
                phi_double_arr_radm2=phi2,
                fwhm_rmsf_arr=np.array(fwhm),
            ),
            RMCleanOptions(mask=8 * noise, threshold=1 * noise, fdf_noise=noise),
            multiscale_options=MultiscaleOptions(max_iter_sub_minor=2000),
        )
    mom0 = calc_faraday_moments(
        np.abs(result.clean_fdf_arr), phi, fwhm, fdf_units="per_rmsf"
    ).mom0
    true_flux = 0.9
    # Recovers most of the true integrated flux, no runaway divergence.
    assert 0.75 * true_flux < mom0 < 1.3 * true_flux
    assert np.all(np.isfinite(result.clean_fdf_arr))
    assert int(np.ravel(result.clean_iter_arr)[0]) < 1000


def test_multiscale_thin_matches_single_scale() -> None:
    """On a Faraday-thin source multiscale agrees with single-scale RM-CLEAN."""
    rng = np.random.default_rng(1234)
    freq_hz = np.linspace(0.8e9, 2.2e9, 400)
    lsq = freq_to_lambda2(freq_hz)
    model = burn_slab(lsq, 0.6, 30, 45, 0.0)
    noisy = (
        model
        + rng.normal(0, 0.02, freq_hz.size)
        + 1j * rng.normal(0, 0.02, freq_hz.size)
    ).astype(np.complex128)
    synth = run_synth(noisy, freq_hz)
    phi = synth.fdf_arrs["phi_arr_radm2"].to_numpy().astype(float)
    fwhm = float(synth.fdf_parameters["fwhm_rmsf_radm2"][0])

    with quiet_logs(logging.ERROR):
        single = run_rmclean_from_synth(synth, auto_mask=8, auto_threshold=1)
        multi = run_rmclean_from_synth(
            synth, auto_mask=8, auto_threshold=1, multiscale=True
        )

    single_fdf = single.fdf_arrs["fdf_clean_complex_arr"].to_numpy().astype(complex)
    multi_fdf = multi.fdf_arrs["fdf_clean_complex_arr"].to_numpy().astype(complex)
    # Peak Faraday depth agrees within one channel.
    assert (
        abs(phi[np.argmax(np.abs(single_fdf))] - phi[np.argmax(np.abs(multi_fdf))])
        <= abs(phi[1] - phi[0]) + 1e-6
    )
    m0_single = calc_faraday_moments(
        np.abs(single_fdf), phi, fwhm, fdf_units="per_rmsf"
    ).mom0
    m0_multi = calc_faraday_moments(
        np.abs(multi_fdf), phi, fwhm, fdf_units="per_rmsf"
    ).mom0
    assert np.isclose(m0_single, m0_multi, rtol=0.3)


# Survey bands and their auto-grid outcome, checked against the synthesis utils.


@pytest.mark.parametrize(
    ("lo", "hi"),
    [
        pytest.param(744e6, 1032e6, id="racs_low"),
        pytest.param(800e6, 1088e6, id="possum_b1"),
        pytest.param(886e6, 1682e6, id="meerkat_l"),
        pytest.param(120e6, 168e6, id="lofar"),
    ],
)
def test_default_scales_degenerate_on_narrowband(lo: float, hi: float) -> None:
    """Narrowband RMSF is so wide no extended scale fits the recoverable range."""
    assert coverage_grid(lo, hi).tolist() == [0.0]


def test_default_scales_extend_on_racs_all() -> None:
    """Just enough fractional bandwidth for extended scales."""
    scales = coverage_grid(744e6, 1800e6)
    assert len(scales) > 1
    assert scales[0] == 0.0
    # Fine grid anchors at 3 (make_fine_scales).
    assert scales[1] == 3.0


def test_default_scales_extend_on_gmims_wide() -> None:
    """A wide band gives the delta plus at least three extended scales."""
    scales = coverage_grid(300e6, 1800e6)
    assert scales[0] == 0.0
    extended = scales[1:]
    assert len(extended) >= 3
    # Fine grid anchors at 3, then doubles geometrically from 6.
    assert extended[0] == 3.0
    assert np.allclose(extended[1:], 6.0 * 2.0 ** np.arange(len(extended) - 1))


def test_default_scales_degeneration_warning(caplog: pytest.LogCaptureFixture) -> None:
    """The degenerate grid warns loudly; a wideband grid does not."""
    with caplog.at_level(logging.WARNING, logger="rm-lite"):
        degenerate = coverage_grid(744e6, 1032e6, quiet=False)  # racs_low
    assert degenerate.tolist() == [0.0]
    assert "degenerated to [0.0]" in caplog.text
    assert "multiscale_scales" in caplog.text  # names the escape hatch

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="rm-lite"):
        wideband = coverage_grid(300e6, 1800e6, quiet=False)  # gmims
    assert len(wideband) > 1
    assert "degenerated" not in caplog.text


def test_multiscale_wideband_preserves_point_flux() -> None:
    """On a wideband band, multiscale on a thin source keeps single-scale flux."""
    rng = np.random.default_rng(20240717)
    freq_hz = np.linspace(744e6, 1800e6, 400)  # racs_all
    lsq = freq_to_lambda2(freq_hz)
    model = burn_slab(lsq, 0.6, 30, 45, 0.0)  # Faraday-thin point source
    noisy = (
        model
        + rng.normal(0, 0.02, freq_hz.size)
        + 1j * rng.normal(0, 0.02, freq_hz.size)
    ).astype(np.complex128)
    synth = run_synth(noisy, freq_hz)
    phi = synth.fdf_arrs["phi_arr_radm2"].to_numpy().astype(float)
    fwhm = float(synth.fdf_parameters["fwhm_rmsf_radm2"][0])
    phi2 = synth.rmsf_arrs["phi2_arr_radm2"].to_numpy().astype(float)
    dirty = synth.fdf_arrs["fdf_dirty_complex_arr"].to_numpy().astype(complex)
    rmsf = synth.rmsf_arrs["rmsf_complex_arr"].to_numpy().astype(complex)
    noise = float(synth.fdf_parameters["fdf_error_noise"][0])
    phi_max_scale = float(np.pi / lsq.min())

    arrays = RMSynthArrays(
        dirty_fdf_arr=dirty,
        phi_arr_radm2=phi,
        rmsf_arr=rmsf,
        phi_double_arr_radm2=phi2,
        fwhm_rmsf_arr=np.array(fwhm),
    )
    clean_options = RMCleanOptions(mask=8 * noise, threshold=1 * noise, fdf_noise=noise)
    with quiet_logs(logging.ERROR):
        single = rmclean(arrays, clean_options)
        multi = rmclean(
            arrays,
            clean_options,
            multiscale_options=MultiscaleOptions(max_iter_sub_minor=2000),
            phi_max_scale_radm2=phi_max_scale,
        )
    m0_single = calc_faraday_moments(
        np.abs(single.clean_fdf_arr), phi, fwhm, fdf_units="per_rmsf"
    ).mom0
    m0_multi = calc_faraday_moments(
        np.abs(multi.clean_fdf_arr), phi, fwhm, fdf_units="per_rmsf"
    ).mom0
    # Point flux preserved: the thin source stays on scale 0. rtol 0.2 covers
    # noise realisation while still catching flux being destroyed or doubled.
    assert np.isclose(m0_single, m0_multi, rtol=0.2)
    assert np.all(np.isfinite(multi.clean_fdf_arr))


def test_multiscale_wideband_does_not_diverge() -> None:
    """The deep gmims grid stays finite and bounded by the dirty peak."""
    rng = np.random.default_rng(20240718)
    freq_hz = np.linspace(300e6, 1800e6, 400)  # gmims
    lsq = freq_to_lambda2(freq_hz)
    model = burn_slab(lsq, 0.5, 20, 30, 12.0)  # thick source engages extended scales
    noisy = (
        model
        + rng.normal(0, 0.02, freq_hz.size)
        + 1j * rng.normal(0, 0.02, freq_hz.size)
    ).astype(np.complex128)
    synth = run_synth(noisy, freq_hz)
    phi = synth.fdf_arrs["phi_arr_radm2"].to_numpy().astype(float)
    fwhm = float(synth.fdf_parameters["fwhm_rmsf_radm2"][0])
    phi2 = synth.rmsf_arrs["phi2_arr_radm2"].to_numpy().astype(float)
    dirty = synth.fdf_arrs["fdf_dirty_complex_arr"].to_numpy().astype(complex)
    rmsf = synth.rmsf_arrs["rmsf_complex_arr"].to_numpy().astype(complex)
    noise = float(synth.fdf_parameters["fdf_error_noise"][0])
    phi_max_scale = float(np.pi / lsq.min())

    with quiet_logs(logging.ERROR):
        multi = rmclean(
            RMSynthArrays(
                dirty_fdf_arr=dirty,
                phi_arr_radm2=phi,
                rmsf_arr=rmsf,
                phi_double_arr_radm2=phi2,
                fwhm_rmsf_arr=np.array(fwhm),
            ),
            RMCleanOptions(mask=8 * noise, threshold=1 * noise, fdf_noise=noise),
            multiscale_options=MultiscaleOptions(max_iter_sub_minor=2000),
            phi_max_scale_radm2=phi_max_scale,
        )
    clean_peak = float(np.nanmax(np.abs(multi.clean_fdf_arr)))
    dirty_peak = float(np.nanmax(np.abs(dirty)))
    assert np.all(np.isfinite(multi.clean_fdf_arr))
    # Bounded by the dirty peak (factor 2 leaves headroom for reconvolution).
    assert clean_peak < 2 * dirty_peak


def clean_single_and_hybrid(
    sim_dirty: NDArray[np.complexfloating],
    rmsf: NDArray[np.complexfloating],
    phi: NDArray[np.float64],
    phi_double: NDArray[np.float64],
    fwhm: float,
    noise: float,
    phi_max_scale: float,
) -> tuple[RMCleanResults, RMCleanResults]:
    """Single-scale and hybrid-multiscale cleans at matched depth."""
    arrays = RMSynthArrays(
        dirty_fdf_arr=sim_dirty,
        phi_arr_radm2=phi,
        rmsf_arr=rmsf,
        phi_double_arr_radm2=phi_double,
        fwhm_rmsf_arr=np.array([fwhm]),
    )
    clean_options = RMCleanOptions(
        mask=5.0 * noise, threshold=3.0 * noise, fdf_noise=noise
    )
    with quiet_logs(logging.ERROR):
        single = rmclean(arrays, clean_options)
        multi = rmclean(
            arrays,
            clean_options,
            multiscale_options=MultiscaleOptions(),
            phi_max_scale_radm2=phi_max_scale,
        )
    return single, multi


def model_shape_err(
    model: NDArray[np.complexfloating], truth: NDArray[np.complexfloating]
) -> float:
    """Scale-free rms of |model| against best-fit-amplitude |truth|."""
    a = np.abs(model)
    t = np.abs(truth)
    amp = float((a * t).sum() / (t * t).sum())
    return float(np.sqrt(np.mean((a - amp * t) ** 2)) / (amp * t.max()))


def test_hybrid_model_quality_wideband() -> None:
    """On a wide band, hybrid beats single-scale's spike comb on a thick Gaussian."""
    freqs = np.linspace(300e6, 1800e6, 300)
    geom = build_geometry(freqs)
    spec = gauss(1.5, amp=1.0)
    truth = build_model_fdf(spec, geom.phi_arr_radm2, geom.fwhm)
    pms = float(np.pi / np.nanmin(geom.lambda_sq_arr_m2))
    ratios = []
    for i in range(4):
        rng = np.random.default_rng(800000 + i)
        sim = simulate_fdf(spec, freqs, rng=rng, signal_to_noise=24.0, geometry=geom)
        single, multi = clean_single_and_hybrid(
            sim.dirty_fdf,
            sim.rmsf_arr,
            geom.phi_arr_radm2,
            geom.phi_double_arr_radm2,
            geom.fwhm,
            sim.fdf_noise,
            pms,
        )
        err_single = model_shape_err(np.asarray(single.model_fdf_arr).ravel(), truth)
        err_multi = model_shape_err(np.asarray(multi.model_fdf_arr).ravel(), truth)
        ratios.append(err_multi / err_single)
    assert float(np.median(ratios)) <= 0.7


def test_hybrid_delta_steps_parity() -> None:
    """On a bright offset delta, hybrid does single-scale work, on the delta scale."""
    freqs = np.linspace(300e6, 1800e6, 300)
    geom = build_geometry(freqs)
    spec = delta(center_fwhm=3.3, amp=1.0)
    pms = float(np.pi / np.nanmin(geom.lambda_sq_arr_m2))
    for i in range(4):
        rng = np.random.default_rng(810000 + i)
        sim = simulate_fdf(spec, freqs, rng=rng, signal_to_noise=24.0, geometry=geom)
        single, multi = clean_single_and_hybrid(
            sim.dirty_fdf,
            sim.rmsf_arr,
            geom.phi_arr_radm2,
            geom.phi_double_arr_radm2,
            geom.fwhm,
            sim.fdf_noise,
            pms,
        )
        steps_single = int(np.ravel(single.sub_minor_iter_arr)[0])
        steps_multi = int(np.ravel(multi.sub_minor_iter_arr)[0])
        assert abs(steps_multi - steps_single) <= 1
        m0_single = calc_faraday_moments(
            np.abs(single.clean_fdf_arr),
            geom.phi_arr_radm2,
            geom.fwhm,
            fdf_units="per_rmsf",
        ).mom0
        m0_multi = calc_faraday_moments(
            np.abs(multi.clean_fdf_arr),
            geom.phi_arr_radm2,
            geom.fwhm,
            fdf_units="per_rmsf",
        ).mom0
        # Sub-percent, not bit-identical: the adaptive clean restores the delta a hair
        # differently. Still catches flux being destroyed or doubled.
        assert np.isclose(m0_single, m0_multi, rtol=0.02)


def test_explicit_scales_sorted_and_require_delta() -> None:
    # Unsorted input is normalised to ascending order (selectors index scales[0]
    # as the delta scale and assume ascending).
    opts = MultiscaleOptions(scales=np.array([8.0, 0.0, 3.0]))
    assert opts.scales is not None
    np.testing.assert_array_equal(opts.scales, [0.0, 3.0, 8.0])

    # Missing the delta (0) scale is rejected.
    with pytest.raises(ValueError, match="must include 0"):
        MultiscaleOptions(scales=np.array([3.0, 8.0]))

    # Empty is still rejected.
    with pytest.raises(ValueError, match="non-empty"):
        MultiscaleOptions(scales=np.array([]))


def test_multiscale_options_reject_unknown_kernel():
    # Used to be accepted and then fall back to gaussian, so a typo quietly
    # changed the deconvolution kernel.
    with pytest.raises(ValueError, match="kernel"):
        MultiscaleOptions(kernel="bogus")  # type: ignore[arg-type]


def test_multiscale_options_reject_unknown_selection():
    # Used to be accepted and then fall back to snr, which the default hybrid
    # selector exists precisely to avoid.
    with pytest.raises(ValueError, match="selection"):
        MultiscaleOptions(selection="bogus")  # type: ignore[arg-type]


def multiscale_block(
    fdf_noise: bool, rmsf_scale: NDArray[np.float64] | None = None
) -> tuple[RMSynthArrays, RMCleanOptions]:
    """A 2 x 2 block of Faraday-thick sources, RMSF shared or scaled per pixel"""
    rng = np.random.default_rng(7)
    freq_hz = np.linspace(0.8e9, 2.2e9, 400)
    lsq = freq_to_lambda2(freq_hz)
    synths = [
        run_synth(
            (
                burn_slab(lsq, 0.5, 20, rm_radm2, 12.0)
                + rng.normal(0, 0.02, freq_hz.size)
                + 1j * rng.normal(0, 0.02, freq_hz.size)
            ).astype(np.complex128),
            freq_hz,
        )
        for rm_radm2 in (-30.0, 0.0, 30.0, 60.0)
    ]
    dirty = np.stack(
        [
            s.fdf_arrs["fdf_dirty_complex_arr"].to_numpy().astype(complex)
            for s in synths
        ],
        axis=1,
    ).reshape(-1, 2, 2)
    synth = synths[0]
    rmsf = synth.rmsf_arrs["rmsf_complex_arr"].to_numpy().astype(complex)
    rmsf_arr = np.broadcast_to(rmsf[:, None, None], (rmsf.size, 2, 2))
    if rmsf_scale is not None:
        rmsf_arr = rmsf_arr * rmsf_scale
    noise = float(synth.fdf_parameters["fdf_error_noise"][0])
    arrays = RMSynthArrays(
        dirty_fdf_arr=dirty,
        phi_arr_radm2=synth.fdf_arrs["phi_arr_radm2"].to_numpy().astype(float),
        rmsf_arr=rmsf_arr,
        phi_double_arr_radm2=synth.rmsf_arrs["phi2_arr_radm2"].to_numpy().astype(float),
        fwhm_rmsf_arr=np.array(float(synth.fdf_parameters["fwhm_rmsf_radm2"][0])),
    )
    options = RMCleanOptions(
        mask=8 * noise, threshold=3 * noise, fdf_noise=noise if fdf_noise else None
    )
    return arrays, options


def count_kernel_builds(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count `compute_scale_kernels` calls, in a list that grows by one each"""
    calls: list[int] = []
    build = clean.compute_scale_kernels

    def counted(*args: Any, **kwargs: Any) -> clean.ScaleKernels:
        calls.append(1)
        return build(*args, **kwargs)

    monkeypatch.setattr(clean, "compute_scale_kernels", counted)
    return calls


@pytest.mark.parametrize("kernel", ["tapered_quad", "gaussian"])
@pytest.mark.parametrize("fdf_noise", [True, False])
def test_shared_rmsf_kernels_clean_as_per_pixel_kernels(
    fdf_noise: bool, kernel: KernelType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A shared RMSF's scale kernels, computed once per block, clean each pixel
    as kernels computed for that pixel do"""
    arrays, options = multiscale_block(fdf_noise)
    calls = count_kernel_builds(monkeypatch)
    results = []
    for rmsf_arr in (arrays.rmsf_arr, arrays.rmsf_arr.copy()):
        calls.clear()
        with quiet_logs(logging.ERROR):
            results.append(
                rmclean(
                    arrays._replace(rmsf_arr=rmsf_arr),
                    options,
                    MultiscaleOptions(kernel=kernel),
                )
            )
        # Once for the block, or once for each of its 4 pixels
        assert len(calls) == (1 if rmsf_arr is arrays.rmsf_arr else 4)
    assert (results[0].clean_iter_arr > 0).all()
    for got, expected in zip(results[0], results[1], strict=True):
        np.testing.assert_array_equal(got, expected)


def test_per_pixel_rmsfs_get_their_own_kernels() -> None:
    """With an RMSF per pixel, each pixel cleans as it does on its own"""
    scale = 1 + 0.05 * np.arange(4, dtype=np.float64).reshape(2, 2)
    arrays, options = multiscale_block(True, scale)
    with quiet_logs(logging.ERROR):
        block = rmclean(arrays, options, MultiscaleOptions())
        for y, x in np.ndindex(2, 2):
            pixel = rmclean(
                arrays._replace(
                    dirty_fdf_arr=arrays.dirty_fdf_arr[:, y : y + 1, x : x + 1],
                    rmsf_arr=arrays.rmsf_arr[:, y : y + 1, x : x + 1],
                ),
                options,
                MultiscaleOptions(),
            )
            for got, expected in zip(block, pixel, strict=True):
                np.testing.assert_array_equal(got[..., y, x], expected[..., 0, 0])


@pytest.mark.parametrize("rmsf_value", [None, np.nan])
def test_blank_block_builds_no_kernels(
    rmsf_value: float | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A blank block with a shared RMSF, finite or all NaN, cleans nothing and
    builds no scale kernels"""
    arrays, options = multiscale_block(True)
    arrays = arrays._replace(dirty_fdf_arr=np.full_like(arrays.dirty_fdf_arr, np.nan))
    if rmsf_value is not None:
        arrays = arrays._replace(
            rmsf_arr=np.broadcast_to(
                np.full(arrays.rmsf_arr.shape[:1], rmsf_value, dtype=complex)[
                    :, None, None
                ],
                arrays.rmsf_arr.shape,
            )
        )
    calls = count_kernel_builds(monkeypatch)
    with quiet_logs(logging.ERROR):
        results = rmclean(arrays, options, MultiscaleOptions())
    assert not calls
    assert (results.clean_iter_arr == 0).all()


def test_multiscale_rejects_kernels_for_other_scales() -> None:
    """Kernels computed for other scales are refused"""
    arrays, options = multiscale_block(True)
    rmsf = arrays.rmsf_arr[:, 0, 0]
    fwhm = float(arrays.fwhm_rmsf_arr)
    kernels = compute_scale_kernels(
        np.array([0.0, 1.0]), rmsf, fwhm, arrays.phi_double_arr_radm2, "tapered_quad"
    )
    with pytest.raises(ValueError, match="are for scales"):
        multiscale_clean_spectrum(
            arrays.dirty_fdf_arr[:, 0, 0],
            arrays.phi_arr_radm2,
            arrays.phi_double_arr_radm2,
            rmsf,
            fwhm,
            np.array([0.0, 2.0]),
            options,
            MultiscaleOptions(),
            kernels,
        )
