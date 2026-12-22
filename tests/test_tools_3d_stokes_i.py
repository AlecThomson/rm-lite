"""Tests for optional Stokes I fractional-polarization correction in 3D RM-synthesis."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, cast

import dask
import dask.array as da
import numpy as np
import pytest
from numpy.typing import NDArray
from rm_lite.tools_1d.rmclean import run_rmclean_from_synth
from rm_lite.tools_1d.rmsynth import run_rmsynth
from rm_lite.tools_3d.rmclean import (
    run_rmclean_from_synth as run_rmclean_from_synth_3d,
)
from rm_lite.tools_3d.rmsynth import RMSynth3DResults, rmsynth_3d
from rm_lite.utils.fitting import (
    ModelErrorType,
    StokesIFitOptions,
    best_aic_func,
    coefficient_errors,
    coefficient_names,
    fit_stokes_i_model,
    flat_model_value,
    model_is_usable,
    model_noise_floor,
    pad_coefficients,
    polynomial,
    power_law,
    stokes_i_snr,
)
from rm_lite.utils.noise import estimate_single_stokes_channel_noise
from rm_lite.utils.synthesis import calc_faraday_peaks, freq_to_lambda2
from scipy import optimize


def require(arr: da.Array | None) -> da.Array:
    """Assert an optional result field is populated, for the type checker."""
    assert arr is not None
    return arr


if TYPE_CHECKING:
    from collections.abc import Callable


def raise_curve_fit(*_args: Any, **_kwargs: Any) -> None:
    """A curve_fit that always fails, for the fallback paths."""
    msg = "curve_fit forced to fail"
    raise RuntimeError(msg)


D_PHI_RADM2 = 1.0


class StokesICube(NamedTuple):
    freq_arr_hz: NDArray[np.floating]
    stokes_q: NDArray[np.floating]
    stokes_u: NDArray[np.floating]
    stokes_i: NDArray[np.floating]
    rm_map: NDArray[np.floating]


def make_stokes_i_cube(
    ny: int = 3,
    nx: int = 4,
    alpha: float = -0.8,
    frac_pol: float = 0.6,
    noise: float = 0.0,
) -> StokesICube:
    """Polarised Q/U/I cube with a per-pixel RM/PA and a power-law Stokes I."""
    rng = np.random.default_rng(2026)
    freq_arr_hz = (np.arange(744, 1032, 3) * 1e6).astype(np.float64)
    lambda_sq_arr_m2 = freq_to_lambda2(freq_arr_hz)
    ref_freq_hz = float(np.median(freq_arr_hz))

    rm_map = rng.uniform(-120, 120, size=(ny, nx))
    pa_map = rng.uniform(0, 180, size=(ny, nx))
    amp_map = rng.uniform(1.0, 3.0, size=(ny, nx))

    x = (freq_arr_hz / ref_freq_hz)[:, None, None]
    stokes_i = amp_map[None] * x**alpha

    stokes_q = np.zeros((freq_arr_hz.size, ny, nx))
    stokes_u = np.zeros_like(stokes_q)
    for j in range(ny):
        for i in range(nx):
            angle = 2 * rm_map[j, i] * lambda_sq_arr_m2 + 2 * np.deg2rad(pa_map[j, i])
            stokes_q[:, j, i] = frac_pol * np.cos(angle) * stokes_i[:, j, i]
            stokes_u[:, j, i] = frac_pol * np.sin(angle) * stokes_i[:, j, i]

    if noise:
        stokes_q += rng.normal(0, noise, stokes_q.shape)
        stokes_u += rng.normal(0, noise, stokes_u.shape)
        stokes_i += rng.normal(0, noise, stokes_i.shape)

    return StokesICube(freq_arr_hz, stokes_q, stokes_u, stokes_i, rm_map)


def half_max_fwhm(
    amp: NDArray[np.floating], phi_arr_radm2: NDArray[np.floating]
) -> float:
    a = amp / amp.max()
    peak = int(a.argmax())
    left = peak - int(np.argmax(a[peak::-1] < 0.5))
    right = peak + int(np.argmax(a[peak:] < 0.5))
    return float(phi_arr_radm2[right] - phi_arr_radm2[left])


def test_stokes_i_model_path_matches_1d_per_pixel(chunked: Callable[..., da.Array]):
    """3D fractional-then-rescaled FDF (model supplied) must match 1D per pixel."""
    cube = make_stokes_i_cube(alpha=-1.2)
    ny, nx = cube.rm_map.shape
    q_dask, u_dask = chunked(cube.stokes_q), chunked(cube.stokes_u)
    i_dask = chunked(cube.stokes_i)

    result = rmsynth_3d(
        q_dask,
        u_dask,
        cube.freq_arr_hz,
        stokes_i_model=i_dask,
        d_phi_radm2=D_PHI_RADM2,
        weight_type="uniform",
    )
    fdf_cube = result.fdf_dirty_cube.compute()

    for j in range(ny):
        for i in range(nx):
            complex_pol = cube.stokes_q[:, j, i] + 1j * cube.stokes_u[:, j, i]
            ref = run_rmsynth(
                freq_arr_hz=cube.freq_arr_hz,
                complex_pol_arr=complex_pol,
                complex_pol_error=np.ones_like(complex_pol),
                stokes_i_model_arr=cube.stokes_i[:, j, i],
                stokes_i_model_error=np.zeros(cube.freq_arr_hz.size),
                d_phi_radm2=D_PHI_RADM2,
                weight_type="uniform",
            )
            ref_fdf = ref.fdf_arrs.fdf_dirty_complex_arr
            np.testing.assert_allclose(fdf_cube[:, j, i], ref_fdf, atol=1e-8)


@pytest.mark.parametrize("fit_function", ["log", "linear"])
def test_stokes_i_fit_recovers_model_and_rm(
    fit_function: Literal["log", "linear"],
    chunked: Callable[..., da.Array],
):
    """Per-pixel fit recovers the input Stokes I cube and the correct peak RM."""
    cube = make_stokes_i_cube(alpha=-1.0, noise=0.0)
    i_err = np.full_like(cube.stokes_i, 1e-3)

    result = rmsynth_3d(
        chunked(cube.stokes_q),
        chunked(cube.stokes_u),
        cube.freq_arr_hz,
        stokes_i=chunked(cube.stokes_i),
        stokes_i_error=chunked(i_err),
        fit_function=fit_function,
        d_phi_radm2=D_PHI_RADM2,
        weight_type="uniform",
    )
    model_cube = require(result.stokes_i_model_cube).compute()
    # A degree-2 power law / polynomial fits a clean power law to <0.5%.
    np.testing.assert_allclose(model_cube, cube.stokes_i, rtol=5e-3)

    fdf_cube = result.fdf_dirty_cube.compute()
    peak_rm = result.phi_arr_radm2[np.abs(fdf_cube).argmax(0)]
    # Coarse d_phi=1 grid: recovered peak within one resolution element.
    np.testing.assert_allclose(peak_rm, cube.rm_map, atol=D_PHI_RADM2)


def single_pixel_fdf_and_rmsf_fwhm(
    alpha: float, corrected: bool
) -> tuple[float, float]:
    """FDF main-lobe and reported RMSF FWHM for a single-RM pixel of index `alpha`."""
    freq_arr_hz = (np.linspace(700, 1800, 300) * 1e6).astype(np.float64)
    lambda_sq_arr_m2 = freq_to_lambda2(freq_arr_hz)
    ref_freq_hz = float(np.median(freq_arr_hz))
    stokes_i = (freq_arr_hz / ref_freq_hz) ** alpha
    angle = 2 * 30.0 * lambda_sq_arr_m2
    q = (0.5 * np.cos(angle) * stokes_i)[:, None, None]
    u = (0.5 * np.sin(angle) * stokes_i)[:, None, None]
    i_cube = stokes_i[:, None, None]

    result = rmsynth_3d(
        da.from_array(q, chunks=(-1, 1, 1)),
        da.from_array(u, chunks=(-1, 1, 1)),
        freq_arr_hz,
        stokes_i_model=(
            da.from_array(i_cube, chunks=(-1, 1, 1)) if corrected else None
        ),
        d_phi_radm2=0.1,
        weight_type="uniform",
        phi_max_radm2=200.0,
    )
    fdf_fwhm = half_max_fwhm(
        np.abs(result.fdf_dirty_cube.compute()[:, 0, 0]), result.phi_arr_radm2
    )
    rmsf_fwhm = half_max_fwhm(np.abs(result.rmsf_arr), result.phi_double_arr_radm2)
    return fdf_fwhm, rmsf_fwhm


def test_stokes_i_correction_keeps_fdf_consistent_with_rmsf():
    """An uncorrected spectral index reweights the data, so the effective RMSF is not the reported one."""
    fdf_flat, rmsf_flat = single_pixel_fdf_and_rmsf_fwhm(alpha=0.0, corrected=True)
    fdf_corr, rmsf_corr = single_pixel_fdf_and_rmsf_fwhm(alpha=-3.0, corrected=True)
    fdf_raw, rmsf_raw = single_pixel_fdf_and_rmsf_fwhm(alpha=-3.0, corrected=False)

    # The reported RMSF is set by the weights alone, identical in every case.
    np.testing.assert_allclose(rmsf_corr, rmsf_flat, rtol=1e-6)
    np.testing.assert_allclose(rmsf_raw, rmsf_flat, rtol=1e-6)

    # Corrected: the FDF matches the reported RMSF, independent of alpha (just as
    # a flat-spectrum source's FDF equals the RMSF).
    np.testing.assert_allclose(fdf_flat, rmsf_flat, atol=2 * 0.1)
    np.testing.assert_allclose(fdf_corr, rmsf_corr, atol=2 * 0.1)

    # Uncorrected: the spectral index reweights the data, so the FDF's effective
    # RMSF differs from the reported one: the mismatch the correction removes.
    assert abs(fdf_raw - rmsf_raw) > 0.1 * rmsf_raw


def test_stokes_i_alpha_map_recovers_spectral_index(chunked: Callable[..., da.Array]):
    """The spectral-index map recovers the input power-law index per pixel."""
    cube = make_stokes_i_cube(alpha=-1.3)
    result = rmsynth_3d(
        chunked(cube.stokes_q),
        chunked(cube.stokes_u),
        cube.freq_arr_hz,
        stokes_i_model=chunked(cube.stokes_i),
        d_phi_radm2=D_PHI_RADM2,
        weight_type="uniform",
    )
    alpha_map = require(result.stokes_i_alpha_map).compute()
    assert alpha_map.shape == cube.rm_map.shape
    # The cube is a pure power law of index -1.3, recovered at every pixel.
    np.testing.assert_allclose(alpha_map, -1.3, atol=1e-6)


def test_no_stokes_i_leaves_outputs_none(chunked: Callable[..., da.Array]):
    """Without any Stokes I input the extra outputs stay None (raw Q/U FDF)."""
    cube = make_stokes_i_cube()
    result = rmsynth_3d(
        chunked(cube.stokes_q),
        chunked(cube.stokes_u),
        cube.freq_arr_hz,
        d_phi_radm2=D_PHI_RADM2,
        weight_type="uniform",
    )
    assert result.stokes_i_model_cube is None
    assert result.stokes_i_model_error_cube is None
    assert result.stokes_i_ref_flux_map is None
    assert result.stokes_i_alpha_map is None


def test_stokes_i_output_shapes(chunked: Callable[..., da.Array]):
    """Model cube / ref-flux map have the expected shapes when Stokes I is used."""
    cube = make_stokes_i_cube()
    ny, nx = cube.rm_map.shape
    result = rmsynth_3d(
        chunked(cube.stokes_q),
        chunked(cube.stokes_u),
        cube.freq_arr_hz,
        stokes_i=chunked(cube.stokes_i),
        estimate_stokes_i_noise=True,
        d_phi_radm2=D_PHI_RADM2,
        weight_type="uniform",
    )
    assert require(result.stokes_i_model_cube).shape == cube.stokes_i.shape
    assert require(result.stokes_i_ref_flux_map).shape == (ny, nx)
    assert require(result.stokes_i_alpha_map).shape == (ny, nx)
    ref_flux = require(result.stokes_i_ref_flux_map).compute()
    assert np.isfinite(ref_flux).all()
    assert (ref_flux > 0).all()
    assert np.isfinite(require(result.stokes_i_alpha_map).compute()).all()


def test_stokes_i_error_1d_matches_3d_error(chunked: Callable[..., da.Array]):
    """A per-channel 1D error and the equivalent broadcast 3D error cube agree."""
    cube = make_stokes_i_cube(alpha=-1.0)
    err_1d = np.full(cube.freq_arr_hz.size, 1e-3)
    err_cube = np.broadcast_to(err_1d[:, None, None], cube.stokes_i.shape).copy()

    common: dict[str, Any] = {
        "freq_arr_hz": cube.freq_arr_hz,
        "d_phi_radm2": D_PHI_RADM2,
        "weight_type": "uniform",
    }
    res_1d = rmsynth_3d(
        chunked(cube.stokes_q),
        chunked(cube.stokes_u),
        stokes_i=chunked(cube.stokes_i),
        stokes_i_error=err_1d,
        **common,
    )
    res_3d = rmsynth_3d(
        chunked(cube.stokes_q),
        chunked(cube.stokes_u),
        stokes_i=chunked(cube.stokes_i),
        stokes_i_error=chunked(err_cube),
        **common,
    )
    np.testing.assert_allclose(
        require(res_1d.stokes_i_model_cube).compute(),
        require(res_3d.stokes_i_model_cube).compute(),
        rtol=1e-10,
    )


def test_estimate_stokes_i_noise_runs(chunked: Callable[..., da.Array]):
    """The estimate flag derives a per-channel error and fits a finite model."""
    cube = make_stokes_i_cube(alpha=-1.0, noise=0.01)
    result = rmsynth_3d(
        chunked(cube.stokes_q),
        chunked(cube.stokes_u),
        cube.freq_arr_hz,
        stokes_i=chunked(cube.stokes_i),
        estimate_stokes_i_noise=True,
        d_phi_radm2=D_PHI_RADM2,
        weight_type="uniform",
    )
    assert np.isfinite(require(result.stokes_i_model_cube).compute()).all()

    noise = estimate_single_stokes_channel_noise(chunked(cube.stokes_i))
    assert noise.shape == (cube.freq_arr_hz.size,)
    assert (noise > 0).all()


@pytest.mark.parametrize("model_error", ["monte_carlo", "linear"])
def test_stokes_i_model_error_cube_opt_in(
    chunked: Callable[..., da.Array], model_error: ModelErrorType
):
    """model_error yields a finite error cube and alpha map, off by default."""
    cube = make_stokes_i_cube(alpha=-1.0)
    i_err = np.full_like(cube.stokes_i, 1e-3)

    off = rmsynth_3d(
        chunked(cube.stokes_q),
        chunked(cube.stokes_u),
        cube.freq_arr_hz,
        stokes_i=chunked(cube.stokes_i),
        stokes_i_error=chunked(i_err),
        d_phi_radm2=D_PHI_RADM2,
        weight_type="uniform",
    )
    assert off.stokes_i_model_error_cube is None
    assert off.stokes_i_alpha_error_map is None

    on = rmsynth_3d(
        chunked(cube.stokes_q),
        chunked(cube.stokes_u),
        cube.freq_arr_hz,
        stokes_i=chunked(cube.stokes_i),
        stokes_i_error=chunked(i_err),
        model_error=model_error,
        n_error_samples=200,
        d_phi_radm2=D_PHI_RADM2,
        weight_type="uniform",
    )
    err_cube = require(on.stokes_i_model_error_cube).compute()
    assert err_cube.shape == cube.stokes_i.shape
    assert np.isfinite(err_cube).all()
    assert (err_cube >= 0).all()

    alpha_err = require(on.stokes_i_alpha_error_map).compute()
    assert alpha_err.shape == cube.stokes_i.shape[1:]
    assert np.isfinite(alpha_err).all()
    assert (alpha_err >= 0).all()


def cube_with_faint_pixels(faint: list[tuple[int, int]], noise: float = 1e-3):
    """A uniformly bright cube with a few deliberately faint (low-SNR) pixels."""
    rng = np.random.default_rng(11)
    freq_arr_hz = (np.arange(744, 1032, 3) * 1e6).astype(np.float64)
    lambda_sq_arr_m2 = freq_to_lambda2(freq_arr_hz)
    ref_freq_hz = float(np.median(freq_arr_hz))
    ny, nx = 3, 4

    stokes_i = 2.0 * (freq_arr_hz / ref_freq_hz)[:, None, None] ** -1.0
    stokes_i = np.broadcast_to(stokes_i, (freq_arr_hz.size, ny, nx)).copy()
    rm_map = rng.uniform(-100, 100, size=(ny, nx))
    pa_map = rng.uniform(0, 180, size=(ny, nx))
    stokes_q = np.zeros((freq_arr_hz.size, ny, nx))
    stokes_u = np.zeros_like(stokes_q)
    for j in range(ny):
        for i in range(nx):
            angle = 2 * rm_map[j, i] * lambda_sq_arr_m2 + 2 * np.deg2rad(pa_map[j, i])
            stokes_q[:, j, i] = 0.6 * np.cos(angle) * stokes_i[:, j, i]
            stokes_u[:, j, i] = 0.6 * np.sin(angle) * stokes_i[:, j, i]

    for j, i in faint:
        stokes_q[:, j, i] *= 1e-4
        stokes_u[:, j, i] *= 1e-4
        stokes_i[:, j, i] *= 1e-4

    stokes_q += rng.normal(0, noise, stokes_q.shape)
    stokes_u += rng.normal(0, noise, stokes_u.shape)
    stokes_i_obs = stokes_i + rng.normal(0, noise, stokes_i.shape)
    err = np.full_like(stokes_i, noise)
    return stokes_q, stokes_u, stokes_i_obs, err, freq_arr_hz


def assert_only_blanked(
    result: RMSynth3DResults, blanked: list[tuple[int, int]]
) -> None:
    """The Stokes I model and FDF are NaN on `blanked` and finite elsewhere."""
    model = require(result.stokes_i_model_cube).compute()
    fdf = result.fdf_dirty_cube.compute()
    mask = np.zeros(model.shape[1:], dtype=bool)
    for j, i in blanked:
        mask[j, i] = True
    assert np.isnan(model[:, mask]).all()
    assert np.isnan(fdf[:, mask]).all()
    assert np.isfinite(model[:, ~mask]).all()
    assert np.isfinite(fdf[:, ~mask]).all()


def test_stokes_i_snr_cut_blanks_faint_pixels(chunked: Callable[..., da.Array]):
    """Pixels below the SNR cut are blanked, not left uncorrected."""
    faint = [(0, 0), (2, 3)]
    q, u, i_obs, err, freq = cube_with_faint_pixels(faint)
    common: dict[str, Any] = {
        "d_phi_radm2": D_PHI_RADM2,
        "weight_type": "uniform",
        "phi_max_radm2": 200.0,
    }
    result = rmsynth_3d(
        chunked(q),
        chunked(u),
        freq,
        stokes_i=chunked(i_obs),
        stokes_i_error=chunked(err),
        stokes_i_snr_cut=5.0,
        **common,
    )
    model = require(result.stokes_i_model_cube).compute()
    alpha = require(result.stokes_i_alpha_map).compute()
    order = require(result.stokes_i_model_order_map).compute()
    fdf = result.fdf_dirty_cube.compute()

    faint_mask = np.zeros(model.shape[1:], dtype=bool)
    for j, i in faint:
        faint_mask[j, i] = True
    assert np.isnan(model[:, faint_mask]).all()
    assert np.isnan(fdf[:, faint_mask]).all()
    assert np.isfinite(model[:, ~faint_mask]).all()
    assert np.isfinite(fdf[:, ~faint_mask]).all()

    # Masked (unfitted) pixels have NaN alpha/order; fitted pixels are finite.
    assert np.isnan(alpha[faint_mask]).all()
    assert np.isfinite(alpha[~faint_mask]).all()
    assert np.isnan(order[faint_mask]).all()
    # Fitted-order map holds non-negative integer orders on fitted pixels.
    fitted_order = order[~faint_mask]
    assert np.isfinite(fitted_order).all()
    assert (fitted_order >= 0).all()
    np.testing.assert_array_equal(fitted_order, np.round(fitted_order))


def test_blank_stokes_i_error_blanks_the_fdf(chunked: Callable[..., da.Array]):
    """A pixel with no usable Stokes I error has no SNR, so it is blanked.

    A linmos weight cube is zero outside the primary beam, so the error rm-lite
    derives from it is inf there while Q/U still hold real data.
    """
    q, u, i_obs, err, freq = cube_with_faint_pixels([])
    err[:, 1, 1] = np.inf
    err[:, 2, 0] = np.nan
    common: dict[str, Any] = {
        "d_phi_radm2": D_PHI_RADM2,
        "weight_type": "uniform",
        "phi_max_radm2": 200.0,
    }
    result = rmsynth_3d(
        chunked(q),
        chunked(u),
        freq,
        stokes_i=chunked(i_obs),
        stokes_i_error=chunked(err),
        stokes_i_snr_cut=5.0,
        **common,
    )
    assert_only_blanked(result, [(1, 1), (2, 0)])


def test_blank_stokes_i_blanks_the_fdf(chunked: Callable[..., da.Array]):
    """A pixel with no Stokes I at all, or a negative one, is blanked."""
    q, u, i_obs, err, freq = cube_with_faint_pixels([])
    i_obs[:, 0, 2] = np.nan
    i_obs[:, 1, 3] *= -1.0
    common: dict[str, Any] = {
        "d_phi_radm2": D_PHI_RADM2,
        "weight_type": "uniform",
        "phi_max_radm2": 200.0,
    }
    result = rmsynth_3d(
        chunked(q),
        chunked(u),
        freq,
        stokes_i=chunked(i_obs),
        stokes_i_error=chunked(err),
        stokes_i_snr_cut=5.0,
        **common,
    )
    assert_only_blanked(result, [(0, 2), (1, 3)])


def test_model_need_not_be_usable_where_stokes_i_is_missing(
    chunked: Callable[..., da.Array],
) -> None:
    """Q/U without Stokes I are dropped, so a fit over half a band that would go
    through zero across the other half still divides its own half."""
    q, u, i_obs, err, freq = cube_with_faint_pixels([])
    half = freq.size // 2
    i_obs[half:, 1, 2] = np.nan
    i_obs[:half, 1, 2] = np.geomspace(5.0, 0.05, half)
    result = rmsynth_3d(
        chunked(q),
        chunked(u),
        freq,
        stokes_i=chunked(i_obs),
        stokes_i_error=chunked(err),
        stokes_i_snr_cut=5.0,
        fit_order=3,
        fit_function="linear",
        d_phi_radm2=D_PHI_RADM2,
        weight_type="uniform",
        phi_max_radm2=200.0,
        lam_sq_0_m2="per_pixel",
    )
    assert_only_blanked(result, [])
    model = require(result.stokes_i_model_cube).compute()[:, 1, 2]
    assert (model[:half] > 0).all()
    assert (model[half:] < 0).any()
    one = run_rmsynth(
        freq[:half],
        (q + 1j * u)[:half, 1, 2],
        np.full(half, 1.0 + 1.0j),
        i_obs[:half, 1, 2],
        err[:half, 1, 2],
        fit_order=3,
        fit_function="linear",
        d_phi_radm2=D_PHI_RADM2,
        weight_type="uniform",
        phi_max_radm2=200.0,
    )
    np.testing.assert_allclose(
        result.fdf_dirty_cube.compute()[:, 1, 2],
        one.fdf_arrs.fdf_dirty_complex_arr,
        rtol=1e-6,
        atol=1e-9,
    )


def runaway_stokes_i_pixel() -> tuple[
    NDArray[np.floating], NDArray[np.floating], NDArray[np.floating], float
]:
    """A Stokes I spectrum whose order-2 fit runs away past float32's range.

    A wide band with the reference frequency at its top edge, and only four
    channels surviving the flagging, clustered together: three terms fitted to
    four points is near-degenerate, and the parabola in log space explodes where
    the band has no data left to hold it down. Values taken from a real field,
    where the fit returned beta ~ 900 and models reaching 1e93.
    """
    freq_arr_hz = np.linspace(799e6, 1799e6, 36)
    ref_freq_hz = 1.7213e9
    rng = np.random.default_rng(1)
    i_spec = 1e-3 * (freq_arr_hz / ref_freq_hz) ** -0.8 + rng.normal(0, 1e-4, 36)
    err = np.full(36, 1e-4)
    flagged = np.ones(36, dtype=bool)
    flagged[30:34] = False
    i_spec[flagged] = np.nan
    err[flagged] = np.nan
    return freq_arr_hz, i_spec, err, ref_freq_hz


def test_runaway_fit_is_rejected_before_it_overflows_float32() -> None:
    """A model too large for float32 is unusable, however finite it is in float64.

    Left through, the cast to the cube's precision made it inf, which took the
    pixel's reference flux to NaN and blanked its whole FDF spectrum.
    """
    freq_arr_hz, i_spec, err, ref_freq_hz = runaway_stokes_i_pixel()
    fit = fit_stokes_i_model(
        freq_arr_hz,
        ref_freq_hz,
        i_spec,
        err,
        StokesIFitOptions(fit_order=2, fit_function="log", snr_cut=5.0),
    )
    assert fit is not None
    model = fit.stokes_i_model_func(freq_arr_hz / ref_freq_hz, *np.asarray(fit.popt))
    # The fit really does run away, and float64 alone does not catch it.
    assert np.isfinite(model).all()
    assert model.max() > np.finfo(np.float32).max
    with np.errstate(over="ignore"):
        assert not np.isfinite(model.astype(np.float32)).all()

    # It runs away upward, so the noise floor does not catch it: only a ceiling does.
    floor = model_noise_floor(err, 0.01)
    assert model.min() > floor
    assert not model_is_usable(model, floor)


def test_runaway_fit_does_not_overflow_where_it_is_unused(
    chunked: Callable[..., da.Array],
) -> None:
    """A fit that runs away outside the channels with Stokes I is used on those,
    and its model is blank, not inf, where single precision cannot hold it."""
    freq_arr_hz, i_spec, err, _ = runaway_stokes_i_pixel()
    n_freq = freq_arr_hz.size
    lambda_sq_arr_m2 = freq_to_lambda2(freq_arr_hz)
    angle = 2 * 40.0 * lambda_sq_arr_m2
    q = np.empty((n_freq, 1, 2))
    u = np.empty_like(q)
    stokes_i = np.empty_like(q)
    stokes_i_err = np.empty_like(q)
    # Pixel 0 is ordinary, pixel 1 is the runaway. Q/U have data at both.
    clean_i = 1e-3 * (freq_arr_hz / 1.7213e9) ** -0.8
    for i, (i_col, e_col) in enumerate(
        ((clean_i, np.full(n_freq, 1e-4)), (i_spec, err))
    ):
        stokes_i[:, 0, i] = i_col
        stokes_i_err[:, 0, i] = e_col
        q[:, 0, i] = 0.05 * clean_i * np.cos(angle)
        u[:, 0, i] = 0.05 * clean_i * np.sin(angle)

    result = rmsynth_3d(
        chunked(q.astype(np.float32), 1, 2),
        chunked(u.astype(np.float32), 1, 2),
        freq_arr_hz,
        stokes_i=chunked(stokes_i, 1, 2),
        stokes_i_error=chunked(stokes_i_err, 1, 2),
        stokes_i_snr_cut=5.0,
        fit_order=2,
        # Pin the reference to the band edge, which is what makes the order-2
        # fit degenerate on a pixel with four channels left.
        lam_sq_0_m2=float(freq_to_lambda2(np.array([1.7213e9]))[0]),
        d_phi_radm2=D_PHI_RADM2,
        phi_max_radm2=200.0,
        weight_type="uniform",
    )
    fdf, model, ref_flux = dask.compute(
        result.fdf_dirty_cube,
        require(result.stokes_i_model_cube),
        require(result.stokes_i_ref_flux_map),
    )
    has_stokes_i = np.isfinite(i_spec)
    assert np.isfinite(fdf).all()
    assert np.isfinite(ref_flux).all()
    assert np.isfinite(model[has_stokes_i, 0, 1]).all()
    assert np.isnan(model[~has_stokes_i, 0, 1]).any()
    assert not np.isinf(model).any()
    peaks = calc_faraday_peaks(fdf, result.phi_arr_radm2, result.fwhm_rmsf_radm2)
    assert np.isfinite(peaks.peak_pi[0, 0])


def test_stokes_i_snr_cut_zero_fits_all_pixels(chunked: Callable[..., da.Array]):
    """A cut of 0 disables the SNR gate, so even faint pixels are fitted."""
    q, u, i_obs, err, freq = cube_with_faint_pixels([(0, 0)], noise=6e-4)
    assert stokes_i_snr(i_obs[:, 0, 0], err[:, 0, 0]) < 5.0

    def order_at_faint_pixel(cut: float) -> float:
        result = rmsynth_3d(
            chunked(q),
            chunked(u),
            freq,
            stokes_i=chunked(i_obs),
            stokes_i_error=chunked(err),
            stokes_i_snr_cut=cut,
            d_phi_radm2=D_PHI_RADM2,
            weight_type="uniform",
        )
        return float(require(result.stokes_i_model_order_map).compute()[0, 0])

    assert np.isnan(order_at_faint_pixel(5.0))
    assert np.isfinite(order_at_faint_pixel(0.0))


def test_fit_stokes_i_model_flat_fallback_on_failure(monkeypatch, scipy_fits_only):
    """A fit that cannot converge returns a flat model instead of raising."""
    monkeypatch.setattr(optimize, "curve_fit", raise_curve_fit)
    scipy_fits_only(monkeypatch)

    freq_arr_hz = (np.arange(744, 1032, 3) * 1e6).astype(np.float64)
    ref_freq_hz = float(np.median(freq_arr_hz))
    stokes_i = 2.0 * (freq_arr_hz / ref_freq_hz) ** -1.0
    err = np.full_like(stokes_i, 0.01)

    fit = fit_stokes_i_model(
        freq_arr_hz,
        ref_freq_hz,
        stokes_i,
        err,
        options=StokesIFitOptions(fit_order=2, fit_function="log"),
    )
    assert fit is not None
    model = fit.stokes_i_model_func(freq_arr_hz / ref_freq_hz, *np.asarray(fit.popt))
    np.testing.assert_allclose(model, model[0], rtol=1e-10)  # flat
    np.testing.assert_allclose(model[0], np.mean(stokes_i), rtol=1e-6)
    assert np.allclose(np.asarray(fit.pcov), 0.0)


def test_stokes_i_fit_failure_is_graceful(
    monkeypatch, chunked: Callable[..., da.Array], scipy_fits_only, python_block_fit
):
    """If every fit fails, the cube still completes on flat models."""
    monkeypatch.setattr(optimize, "curve_fit", raise_curve_fit)
    scipy_fits_only(monkeypatch)
    python_block_fit(monkeypatch)

    cube = make_stokes_i_cube(alpha=-1.0)
    i_err = np.full_like(cube.stokes_i, 1e-3)
    result = rmsynth_3d(
        chunked(cube.stokes_q),
        chunked(cube.stokes_u),
        cube.freq_arr_hz,
        stokes_i=chunked(cube.stokes_i),
        stokes_i_error=chunked(i_err),
        stokes_i_snr_cut=0.0,  # ensure the fit is attempted (then fails over)
        d_phi_radm2=D_PHI_RADM2,
        weight_type="uniform",
    )
    model = require(result.stokes_i_model_cube).compute()
    assert np.isfinite(model).all()
    # Flat fallback everywhere: constant across frequency per pixel.
    assert np.allclose(model, model[:1], rtol=1e-10)


def test_stokes_i_descending_frequency_matches_ascending(
    chunked: Callable[..., da.Array],
):
    """A descending frequency axis gives the same ref-flux and alpha as an ascending one."""
    # Curved (order-2) model so a bad interp can't be hidden by a constant slope.
    cube = make_stokes_i_cube(alpha=-1.0)
    ref_freq_hz = float(np.median(cube.freq_arr_hz))
    curve = 1.0 + 0.3 * np.log10(cube.freq_arr_hz / ref_freq_hz) ** 2
    model = cube.stokes_i * curve[:, None, None]

    def run(
        freq: NDArray[np.floating],
        q: NDArray[np.floating],
        u: NDArray[np.floating],
        m: NDArray[np.floating],
    ) -> Any:
        return rmsynth_3d(
            chunked(q),
            chunked(u),
            freq,
            stokes_i_model=chunked(m),
            d_phi_radm2=D_PHI_RADM2,
            weight_type="uniform",
        )

    asc = run(cube.freq_arr_hz, cube.stokes_q, cube.stokes_u, model)
    # Same physical cube, stored with the frequency axis reversed.
    desc = run(
        cube.freq_arr_hz[::-1],
        cube.stokes_q[::-1],
        cube.stokes_u[::-1],
        model[::-1],
    )
    np.testing.assert_allclose(
        require(desc.stokes_i_ref_flux_map).compute(),
        require(asc.stokes_i_ref_flux_map).compute(),
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        require(desc.stokes_i_alpha_map).compute(),
        require(asc.stokes_i_alpha_map).compute(),
        rtol=1e-10,
    )


def test_stokes_i_error_numpy_3d_cube(chunked: Callable[..., da.Array]):
    """A plain NumPy per-pixel error is accepted and fits a finite model."""
    cube = make_stokes_i_cube(alpha=-1.0)
    err = np.full_like(cube.stokes_i, 1e-3)  # numpy, not dask
    result = rmsynth_3d(
        chunked(cube.stokes_q),
        chunked(cube.stokes_u),
        cube.freq_arr_hz,
        stokes_i=chunked(cube.stokes_i),
        stokes_i_error=err,
        d_phi_radm2=D_PHI_RADM2,
        weight_type="uniform",
    )
    assert np.isfinite(require(result.stokes_i_model_cube).compute()).all()


@pytest.mark.parametrize("model_error", ["monte_carlo", "linear"])
def test_stokes_i_model_error_fit_order_zero(
    chunked: Callable[..., da.Array], model_error: ModelErrorType
):
    """model_error at fit_order=0 yields a finite error cube."""
    cube = make_stokes_i_cube(alpha=-1.0)
    i_err = np.full_like(cube.stokes_i, 1e-3)
    result = rmsynth_3d(
        chunked(cube.stokes_q),
        chunked(cube.stokes_u),
        cube.freq_arr_hz,
        stokes_i=chunked(cube.stokes_i),
        stokes_i_error=chunked(i_err),
        fit_order=0,
        stokes_i_snr_cut=0.0,
        model_error=model_error,
        n_error_samples=100,
        d_phi_radm2=D_PHI_RADM2,
        weight_type="uniform",
    )
    err_cube = require(result.stokes_i_model_error_cube).compute()
    assert err_cube.shape == cube.stokes_i.shape
    assert np.isfinite(err_cube).all()
    assert (err_cube >= 0).all()


RACS_FREQ = np.arange(800e6, 1800e6, 8e6)
WIDE_FREQ = np.geomspace(50e6, 10e9, 125)


@pytest.mark.parametrize(
    ("freq", "alpha"),
    [
        pytest.param(RACS_FREQ, -0.8, id="racs-flat"),
        pytest.param(RACS_FREQ, -3.0, id="racs-steep"),
        # A real power law spans thousands over 50 MHz-10 GHz, so any cap on how
        # far the model may travel across the band is really a cap on bandwidth.
        pytest.param(WIDE_FREQ, -1.5, id="50MHz-10GHz-steep"),
        pytest.param(WIDE_FREQ, -2.5, id="50MHz-10GHz-steeper"),
    ],
)
def test_model_is_usable_accepts_real_spectra(
    freq: NDArray[np.floating], alpha: float
) -> None:
    """A positive model is usable however wide the band or steep the spectrum."""
    assert model_is_usable((freq / freq.mean()) ** alpha)


def at_snr(
    model: NDArray[np.floating], error_arr: NDArray[np.floating], snr: float
) -> NDArray[np.floating]:
    """`model` rescaled to sit at `snr` by `stokes_i_snr`."""
    scale = snr * np.median(error_arr) / np.sqrt(error_arr.size) / np.median(model)
    return cast("NDArray[np.floating]", model * scale)


def test_noise_floor_accepts_a_barely_detected_real_spectrum() -> None:
    """A real spectrum at the SNR cut passes, under the per-channel noise."""
    error_arr = np.full(RACS_FREQ.size, 1.0)
    model = at_snr((RACS_FREQ / RACS_FREQ.mean()) ** -3.0, error_arr, 5.0)
    assert model.min() < error_arr.min(), "not the faint regime this is testing"
    assert model_is_usable(
        model, model_noise_floor(error_arr, StokesIFitOptions().model_floor_sigma)
    )


# Fractional bandwidth through to a factor of 200, since the floor must suit
# any instrument.
@pytest.mark.parametrize(
    ("nu_min", "nu_max"),
    [
        pytest.param(744e6, 1032e6, id="1.4:1"),
        pytest.param(856e6, 1712e6, id="2:1"),
        pytest.param(1.0e9, 4.0e9, id="4:1"),
        pytest.param(50e6, 10.0e9, id="200:1"),
    ],
)
@pytest.mark.parametrize("alpha", [-0.8, -2.0, -3.5])
def test_noise_floor_spares_real_spectra_on_any_band(
    nu_min: float, nu_max: float, alpha: float
) -> None:
    """The default floor rejects no real power law on any band, at the SNR cut."""
    freq = np.linspace(nu_min, nu_max, 288)
    error_arr = np.full(freq.size, 1.0)
    model = at_snr((freq / np.median(freq)) ** alpha, error_arr, 5.0)
    floor = model_noise_floor(error_arr, StokesIFitOptions().model_floor_sigma)
    assert model_is_usable(model, floor)


def test_model_noise_floor_tracks_the_error_and_sigma() -> None:
    """`sigma * median(error) / sqrt(n)`, and 0 without a usable error."""
    error_arr = np.full(100, 2.0)
    assert model_noise_floor(error_arr, 1.0) == pytest.approx(0.2)
    assert model_noise_floor(error_arr, 3.0) == pytest.approx(0.6)
    assert model_noise_floor(error_arr, 0.0) == 0.0
    assert model_noise_floor(None, 1.0) == 0.0
    assert model_noise_floor(np.zeros(100), 1.0) == 0.0


def test_model_is_usable_rejects_a_model_that_dips_into_the_noise() -> None:
    """One channel below the floor is enough: that is where Q/U blows up."""
    error_arr = np.full(100, 1.0)
    floor = model_noise_floor(error_arr, 1.0)
    model = np.full(100, 1.0)
    assert model_is_usable(model, floor)
    model[50] = 0.5 * floor
    assert not model_is_usable(model, floor)


@pytest.mark.parametrize(
    "model",
    [
        pytest.param(np.array([1.0, np.nan, 1.0]), id="non-finite"),
        pytest.param(np.array([1.0, -1.0, 1.0]), id="negative"),
        pytest.param(np.array([1.0, 0.0, 1.0]), id="zero"),
        pytest.param(np.array([1.0, 5e-324, 1.0]), id="too-small-to-divide-by"),
    ],
)
def test_model_is_usable_rejects_models_that_cannot_divide(
    model: NDArray[np.floating],
) -> None:
    assert not model_is_usable(model)


def test_unusable_model_blanks_the_pixel() -> None:
    """A rejected pixel is blanked rather than left uncorrected."""
    rng = np.random.default_rng(20260823)
    n_freq, ny, nx = 125, 4, 6
    freq = np.arange(800e6, 1800e6, 8e6)[:n_freq]
    stokes_i = rng.normal(0, 0.05, (n_freq, ny, nx)) + 0.01
    q = rng.normal(0, 0.02, (n_freq, ny, nx))
    u = rng.normal(0, 0.02, (n_freq, ny, nx))

    result = rmsynth_3d(
        da.from_array(q, chunks=(n_freq, ny, nx)),
        da.from_array(u, chunks=(n_freq, ny, nx)),
        freq,
        stokes_i=da.from_array(stokes_i, chunks=(n_freq, ny, nx)),
        stokes_i_snr_cut=None,
        fit_function="linear",
        d_phi_radm2=D_PHI_RADM2,
        weight_type="uniform",
    )
    order = np.asarray(require(result.stokes_i_model_order_map).compute())
    rejected = np.isnan(order)
    assert rejected.any(), "no fit was rejected, so it is not under test"
    assert rejected.sum() < rejected.size, "no fit was kept to compare against"
    assert_only_blanked(result, list(zip(*np.nonzero(rejected), strict=True)))


def artefact_cube(
    feature_width: float, n_freq: int = 288
) -> tuple[
    NDArray[np.floating],
    NDArray[np.floating],
    NDArray[np.floating],
    NDArray[np.floating],
]:
    """A bright mid-band Stokes I feature with a faint polarised signal on top."""
    rng = np.random.default_rng(2026)
    freq = np.linspace(744e6, 1032e6, n_freq)
    log_x = np.log10(freq / freq[n_freq // 2])
    stokes_i = 0.05 * np.exp(-0.5 * (log_x / feature_width) ** 2)
    stokes_i = stokes_i[:, np.newaxis, np.newaxis] + rng.normal(0, 1e-4, (n_freq, 1, 1))
    pol = 0.0025 * np.exp(2j * (0.3 + 20.0 * freq_to_lambda2(freq)))
    stokes_q = pol.real[:, np.newaxis, np.newaxis] + rng.normal(0, 1e-4, (n_freq, 1, 1))
    stokes_u = pol.imag[:, np.newaxis, np.newaxis] + rng.normal(0, 1e-4, (n_freq, 1, 1))
    return freq, stokes_q, stokes_u, stokes_i


def artefact_synth(feature_width: float, **kwargs: Any) -> RMSynth3DResults:
    freq, stokes_q, stokes_u, stokes_i = artefact_cube(feature_width)
    chunks = stokes_q.shape
    return rmsynth_3d(
        da.from_array(stokes_q, chunks=chunks),
        da.from_array(stokes_u, chunks=chunks),
        freq,
        weight_arr=np.full(freq.size, 1.0 / 1e-4**2),
        stokes_i=da.from_array(stokes_i, chunks=chunks),
        stokes_i_error=np.full(freq.size, 1e-4),
        d_phi_radm2=D_PHI_RADM2,
        phi_max_radm2=1000.0,
        **kwargs,
    )


def test_artefact_spectrum_is_blanked_not_blown_up() -> None:
    """The bug this floor is for: a runaway fit took a 2.5 mJy signal to 1e30."""
    synth = artefact_synth(0.006, stokes_i_weighting=None)
    assert np.isnan(np.asarray(synth.fdf_dirty_cube.compute())).all()


def test_unfloored_artefact_fit_carries_its_amplification_into_the_noise() -> None:
    """A model kept above the floor still amplifies Q/U, and the noise says so."""
    synth = artefact_synth(0.006, stokes_i_model_floor_sigma=0.0)
    peak = np.abs(np.asarray(synth.fdf_dirty_cube.compute())).max()
    noise = np.asarray(synth.theoretical_noise.fdf_error_noise).item()
    assert peak / 0.0025 > 1e3, "not the runaway regime this is testing"

    freq, stokes_q, stokes_u, _ = artefact_cube(0.006)
    raw = rmsynth_3d(
        da.from_array(stokes_q, chunks=stokes_q.shape),
        da.from_array(stokes_u, chunks=stokes_u.shape),
        freq,
        weight_arr=np.full(freq.size, 1.0 / 1e-4**2),
        d_phi_radm2=D_PHI_RADM2,
        phi_max_radm2=1000.0,
    )
    raw_peak = np.abs(np.asarray(raw.fdf_dirty_cube.compute())).max()
    raw_noise = float(cast("float", raw.theoretical_noise.fdf_error_noise))
    # The noise outruns the peak, which averages the amplified channels down.
    assert peak / noise < raw_peak / raw_noise


def test_flat_stokes_i_leaves_the_theoretical_noise_alone() -> None:
    """A flat model divides and rescales by the same number, so the noise is unchanged."""
    freq, stokes_q, stokes_u, _ = artefact_cube(0.05)
    chunks = stokes_q.shape
    common: dict[str, Any] = {
        "weight_arr": np.full(freq.size, 1.0 / 1e-4**2),
        "d_phi_radm2": D_PHI_RADM2,
        "phi_max_radm2": 1000.0,
    }
    plain = rmsynth_3d(
        da.from_array(stokes_q, chunks=chunks),
        da.from_array(stokes_u, chunks=chunks),
        freq,
        **common,
    )
    flat = rmsynth_3d(
        da.from_array(stokes_q, chunks=chunks),
        da.from_array(stokes_u, chunks=chunks),
        freq,
        stokes_i=da.from_array(np.full((freq.size, 1, 1), 0.05), chunks=chunks),
        stokes_i_error=np.full(freq.size, 1e-4),
        fit_order=0,
        **common,
    )
    assert np.asarray(flat.theoretical_noise.fdf_error_noise).item() == pytest.approx(
        float(cast("float", plain.theoretical_noise.fdf_error_noise))
    )


def test_pixel_with_no_finite_channels_is_blanked() -> None:
    """A fully blanked Stokes I pixel is blanked, and leaves its neighbours alone."""
    rng = np.random.default_rng(20260824)
    n_freq, ny, nx = 64, 2, 3
    freq = np.linspace(800e6, 1800e6, n_freq)
    stokes_i = np.broadcast_to(
        (freq / freq.mean())[:, None, None] ** -0.8, (n_freq, ny, nx)
    ).copy()
    stokes_i[:, 0, 0] = np.nan
    q = rng.normal(0, 0.02, (n_freq, ny, nx))
    u = rng.normal(0, 0.02, (n_freq, ny, nx))

    result = rmsynth_3d(
        da.from_array(q, chunks=(n_freq, ny, nx)),
        da.from_array(u, chunks=(n_freq, ny, nx)),
        freq,
        stokes_i=da.from_array(stokes_i, chunks=(n_freq, ny, nx)),
        stokes_i_error=np.full(n_freq, 1e-3),
        d_phi_radm2=D_PHI_RADM2,
        weight_type="uniform",
    )
    assert_only_blanked(result, [(0, 0)])
    alpha = np.asarray(require(result.stokes_i_alpha_map).compute())
    assert np.isnan(alpha[0, 0])
    assert np.isfinite(alpha[0, 1:]).all()
    assert np.isfinite(alpha[1, :]).all()


def test_snr_cut_without_an_error_is_rejected_up_front() -> None:
    """An SNR cut with nothing to measure SNR against is a silent no-op."""
    n_freq, ny, nx = 32, 2, 2
    freq = np.linspace(800e6, 1800e6, n_freq)
    shape = (n_freq, ny, nx)
    kwargs: dict[str, object] = {
        "freq_arr_hz": freq,
        "stokes_i": da.ones(shape, chunks=shape),
        "d_phi_radm2": D_PHI_RADM2,
        "weight_type": "uniform",
    }
    with pytest.raises(ValueError, match="needs a Stokes I error"):
        rmsynth_3d(da.ones(shape, chunks=shape), da.ones(shape, chunks=shape), **kwargs)  # type: ignore[arg-type]

    # All-zero is the same thing: no weight, so no SNR.
    with pytest.raises(ValueError, match="needs a Stokes I error"):
        rmsynth_3d(
            da.ones(shape, chunks=shape),
            da.ones(shape, chunks=shape),
            stokes_i_error=np.zeros(n_freq),
            **kwargs,  # type: ignore[arg-type]
        )

    # And it is the cut that demands one, so switching it off is fine.
    rmsynth_3d(
        da.ones(shape, chunks=shape),
        da.ones(shape, chunks=shape),
        stokes_i_snr_cut=None,
        **kwargs,  # type: ignore[arg-type]
    )


def test_stokes_i_coeff_cube_recovers_the_input_power_law(
    chunked: Callable[..., da.Array],
):
    """The fitted terms are the power law that made the cube."""
    alpha = -1.4
    cube = make_stokes_i_cube(alpha=alpha)
    result = rmsynth_3d(
        chunked(cube.stokes_q),
        chunked(cube.stokes_u),
        cube.freq_arr_hz,
        stokes_i=chunked(cube.stokes_i),
        stokes_i_snr_cut=None,
        fit_order=1,
        d_phi_radm2=D_PHI_RADM2,
        weight_type="uniform",
    )
    assert result.stokes_i_coeff_names == ("flux", "alpha")
    coeffs = require(result.stokes_i_coeff_cube).compute()
    ny, nx = cube.rm_map.shape
    assert coeffs.shape == (2, ny, nx)

    # The reference frequency is the FDF's, not the one the cube was built at, so
    # the expected flux is the cube interpolated there.
    ref_freq_hz = result.stokes_i_ref_freq_hz
    assert ref_freq_hz is not None
    expected_flux = np.array(
        [
            [
                np.interp(ref_freq_hz, cube.freq_arr_hz, cube.stokes_i[:, j, i])
                for i in range(nx)
            ]
            for j in range(ny)
        ]
    )
    np.testing.assert_allclose(coeffs[0], expected_flux, rtol=1e-3)
    np.testing.assert_allclose(coeffs[1], alpha, atol=1e-4)

    errors = require(result.stokes_i_coeff_error_cube).compute()
    assert errors.shape == coeffs.shape
    assert (errors >= 0).all()


def test_stokes_i_coeff_cube_reconstructs_the_model_cube(
    chunked: Callable[..., da.Array],
):
    """The terms and the reference frequency evaluate back to the model cube."""
    cube = make_stokes_i_cube(alpha=-0.7, noise=0.01)
    result = rmsynth_3d(
        chunked(cube.stokes_q),
        chunked(cube.stokes_u),
        cube.freq_arr_hz,
        stokes_i=chunked(cube.stokes_i),
        estimate_stokes_i_noise=True,
        fit_order=2,
        d_phi_radm2=D_PHI_RADM2,
        weight_type="uniform",
    )
    coeffs = require(result.stokes_i_coeff_cube).compute()
    model = require(result.stokes_i_model_cube).compute()
    ref_freq_hz = result.stokes_i_ref_freq_hz
    assert ref_freq_hz is not None
    assert coeffs.shape[0] == 3

    x = cube.freq_arr_hz / ref_freq_hz
    ny, nx = cube.rm_map.shape
    for j in range(ny):
        for i in range(nx):
            rebuilt = power_law(coeffs.shape[0] - 1)(x, *coeffs[:, j, i])
            np.testing.assert_allclose(rebuilt, model[:, j, i], rtol=1e-8)


def test_stokes_i_coeff_cube_pads_orders_the_aic_dropped(
    chunked: Callable[..., da.Array],
):
    """A negative `fit_order` keeps a fixed depth, with dropped terms zero, not gaps."""
    cube = make_stokes_i_cube(alpha=-1.0, noise=0.02)
    result = rmsynth_3d(
        chunked(cube.stokes_q),
        chunked(cube.stokes_u),
        cube.freq_arr_hz,
        stokes_i=chunked(cube.stokes_i),
        estimate_stokes_i_noise=True,
        fit_order=-3,
        d_phi_radm2=D_PHI_RADM2,
        weight_type="uniform",
    )
    coeffs = require(result.stokes_i_coeff_cube).compute()
    order = require(result.stokes_i_model_order_map).compute()
    assert coeffs.shape[0] == 4
    assert result.stokes_i_coeff_names == ("flux", "alpha", "beta", "p3")
    # AIC chose fewer than the maximum somewhere, which is the case being tested.
    assert (order < 3).any()
    ny, nx = cube.rm_map.shape
    for j in range(ny):
        for i in range(nx):
            n_fitted = int(order[j, i]) + 1
            assert np.isfinite(coeffs[:n_fitted, j, i]).all()
            np.testing.assert_array_equal(coeffs[n_fitted:, j, i], 0.0)


def test_stokes_i_coeff_cube_is_nan_where_no_fit_happened(
    chunked: Callable[..., da.Array],
):
    """Pixels that fell back to a flat model report no terms, like their alpha."""
    faint = [(0, 0), (2, 3)]
    q, u, i_obs, err, freq = cube_with_faint_pixels(faint)
    result = rmsynth_3d(
        chunked(q),
        chunked(u),
        freq,
        stokes_i=chunked(i_obs),
        stokes_i_error=chunked(err),
        stokes_i_snr_cut=5.0,
        d_phi_radm2=D_PHI_RADM2,
        weight_type="uniform",
        phi_max_radm2=200.0,
    )
    coeffs = require(result.stokes_i_coeff_cube).compute()
    errors = require(result.stokes_i_coeff_error_cube).compute()
    faint_mask = np.zeros(coeffs.shape[1:], dtype=bool)
    for j, i in faint:
        faint_mask[j, i] = True
    assert np.isnan(coeffs[:, faint_mask]).all()
    assert np.isnan(errors[:, faint_mask]).all()
    assert np.isfinite(coeffs[:, ~faint_mask]).all()


def test_supplied_stokes_i_model_reports_no_terms(chunked: Callable[..., da.Array]):
    """A model handed in was not fitted, so only its reference frequency is reported."""
    cube = make_stokes_i_cube()
    result = rmsynth_3d(
        chunked(cube.stokes_q),
        chunked(cube.stokes_u),
        cube.freq_arr_hz,
        stokes_i_model=chunked(cube.stokes_i),
        d_phi_radm2=D_PHI_RADM2,
        weight_type="uniform",
    )
    assert result.stokes_i_coeff_cube is None
    assert result.stokes_i_coeff_error_cube is None
    assert result.stokes_i_coeff_names is None
    assert result.stokes_i_ref_freq_hz is not None


def test_linear_fit_terms_are_named_as_polynomial_coefficients(
    chunked: Callable[..., da.Array],
):
    """A polynomial's terms are not named as if they were spectral indices."""
    cube = make_stokes_i_cube(alpha=-0.5)
    result = rmsynth_3d(
        chunked(cube.stokes_q),
        chunked(cube.stokes_u),
        cube.freq_arr_hz,
        stokes_i=chunked(cube.stokes_i),
        stokes_i_snr_cut=None,
        fit_function="linear",
        fit_order=2,
        d_phi_radm2=D_PHI_RADM2,
        weight_type="uniform",
    )
    assert result.stokes_i_coeff_names == ("c0", "c1", "c2")
    coeffs = require(result.stokes_i_coeff_cube).compute()
    model = require(result.stokes_i_model_cube).compute()
    ref_freq_hz = result.stokes_i_ref_freq_hz
    assert ref_freq_hz is not None
    x = cube.freq_arr_hz / ref_freq_hz
    rebuilt = polynomial(2)(x, *coeffs[:, 0, 0])
    np.testing.assert_allclose(rebuilt, model[:, 0, 0], rtol=1e-8)


@pytest.mark.parametrize(
    ("n_coeff", "fit_function", "expected"),
    [
        (1, "log", ("flux",)),
        (3, "log", ("flux", "alpha", "beta")),
        (5, "log", ("flux", "alpha", "beta", "p3", "p4")),
        (3, "linear", ("c0", "c1", "c2")),
    ],
)
def test_coefficient_names(n_coeff, fit_function, expected):
    """Power-law terms get the radio names, then p3 up; polynomials get neutral ones."""
    assert coefficient_names(n_coeff, fit_function) == expected


def test_pad_coefficients_zero_fills_and_rejects_overflow():
    """Dropped terms pad with zero; more terms than planes is a caller bug."""
    np.testing.assert_array_equal(
        pad_coefficients([2.0, -1.0], 4), [2.0, -1.0, 0.0, 0.0]
    )
    with pytest.raises(ValueError, match="more than the 2 expected"):
        pad_coefficients([1.0, 2.0, 3.0], 2)


def test_coefficient_errors_are_the_covariance_diagonal():
    """The reported per-term error is sqrt(diag(pcov)), padded like the terms."""
    pcov = np.array([[4.0, 1.5], [1.5, 9.0]])
    np.testing.assert_allclose(coefficient_errors(pcov, 3), [2.0, 3.0, 0.0])


@pytest.mark.parametrize("fit_order", [0, 1, 2, 3])
def test_shortest_fittable_spectrum_does_not_divide_by_zero(fit_order: int) -> None:
    """The shortest spectrum the fitter accepts still fits, with an infinite AIC."""
    n_chan = fit_order + 2
    freq_arr_hz = np.linspace(800e6, 1800e6, n_chan)
    ref_freq_hz = float(np.median(freq_arr_hz))
    stokes_i = 2.0 * (freq_arr_hz / ref_freq_hz) ** -0.8

    fit = fit_stokes_i_model(
        freq_arr_hz,
        ref_freq_hz,
        stokes_i,
        np.full_like(stokes_i, 1e-3),
        options=StokesIFitOptions(fit_order=fit_order, snr_cut=None),
    )
    assert fit is not None
    assert fit.aic == np.inf  # correction undefined here, not a real preference
    model = fit.stokes_i_model_func(freq_arr_hz / ref_freq_hz, *np.asarray(fit.popt))
    assert np.isfinite(model).all()
    if fit_order > 0:  # order 0 is a constant, it cannot follow the slope
        np.testing.assert_allclose(model, stokes_i, rtol=1e-3)


def test_all_unscoreable_orders_pick_the_fewest_parameters() -> None:
    """Every order unscoreable must not warn its way out of the comparison."""
    n_param = np.array([1, 2, 3])
    best_aic, best_n, best_idx = best_aic_func(np.full(3, np.inf), n_param)
    assert best_n == 1
    assert best_idx == 0
    assert not np.isfinite(best_aic)

    # A finite winner still wins, and an unscoreable order never beats it.
    best_aic, best_n, _ = best_aic_func(np.array([10.0, np.inf, np.inf]), n_param)
    assert best_aic == 10.0
    assert best_n == 1


def test_shortest_fittable_spectrum_picks_a_lower_order() -> None:
    """An undefined top-order AIC makes the dynamic fit take a real one instead."""
    freq_arr_hz = np.linspace(800e6, 1800e6, 4)
    ref_freq_hz = float(np.median(freq_arr_hz))
    stokes_i = 2.0 * (freq_arr_hz / ref_freq_hz) ** -0.8

    fit = fit_stokes_i_model(
        freq_arr_hz,
        ref_freq_hz,
        stokes_i,
        np.full_like(stokes_i, 1e-3),
        options=StokesIFitOptions(fit_order=-2, snr_cut=None),
    )
    assert fit is not None
    assert np.isfinite(fit.aic)
    assert len(np.asarray(fit.popt)) < 3  # order 2 would need 4 samples to score


def test_pixel_with_barely_enough_channels_fits() -> None:
    """A pixel at exactly `fit_order + 2` finite channels must not take the chunk down."""
    rng = np.random.default_rng(20260831)
    n_freq, ny, nx = 32, 2, 2
    freq = np.linspace(800e6, 1800e6, n_freq)
    stokes_i = np.broadcast_to(
        (freq / freq.mean())[:, None, None] ** -0.8, (n_freq, ny, nx)
    ).copy()
    stokes_i[4:, 0, 0] = np.nan  # 4 finite channels left, fit_order 2 needs 4
    q = rng.normal(0, 0.02, (n_freq, ny, nx))
    u = rng.normal(0, 0.02, (n_freq, ny, nx))

    result = rmsynth_3d(
        da.from_array(q, chunks=(n_freq, ny, nx)),
        da.from_array(u, chunks=(n_freq, ny, nx)),
        freq,
        stokes_i=da.from_array(stokes_i, chunks=(n_freq, ny, nx)),
        stokes_i_error=np.full(n_freq, 1e-3),
        fit_order=2,
        d_phi_radm2=D_PHI_RADM2,
        weight_type="uniform",
    )
    model = np.asarray(require(result.stokes_i_model_cube).compute())
    alpha = np.asarray(require(result.stokes_i_alpha_map).compute())

    assert np.isfinite(model).all()
    assert np.isfinite(alpha).all()
    # The short pixel is fitted from its 4 good channels, not flattened.
    np.testing.assert_allclose(model[:4, 0, 0], stokes_i[:4, 0, 0], rtol=1e-3)


def test_bad_channel_does_not_corrupt_the_3d_alpha_map(
    chunked: Callable[..., da.Array],
) -> None:
    """One bad channel in the cube must not bend every pixel's fitted model."""
    cube = make_stokes_i_cube(ny=3, nx=4, alpha=-0.8, noise=0.005)
    stokes_i = cube.stokes_i.copy()
    stokes_i[30] *= 5.0  # a whole bad channel plane, as RFI arrives
    error_arr = np.full(cube.freq_arr_hz.size, 0.005)

    common: dict[str, Any] = {
        "d_phi_radm2": D_PHI_RADM2,
        "weight_type": "uniform",
        "stokes_i": chunked(stokes_i),
        "stokes_i_error": error_arr,
        "stokes_i_snr_cut": None,
    }
    robust = rmsynth_3d(
        chunked(cube.stokes_q), chunked(cube.stokes_u), cube.freq_arr_hz, **common
    )
    plain = rmsynth_3d(
        chunked(cube.stokes_q),
        chunked(cube.stokes_u),
        cube.freq_arr_hz,
        stokes_i_robust_loss="linear",
        **common,
    )

    robust_alpha = np.asarray(require(robust.stokes_i_alpha_map).compute())
    plain_alpha = np.asarray(require(plain.stokes_i_alpha_map).compute())

    # Both "succeed": the plain fit is simply wrong, which is the whole problem.
    assert np.isfinite(robust_alpha).all()
    assert np.isfinite(plain_alpha).all()

    np.testing.assert_allclose(robust_alpha, -0.8, atol=0.05)
    assert np.abs(plain_alpha - (-0.8)).max() > 0.15


def test_stokes_i_robust_options_reach_the_fit(
    chunked: Callable[..., da.Array],
) -> None:
    """The 3D keywords reach `StokesIFitOptions`, so one over-trusted channel cannot bend the fit."""
    cube = make_stokes_i_cube(ny=2, nx=2, alpha=-0.8, noise=0.005)
    stokes_i = cube.stokes_i.copy()
    stokes_i[30] += 5 * 0.005
    error_cube = np.full_like(stokes_i, 0.005)
    error_cube[30] = 0.005 / 1000  # over-trusted channel, every pixel

    common: dict[str, Any] = {
        "d_phi_radm2": D_PHI_RADM2,
        "weight_type": "uniform",
        "stokes_i": chunked(stokes_i),
        "stokes_i_error": chunked(error_cube),
        "stokes_i_snr_cut": None,
    }
    robust = rmsynth_3d(
        chunked(cube.stokes_q), chunked(cube.stokes_u), cube.freq_arr_hz, **common
    )
    plain = rmsynth_3d(
        chunked(cube.stokes_q),
        chunked(cube.stokes_u),
        cube.freq_arr_hz,
        stokes_i_robust_loss="linear",
        stokes_i_f_scale=3.0,
        **common,
    )

    robust_alpha = np.asarray(require(robust.stokes_i_alpha_map).compute())
    plain_alpha = np.asarray(require(plain.stokes_i_alpha_map).compute())
    np.testing.assert_allclose(robust_alpha, -0.8, atol=0.05)
    assert np.abs(plain_alpha - (-0.8)).max() > np.abs(robust_alpha - (-0.8)).max()


@pytest.mark.parametrize(
    ("mean_flux", "expected"),
    [
        pytest.param(0.4, 0.4, id="usable-mean"),
        pytest.param(1e-6, 1e-6, id="tiny-but-usable"),
        pytest.param(0.0, 1.0, id="zero"),
        pytest.param(-0.2, 1.0, id="negative"),
        pytest.param(5e-324, 1.0, id="too-small"),
        pytest.param(np.nan, 1.0, id="nan"),
    ],
)
def test_flat_model_value(mean_flux: float, expected: float) -> None:
    assert flat_model_value(mean_flux) == expected


def test_unfitted_pixels_report_no_reference_flux(
    chunked: Callable[..., da.Array],
) -> None:
    """A pixel below the SNR cut reports no flux."""
    faint = [(0, 0), (2, 3)]
    q, u, i_obs, err, freq = cube_with_faint_pixels(faint)
    common: dict[str, Any] = {
        "d_phi_radm2": D_PHI_RADM2,
        "weight_type": "uniform",
        "phi_max_radm2": 200.0,
    }
    result = rmsynth_3d(
        chunked(q),
        chunked(u),
        freq,
        stokes_i=chunked(i_obs),
        stokes_i_error=chunked(err),
        stokes_i_snr_cut=5.0,
        **common,
    )
    ref_flux = np.asarray(require(result.stokes_i_ref_flux_map).compute())

    faint_mask = np.zeros(ref_flux.shape, dtype=bool)
    for j, i in faint:
        faint_mask[j, i] = True
    assert np.isnan(ref_flux[faint_mask]).all()
    assert np.isfinite(ref_flux[~faint_mask]).all()
    assert (ref_flux[~faint_mask] > 0).all()


def test_negative_stokes_i_is_blanked(chunked: Callable[..., da.Array]) -> None:
    """A negative pixel must not export its mean as a flux."""
    cube = make_stokes_i_cube(ny=2, nx=2, alpha=-0.8, noise=0.01)
    stokes_i = cube.stokes_i.copy()
    stokes_i[:, 0, 0] = -stokes_i[:, 0, 0]  # a strong, negative pixel
    result = rmsynth_3d(
        chunked(cube.stokes_q),
        chunked(cube.stokes_u),
        cube.freq_arr_hz,
        stokes_i=chunked(stokes_i),
        stokes_i_error=np.full(cube.freq_arr_hz.size, 0.01),
        stokes_i_snr_cut=None,
        d_phi_radm2=D_PHI_RADM2,
        weight_type="uniform",
    )
    ref_flux = np.asarray(require(result.stokes_i_ref_flux_map).compute())
    assert np.isnan(ref_flux[0, 0])
    assert np.isfinite(ref_flux[1:]).all()
    assert_only_blanked(result, [(0, 0)])


def noise_per_pixel(result: RMSynth3DResults) -> tuple[NDArray[Any], NDArray[Any]]:
    """The 3D theoretical Q and U noise maps, computed."""
    noise = result.theoretical_noise
    return (
        np.asarray(da.asarray(noise.fdf_q_noise).compute()),
        np.asarray(da.asarray(noise.fdf_u_noise).compute()),
    )


def test_3d_matches_1d_with_q_u_errors_and_a_model_error(
    chunked: Callable[..., da.Array],
) -> None:
    """Separate Q and U errors, and a supplied model with its error, give the
    FDF and the Q and U noise the 1D tools give, pixel by pixel."""
    cube = make_stokes_i_cube(alpha=-0.9, noise=1e-3)
    ny, nx = cube.rm_map.shape
    n_freq = cube.freq_arr_hz.size
    error = np.full(n_freq, 2e-3 + 3e-3j)
    model_error = np.full(n_freq, 4e-3)
    result = rmsynth_3d(
        chunked(cube.stokes_q),
        chunked(cube.stokes_u),
        cube.freq_arr_hz,
        # The weight 1D takes from the error: the mean of Q and U, squared
        weight_arr=np.full(n_freq, 1 / 2.5e-3**2),
        complex_pol_error=error,
        stokes_i_model=chunked(cube.stokes_i),
        stokes_i_model_error=model_error,
        d_phi_radm2=D_PHI_RADM2,
        stokes_i_weighting=None,
    )
    fdf_cube = result.fdf_dirty_cube.compute()
    q_noise, u_noise = noise_per_pixel(result)
    assert result.stokes_i_model_error_cube is not None
    np.testing.assert_allclose(
        result.stokes_i_model_error_cube.compute()[:, 0, 0], model_error
    )
    for j in range(ny):
        for i in range(nx):
            ref = run_rmsynth(
                freq_arr_hz=cube.freq_arr_hz,
                complex_pol_arr=cube.stokes_q[:, j, i] + 1j * cube.stokes_u[:, j, i],
                complex_pol_error=error,
                stokes_i_model_arr=cube.stokes_i[:, j, i],
                stokes_i_model_error=model_error,
                d_phi_radm2=D_PHI_RADM2,
                stokes_i_weighting=None,
            )
            np.testing.assert_allclose(
                fdf_cube[:, j, i], ref.fdf_arrs.fdf_dirty_complex_arr, atol=1e-10
            )
            assert q_noise[j, i] == pytest.approx(ref.fdf_parameters["fdf_q_noise"][0])
            assert u_noise[j, i] == pytest.approx(ref.fdf_parameters["fdf_u_noise"][0])


def test_fitted_model_error_reaches_the_3d_noise_as_in_1d(
    chunked: Callable[..., da.Array],
) -> None:
    cube = make_stokes_i_cube(ny=1, nx=2, alpha=-0.9, noise=2e-2)
    n_freq = cube.freq_arr_hz.size
    error = np.full(n_freq, 2e-2 + 2e-2j)
    kwargs: dict[str, Any] = {
        "d_phi_radm2": D_PHI_RADM2,
        "stokes_i_weighting": None,
        "fit_order": 1,
        "model_error": "linear",
    }
    result = rmsynth_3d(
        chunked(cube.stokes_q),
        chunked(cube.stokes_u),
        cube.freq_arr_hz,
        weight_arr=np.full(n_freq, 1 / 2e-2**2),
        stokes_i=chunked(cube.stokes_i),
        stokes_i_error=np.full(n_freq, 2e-2),
        stokes_i_snr_cut=None,
        **kwargs,
    )
    q_noise, _ = noise_per_pixel(result)
    for i in range(2):
        ref = run_rmsynth(
            freq_arr_hz=cube.freq_arr_hz,
            complex_pol_arr=cube.stokes_q[:, 0, i] + 1j * cube.stokes_u[:, 0, i],
            complex_pol_error=error,
            stokes_i_arr=cube.stokes_i[:, 0, i],
            stokes_i_error_arr=np.full(n_freq, 2e-2),
            **kwargs,
        )
        assert q_noise[0, i] == pytest.approx(
            ref.fdf_parameters["fdf_q_noise"][0], rel=1e-6
        )


def test_3d_fits_the_real_rmsf_as_1d(chunked: Callable[..., da.Array]) -> None:
    cube = make_stokes_i_cube(ny=1, nx=1)
    result = rmsynth_3d(
        chunked(cube.stokes_q),
        chunked(cube.stokes_u),
        cube.freq_arr_hz,
        d_phi_radm2=D_PHI_RADM2,
        do_fit_rmsf=True,
        do_fit_rmsf_real=True,
    )
    ref = run_rmsynth(
        freq_arr_hz=cube.freq_arr_hz,
        complex_pol_arr=cube.stokes_q[:, 0, 0] + 1j * cube.stokes_u[:, 0, 0],
        complex_pol_error=np.ones(cube.freq_arr_hz.size, dtype=complex) * (1 + 1j),
        d_phi_radm2=D_PHI_RADM2,
        do_fit_rmsf=True,
        do_fit_rmsf_real=True,
    )
    assert result.fwhm_rmsf_radm2 == pytest.approx(
        float(ref.fdf_parameters["fwhm_rmsf_radm2"][0])
    )


@pytest.mark.parametrize("fit_function", ["log", "linear"])
def test_reference_flux_is_exact_in_a_band_gap(
    fit_function: Literal["log", "linear"],
) -> None:
    """A fitted model gives its own value at a reference no channel is near, and
    none where the fit is skipped."""
    freq_arr_hz = np.concatenate(
        [np.linspace(800e6, 1000e6, 60), np.linspace(1300e6, 1800e6, 60)]
    )
    x = freq_arr_hz / 1100e6
    spectrum = x ** (-0.8 - np.log10(x)) if fit_function == "log" else x**2 - 3 * x + 4
    stokes_i = np.stack([spectrum, np.zeros_like(spectrum)], axis=1)[:, np.newaxis]
    cube = da.from_array(stokes_i, chunks=(-1, 1, 1))
    result = rmsynth_3d(
        0.1 * cube,
        0.1 * cube,
        freq_arr_hz,
        lam_sq_0_m2=float(freq_to_lambda2(1100e6)),
        stokes_i=cube,
        stokes_i_error=np.full(freq_arr_hz.size, 1e-3),
        fit_function=fit_function,
        fit_order=2,
        d_phi_radm2=D_PHI_RADM2,
        phi_max_radm2=100.0,
    )
    ref_flux = require(result.stokes_i_ref_flux_map).compute()[0]
    assert ref_flux[0] == pytest.approx(1.0 if fit_function == "log" else 2.0, rel=1e-4)
    assert np.isnan(ref_flux[1])


def cube_and_missing(
    case: str,
) -> tuple[StokesICube, NDArray[np.floating], NDArray[np.bool_]]:
    """A cube, its Stokes I with gaps, and the channels that has, all (n_freq, ny, nx).

    "everywhere" blanks the top of the band in every pixel, "one_pixel" in one.
    """
    cube = make_stokes_i_cube(ny=2, nx=2, noise=0.005)
    has_stokes_i = np.ones(cube.stokes_i.shape, dtype=bool)
    top = cube.freq_arr_hz > 900e6
    has_stokes_i[(top, *((slice(None),) * 2 if case == "everywhere" else (0, 1)))] = (
        False
    )
    return cube, np.where(has_stokes_i, cube.stokes_i, np.nan), has_stokes_i


@pytest.mark.parametrize("weight_type", ["variance", "uniform"])
@pytest.mark.parametrize("supplied_model", [False, True])
@pytest.mark.parametrize("do_fit_rmsf", [False, True])
@pytest.mark.parametrize("case", ["everywhere", "one_pixel"])
def test_channels_without_stokes_i_are_dropped_as_in_1d(
    case: str,
    do_fit_rmsf: bool,
    supplied_model: bool,
    weight_type: Literal["variance", "uniform"],
    chunked: Callable[..., da.Array],
) -> None:
    """Each pixel, and its clean, is what 1D gives the spectrum without the
    channels Stokes I lacks: with the shared RMSF when every pixel lacks them, and
    with its own when one does."""
    cube, stokes_i, has_stokes_i = cube_and_missing(case)
    error = np.full(cube.freq_arr_hz.size, 0.005)
    options: dict[str, Any] = {
        "phi_max_radm2": 600.0,
        "d_phi_radm2": 2.0,
        "do_fit_rmsf": do_fit_rmsf,
        "weight_type": weight_type,
        "stokes_i_weight_alpha": -0.8,
    }
    per_pixel: dict[str, Any] = (
        {} if case == "everywhere" else {"lam_sq_0_m2": "per_pixel"}
    )
    cube_i: dict[str, Any] = (
        {"stokes_i_model": chunked(stokes_i)}
        if supplied_model
        else {"stokes_i": chunked(stokes_i), "stokes_i_error": error}
    )
    synth = rmsynth_3d(
        chunked(cube.stokes_q),
        chunked(cube.stokes_u),
        cube.freq_arr_hz,
        weight_arr=error**-2,
        stokes_i_snr_cut=None,
        **cube_i,
        **per_pixel,
        **options,
    )
    clean = run_rmclean_from_synth_3d(synth)
    fdf, clean_fdf, lam_sq_0, noise, pa0_error, rm_error = dask.compute(
        synth.fdf_dirty_cube,
        clean.clean_fdf_cube,
        synth.lam_sq_0_map,
        synth.theoretical_noise.fdf_error_noise,
        clean.peak_pa0_error_map,
        clean.peak_rm_error_map,
    )
    for y, x in np.ndindex(2, 2):
        keep = has_stokes_i[:, y, x]
        spectrum = stokes_i[keep, y, x]
        one_i: dict[str, Any] = (
            {"stokes_i_model_arr": spectrum, "stokes_i_model_error": 0 * spectrum}
            if supplied_model
            else {"stokes_i_arr": spectrum, "stokes_i_error_arr": error[keep]}
        )
        one = run_rmsynth(
            cube.freq_arr_hz[keep],
            (cube.stokes_q + 1j * cube.stokes_u)[keep, y, x],
            error[keep] * (1 + 1j),
            **one_i,
            **options,
        )
        one_clean = run_rmclean_from_synth(one)
        params = one_clean.fdf_parameters
        for name, value in (
            ("lam_sq_0_m2", lam_sq_0[y, x]),
            ("fdf_error_noise", noise[y, x]),
            ("peak_pa0_fit_deg_error", pa0_error[y, x]),
            ("peak_rm_fit_error", rm_error[y, x]),
        ):
            assert value == pytest.approx(params[name].item(), rel=1e-5), name
        for cube_fdf, one_fdf in (
            (fdf, one.fdf_arrs.fdf_dirty_complex_arr),
            (clean_fdf, one_clean.fdf_arrs.fdf_clean_complex_arr),
        ):
            np.testing.assert_allclose(
                cube_fdf[:, y, x], one_fdf, rtol=1e-5, atol=1e-6 * np.abs(one_fdf).max()
            )


@pytest.mark.parametrize("case", ["everywhere", "weight_is_zero", "complete"])
def test_warns_once_of_planes_without_stokes_i(
    case: str, caplog: pytest.LogCaptureFixture, chunked: Callable[..., da.Array]
) -> None:
    """Only for a channel no pixel has Stokes I in, and not one already flagged."""
    cube, stokes_i, has_stokes_i = cube_and_missing("everywhere")
    has_plane = has_stokes_i[:, 0, 0]
    with caplog.at_level(logging.WARNING, logger="rm-lite"):
        rmsynth_3d(
            chunked(cube.stokes_q),
            chunked(cube.stokes_u),
            cube.freq_arr_hz,
            weight_arr=has_plane.astype(float) if case == "weight_is_zero" else None,
            stokes_i=chunked(cube.stokes_i if case == "complete" else stokes_i),
            stokes_i_snr_cut=None,
        )
    messages = [m for m in caplog.messages if "without finite Stokes I" in m]
    assert len(messages) == (case == "everywhere")
    if messages:
        assert f"{(~has_plane).sum()} of {has_plane.size} channels" in messages[0]
