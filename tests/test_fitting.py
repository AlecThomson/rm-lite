"""Tests for the compiled Stokes I fit, against scipy's curve_fit and the
per-pixel Python fit."""

from __future__ import annotations

import logging
from collections.abc import Callable
from importlib import resources
from pathlib import Path
from typing import Any, Literal, TypeAlias

import numpy as np
import pytest
from astropy.stats import akaike_info_criterion_lsq
from numpy.typing import ArrayLike
from rm_lite.utils import fitting
from rm_lite.utils.fitting import (
    FitResult,
    FitStatus,
    SpectraFitOptions,
    StokesIFitOptions,
    StokesISpectra,
    dynamic_fit,
    fit_stokes_i_model,
    fit_stokes_i_spectra,
    interp_model_flux,
    spectrum_power_law_index,
    static_fit,
)
from rm_lite.utils.lmfit_numba import (
    ModelSettings,
    _robust_cost,
    _solve_normal,
    lm_fit,
)
from scipy import stats

pytestmark = [
    pytest.mark.filterwarnings("ignore::scipy.optimize.OptimizeWarning"),
    # Uncompiled (NUMBA_DISABLE_JIT), NumPy warns where a trial step overflows
    # (and then multiplies inf by 0), which compiled code does silently and
    # lm_fit then rejects
    pytest.mark.filterwarnings("ignore:overflow encountered:RuntimeWarning"),
    pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning"),
]


def random_spectrum(
    rng: np.random.Generator,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """A curved power law with noise (sometimes flat), sometimes with outlying
    channels"""
    n_chan = int(rng.choice([36, 96, 288]))
    freq_arr_hz = np.linspace(0.8e9, 1.088e9, n_chan)
    ref_freq_hz = float(np.mean(freq_arr_hz))
    x_arr = freq_arr_hz / ref_freq_hz
    flux = 10 ** rng.uniform(-3, 0)
    alpha, beta = rng.normal(-0.7, 0.3), rng.normal(0, 0.5)
    if rng.random() < 0.2:
        alpha = beta = 0.0
    error_arr = np.full(n_chan, flux / 10 ** rng.uniform(0.5, 2.5))
    stokes_i_arr = flux * x_arr ** (alpha + beta * np.log10(x_arr))
    stokes_i_arr += rng.normal(size=n_chan) * error_arr
    if rng.random() < 0.2:
        bad = rng.random(n_chan) < 0.03
        stokes_i_arr[bad] += rng.normal(0, 20, bad.sum()) * error_arr[bad]
    return freq_arr_hz, ref_freq_hz, stokes_i_arr, error_arr


MonkeyPatcher: TypeAlias = Callable[[pytest.MonkeyPatch], None]


def assert_within_sigma(
    got: ArrayLike, expected: ArrayLike, pcov: ArrayLike, err_msg: str = ""
) -> None:
    """Parameters within 1e-2 of each reference parameter's error"""
    np.testing.assert_array_less(
        np.abs(np.asarray(got) - np.asarray(expected)),
        1e-2 * np.sqrt(np.diag(pcov)) + 1e-300,
        err_msg=err_msg,
    )


def fit_cost(
    freq_arr_hz: np.ndarray,
    ref_freq_hz: float,
    stokes_i_arr: np.ndarray,
    error_arr: np.ndarray,
    fit_function: Literal["log", "linear"],
    robust_loss: Literal["cauchy", "linear"],
) -> Callable[[ArrayLike], float]:
    """The cost `static_fit` minimises, as a function of the parameters"""
    weights = fitting._fit_weights(
        error_arr, fitting._model_settings(fit_function, robust_loss, 3.0)
    )
    settings, sigma = weights.settings, weights.sigma
    x_arr = freq_arr_hz / ref_freq_hz
    basis = np.log10(x_arr) if fit_function == "log" else x_arr

    def cost(popt: ArrayLike) -> float:
        params = np.asarray(popt, dtype=np.float64)
        return float(_robust_cost(params, basis, stokes_i_arr, sigma, settings).cost)

    return cost


@pytest.mark.parametrize("fit_function", ["log", "linear"])
@pytest.mark.parametrize("robust_loss", ["cauchy", "linear"])
def test_compiled_fit_matches_scipy(
    fit_function: Literal["log", "linear"],
    robust_loss: Literal["cauchy", "linear"],
    monkeypatch: pytest.MonkeyPatch,
    scipy_fits_only: MonkeyPatcher,
) -> None:
    """Same optimum and errors as curve_fit, to well within each parameter's
    uncertainty (or scipy's own fit, where the compiled one leaves it). Where
    they part, scipy stopped short: the compiled fit has the lower cost."""
    rng = np.random.default_rng([ord(c) for c in fit_function + robust_loss])
    for spec in range(100):
        freq_arr_hz, ref_freq_hz, stokes_i_arr, error_arr = random_spectrum(rng)
        args = (freq_arr_hz, ref_freq_hz, stokes_i_arr, error_arr)
        # Above order 3 scipy's own polynomial fit strays from the optimum (see
        # the next test)
        order = int(rng.integers(0, 6 if fit_function == "log" else 4))
        compiled = static_fit(*args, order, fit_function, robust_loss)
        with monkeypatch.context() as patch:
            scipy_fits_only(patch)
            reference = static_fit(*args, order, fit_function, robust_loss)
        msg = f"spectrum {spec}"
        np.testing.assert_allclose(
            np.sqrt(np.diag(compiled.pcov)),
            np.sqrt(np.diag(reference.pcov)),
            rtol=1e-3,
            atol=1e-300,
            err_msg=msg,
        )
        cost = fit_cost(*args, fit_function, robust_loss)
        if cost(compiled.popt) > cost(reference.popt):
            assert_within_sigma(compiled.popt, reference.popt, reference.pcov, msg)
            assert compiled.aic == pytest.approx(reference.aic, abs=1e-3), msg
        else:
            # Well inside the 2 that tells orders apart
            assert compiled.aic == pytest.approx(reference.aic, abs=0.1), msg


def test_compiled_polynomial_fit_is_the_least_squares_solution() -> None:
    """With a linear loss the polynomial fit is linear least squares, so its
    optimum is exact, up to order 5 where curve_fit misses it by up to 0.6 sigma"""
    rng = np.random.default_rng(13)
    n_unbounded = n_compiled = 0
    for spec in range(100):
        freq_arr_hz, ref_freq_hz, stokes_i_arr, error_arr = random_spectrum(rng)
        x_arr = freq_arr_hz / ref_freq_hz
        order = int(rng.integers(0, 6))
        design = np.vander(x_arr, order + 1, increasing=True) / error_arr[:, None]
        norm = np.linalg.norm(design, axis=0)
        exact = np.linalg.lstsq(design / norm, stokes_i_arr / error_arr, rcond=None)[0]
        if exact[0] <= 0:
            continue  # beyond the c0 >= 0 bound, so scipy's to fit
        n_unbounded += 1
        popt, pcov, converged = lm_fit(
            x_arr,
            stokes_i_arr,
            error_arr,
            np.r_[max(stokes_i_arr.mean(), 0.0), np.zeros(order)],
            ModelSettings(log_model=False, f_scale=0.0),
        )
        if converged:
            n_compiled += 1
            np.testing.assert_array_less(
                np.abs(popt - exact / norm),
                1e-4 * np.sqrt(np.diag(pcov)),
                err_msg=f"spectrum {spec}",
            )
    # The rest are high orders whose path crosses the bound on the way to an
    # optimum inside it, which scipy's bounded solver handles
    assert n_compiled >= 0.85 * n_unbounded


def test_compiled_fit_handles_the_default_fit() -> None:
    """The default fit (log, order 2, Cauchy) of a curved power law is
    compiled, not left to scipy, for nearly every spectrum."""
    rng = np.random.default_rng(3)
    n_spectra, n_compiled = 200, 0
    for _ in range(n_spectra):
        freq_arr_hz, ref_freq_hz, stokes_i_arr, error_arr = random_spectrum(rng)
        n_compiled += lm_fit(
            freq_arr_hz / ref_freq_hz,
            stokes_i_arr,
            error_arr,
            np.array([max(stokes_i_arr.mean(), 0.0), 0.0, 0.0]),
            ModelSettings(log_model=True, f_scale=3.0),
        )[2]
    assert n_compiled >= 0.98 * n_spectra


@pytest.mark.parametrize("fit_function", ["log", "linear"])
def test_compiled_fit_keeps_a_flat_model(
    fit_function: Literal["log", "linear"],
) -> None:
    """A flat model of a steep spectrum misses most channels by more than
    `f_scale`, yet the compiled fit keeps it rather than leaving it to scipy"""
    rng = np.random.default_rng(17)
    freq_arr_hz = np.geomspace(150e6, 1760e6, 3597)
    for _ in range(20):
        error_arr = np.full(freq_arr_hz.size, 1e-4)
        stokes_i_arr = 10 ** rng.uniform(-3, -1.5) * (freq_arr_hz / 1e9) ** rng.normal(
            -0.7, 0.3
        ) + rng.normal(0, 1e-4, freq_arr_hz.size)
        x_arr = freq_arr_hz / np.median(freq_arr_hz)
        fit = lm_fit(
            x_arr,
            stokes_i_arr,
            error_arr,
            np.array([max(stokes_i_arr.mean(), 0.0)]),
            ModelSettings(log_model=fit_function == "log", f_scale=3.0),
        )
        assert fit.converged
        assert np.isfinite(fit.pcov).all()


def test_compiled_flat_fit_leaves_a_negative_flux_to_scipy() -> None:
    """A flat model whose Cauchy fit lands below the flux >= 0 bound is left to
    scipy, whose solver keeps to the bound"""
    rng = np.random.default_rng(23)
    x_arr = np.linspace(0.8, 1.2, 96)
    error_arr = np.full(x_arr.size, 1e-3)
    stokes_i_arr = rng.normal(-0.05, 1e-3, x_arr.size)
    fit = lm_fit(
        x_arr,
        stokes_i_arr,
        error_arr,
        np.array([0.01]),
        ModelSettings(log_model=False, f_scale=3.0),
    )
    assert not fit.converged
    assert fit.popt[0] <= 0


def test_dynamic_fit_picks_the_same_order(
    monkeypatch: pytest.MonkeyPatch, scipy_fits_only: MonkeyPatcher
) -> None:
    """A dynamic-order fit picks scipy's order, with scipy's parameters"""
    rng = np.random.default_rng(7)
    for spec in range(40):
        args = random_spectrum(rng)
        compiled = dynamic_fit(*args, fit_order=3)
        with monkeypatch.context() as patch:
            scipy_fits_only(patch)
            reference = dynamic_fit(*args, fit_order=3)
        assert np.size(compiled.popt) == np.size(reference.popt), f"spectrum {spec}"
        assert_within_sigma(
            compiled.popt, reference.popt, reference.pcov, f"spectrum {spec}"
        )


def test_dynamic_orders_stay_compiled() -> None:
    """A dynamic-order fit stays compiled even where a low order does not
    converge (a flat model of a curved spectrum leaves many channels past
    f_scale), as long as that order loses"""
    rng = np.random.default_rng(17)
    n_freq, n_spec = 96, 100
    freq_arr_hz = np.linspace(0.8e9, 1.088e9, n_freq)
    x_arr = freq_arr_hz / np.mean(freq_arr_hz)
    flux = 10 ** rng.uniform(-2, 0, (n_spec, 1))
    alpha, beta = rng.normal(-0.7, 0.3, (n_spec, 1)), rng.normal(0, 0.5, (n_spec, 1))
    error = flux / 10 ** rng.uniform(1, 2.5, (n_spec, 1))
    i_rows = flux * x_arr ** (alpha + beta * np.log10(x_arr))
    i_rows += rng.normal(size=i_rows.shape) * error
    fit = fit_stokes_i_spectra(
        StokesISpectra(
            i_rows=i_rows,
            err_rows=np.ascontiguousarray(np.broadcast_to(error, i_rows.shape)),
            freq_arr_hz=freq_arr_hz,
            ref_freq_hz=np.full(n_spec, np.mean(freq_arr_hz)),
        ),
        SpectraFitOptions(
            fit_order=-3,
            model=ModelSettings(log_model=True, f_scale=3.0),
            snr_cut=-np.inf,
            model_floor_sigma=1.0,
        ),
    )
    assert np.mean(fit.status == FitStatus.FITTED) >= 0.95


def test_compiled_fit_leaves_a_bounded_fit_to_scipy() -> None:
    """A negative spectrum puts p0 on its >= 0 bound: scipy's to handle"""
    x_arr = np.linspace(0.8, 1.2, 50)
    popt, _, converged = lm_fit(
        x_arr,
        -np.ones(50),
        np.full(50, 0.1),
        np.zeros(3),
        ModelSettings(log_model=True, f_scale=3.0),
    )
    assert not converged
    assert popt[0] == 0.0


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("name", ["bad_fit", "overflow"])
def test_real_spectra_fit_as_scipy(
    name: str, monkeypatch: pytest.MonkeyPatch, scipy_fits_only: MonkeyPatcher
) -> None:
    """Real Stokes I spectra that once broke the fit"""
    data_path = Path(str(resources.files("rm_lite.data.tests")))
    stokes_i_arr = np.load(data_path / f"stokes_i_arr_{name}.npy")
    error_arr = np.load(data_path / "stokes_i_error_arr_bad.npy")
    freq_arr_hz = np.linspace(1116.0237779633926, 3116.97610232475, len(stokes_i_arr))
    args = (
        freq_arr_hz * 1e6,
        float(np.mean(freq_arr_hz)) * 1e6,
        stokes_i_arr,
        error_arr,
    )
    options = StokesIFitOptions(fit_order=-5, snr_cut=None)
    compiled = fit_stokes_i_model(*args, options=options)
    with monkeypatch.context() as patch:
        scipy_fits_only(patch)
        reference = fit_stokes_i_model(*args, options=options)
    assert compiled is not None
    assert reference is not None
    assert np.size(compiled.popt) == np.size(reference.popt)
    assert_within_sigma(compiled.popt, reference.popt, reference.pcov)


def test_model_functions_take_parameter_planes() -> None:
    """Coefficient planes broadcast against a frequency axis to give a cube"""
    rng = np.random.default_rng(5)
    x_arr = np.linspace(0.8, 1.2, 12)[:, None, None]
    flux, alpha, beta = rng.uniform(0.1, 1, (4, 5)), *rng.normal(size=(2, 4, 5))
    np.testing.assert_allclose(
        fitting.power_law(2)(x_arr, flux, alpha, beta),
        flux * x_arr ** (alpha + beta * np.log10(x_arr)),
    )
    np.testing.assert_allclose(
        fitting.polynomial(2)(x_arr, flux, alpha, beta),
        flux + alpha * x_arr + beta * x_arr**2,
    )


@pytest.mark.parametrize("fit_function", ["log", "linear"])
def test_model_samples_match_one_at_a_time(
    fit_function: Literal["log", "linear"], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Models and alphas for all samples at once are those of each sample"""
    rng = np.random.default_rng(11)
    freq_arr_hz, ref_freq_hz, stokes_i_arr, error_arr = random_spectrum(rng)
    fit = static_fit(freq_arr_hz, ref_freq_hz, stokes_i_arr, error_arr, 2, fit_function)
    x_arr = freq_arr_hz / ref_freq_hz
    params = rng.multivariate_normal(np.asarray(fit.popt), np.asarray(fit.pcov), 200)

    class FixedDraws:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def rvs(self, _size: int) -> np.ndarray:
            return params

    monkeypatch.setattr(stats, "multivariate_normal", FixedDraws)
    samples = fitting.draw_model_samples(fit, x_arr, 200)
    np.testing.assert_array_equal(
        samples, [fit.stokes_i_model_func(x_arr, *p) for p in params]
    )
    np.testing.assert_array_equal(
        fitting._alpha_at_ref(samples, freq_arr_hz, ref_freq_hz),
        [fitting._alpha_at_ref(s, freq_arr_hz, ref_freq_hz) for s in samples],
    )


@pytest.mark.parametrize(
    "options",
    [
        StokesIFitOptions(),
        StokesIFitOptions(fit_order=-3),
        StokesIFitOptions(fit_function="linear", robust_loss="linear"),
        StokesIFitOptions(fit_order=1, snr_cut=None, model_floor_sigma=0.0),
    ],
    ids=["default", "dynamic", "linear", "no-cut"],
)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_block_fit_matches_per_pixel_fit(
    options: StokesIFitOptions,
    dtype: type,
    monkeypatch: pytest.MonkeyPatch,
    python_block_fit: MonkeyPatcher,
) -> None:
    """The compiled block fit gives what fitting each pixel in Python does"""
    rng = np.random.default_rng(5)
    n_freq, cy, cx = 96, 6, 7
    freq_arr_hz = np.linspace(744e6, 1032e6, n_freq)
    x_arr = (freq_arr_hz / np.median(freq_arr_hz))[:, None, None]
    flux = 10 ** rng.uniform(-3, 0, (cy, cx))
    alpha, beta = rng.normal(-0.7, 0.3, (cy, cx)), rng.normal(0, 0.5, (cy, cx))
    i_block = flux * x_arr ** (alpha + beta * np.log10(x_arr))
    i_block += rng.normal(0, 1e-3, i_block.shape)
    i_block[rng.random(i_block.shape) < 0.02] = np.nan  # flagged channels
    i_block[:, 0, 0] = np.nan  # a blanked pixel
    i_block[rng.random(i_block.shape) < 0.01] += 0.05  # outliers
    i_block[:, 0, 1] = rng.normal(0, 1e-3, n_freq)  # noise only
    i_block[:, 1, 0] = 0.1 - 0.09 * freq_arr_hz / 900e6  # dips below zero
    i_block[::3, 1, 2] += 0.05  # a third of channels out: lm_fit leaves to scipy
    err_block = np.full(i_block.shape, 1e-3)
    err_block[:, 1, 1] = 0.0  # no errors given
    kwargs: dict[str, Any] = {
        "freq_arr_hz": freq_arr_hz,
        "ref_freq_hz": float(np.median(freq_arr_hz)),
        "err_1d": None,
        "fit_options": options,
        "log_level": logging.ERROR,
        "has_ref_block": True,
    }
    # A per-pixel reference frequency, as rmsynth_3d passes it
    blocks: tuple[np.ndarray, ...] = (
        i_block.astype(dtype),
        err_block.astype(dtype),
        rng.uniform(800e6, 950e6, (cy, cx)),
    )
    compiled = fitting._fit_stokes_i_block(*blocks, **kwargs)
    with monkeypatch.context() as patch:
        # Every pixel through the Python path, which still runs lm_fit first
        python_block_fit(patch)
        reference = fitting._fit_stokes_i_block(*blocks, **kwargs)
    np.testing.assert_array_equal(np.isnan(compiled), np.isnan(reference))
    assert np.isfinite(compiled).any()
    planes = fitting._block_planes(n_freq, abs(options.fit_order) + 1, False)
    np.testing.assert_array_equal(compiled[planes.order], reference[planes.order])
    for plane, rtol in (
        (planes.model, 1e-5),
        (planes.alpha, 1e-4),
        (planes.coeff, 1e-4),
        (planes.coeff_error, 1e-3),
    ):
        np.testing.assert_allclose(
            compiled[plane], reference[plane], rtol=rtol, atol=1e-6, equal_nan=True
        )


# Uncompiled, NumPy warns of the 0/0 the compiled code does silently
@pytest.mark.filterwarnings("ignore:divide by zero encountered:RuntimeWarning")
@pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")
def test_a_repeated_end_channel_gives_a_finite_alpha() -> None:
    """Two channels at the same frequency make an end slope 0/0, which must not
    stop the block, fitted or with a model supplied"""
    n_freq, cy, cx = 64, 2, 3
    freq_arr_hz = np.linspace(744e6, 1032e6, n_freq)
    freq_arr_hz[-1] = freq_arr_hz[-2]
    ref_freq_hz = float(np.median(freq_arr_hz))
    x_arr = (freq_arr_hz / ref_freq_hz)[:, None, None]
    i_block = np.broadcast_to(x_arr**-0.7, (n_freq, cy, cx)).copy()
    i_block += np.random.default_rng(1).normal(0, 1e-3, i_block.shape)
    planes = fitting._block_planes(n_freq, 3, False)
    fitted = fitting._fit_stokes_i_block(
        i_block,
        np.full(i_block.shape, 1e-3),
        freq_arr_hz=freq_arr_hz,
        ref_freq_hz=ref_freq_hz,
        err_1d=None,
        fit_options=StokesIFitOptions(),
        log_level=logging.ERROR,
    )
    np.testing.assert_allclose(fitted[planes.alpha], -0.7, atol=0.02)
    supplied = fitting.alpha_from_model_block(
        np.broadcast_to(x_arr**-0.7, i_block.shape), freq_arr_hz, ref_freq_hz
    )
    np.testing.assert_allclose(supplied, -0.7, atol=1e-6)


def test_spectral_index_needs_two_channels() -> None:
    with pytest.raises(ValueError, match="two channels"):
        fitting._alpha_at_ref(np.ones(1), np.ones(1), 1.0)


def test_static_fit_rejects_other_losses() -> None:
    """A loss the fit does not have raises, as `StokesIFitOptions` does"""
    freq_arr_hz, ref_freq_hz, stokes_i_arr, error_arr = random_spectrum(
        np.random.default_rng(2)
    )
    with pytest.raises(ValueError, match="robust_loss"):
        static_fit(
            freq_arr_hz,
            ref_freq_hz,
            stokes_i_arr,
            error_arr,
            robust_loss="huber",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("fit", [static_fit, dynamic_fit])
@pytest.mark.parametrize("weighted", [True, False])
def test_read_only_arrays_fit_as_writable_ones(
    fit: Callable[..., FitResult], weighted: bool
) -> None:
    """Read-only arrays, as polars and memory maps give, fit the same"""
    freq_arr_hz, ref_freq_hz, stokes_i_arr, error_arr = random_spectrum(
        np.random.default_rng(7)
    )
    if not weighted:
        error_arr = np.zeros_like(error_arr)
    args = (freq_arr_hz, ref_freq_hz, stokes_i_arr, error_arr)
    writable = fit(*args, fit_order=3)
    for arr in (freq_arr_hz, stokes_i_arr, error_arr):
        arr.flags.writeable = False
    read_only = fit(*args, fit_order=3)
    np.testing.assert_allclose(np.asarray(read_only.popt), np.asarray(writable.popt))
    np.testing.assert_allclose(np.asarray(read_only.pcov), np.asarray(writable.pcov))


@pytest.mark.parametrize("weighted", [True, False])
def test_whole_number_f_scale_fits_as_a_float(weighted: bool) -> None:
    """`f_scale=3` gives the same fit as `f_scale=3.0`"""
    freq_arr_hz, ref_freq_hz, stokes_i_arr, error_arr = random_spectrum(
        np.random.default_rng(7)
    )
    if not weighted:
        error_arr = np.zeros_like(error_arr)
    args = (freq_arr_hz, ref_freq_hz, stokes_i_arr, error_arr)
    whole, exact = static_fit(*args, f_scale=3), static_fit(*args, f_scale=3.0)
    np.testing.assert_allclose(np.asarray(whole.popt), np.asarray(exact.popt))
    np.testing.assert_allclose(np.asarray(whole.pcov), np.asarray(exact.pcov))


@pytest.mark.parametrize("n_samples", [5, 30, 400])
def test_aic_lsq_is_astropys(n_samples: int) -> None:
    for n_params in (1, 3):
        np.testing.assert_allclose(
            fitting.aic_lsq(2.5, n_params, n_samples),
            akaike_info_criterion_lsq(2.5, n_params, n_samples),
        )


def test_unscoreable_orders_fall_back_to_the_fewest_parameters() -> None:
    """At the minimum channel count the AICc correction diverges, so no order
    can be scored, and Occam's rule keeps the fewest parameters"""
    assert fitting.aic_lsq(2.5, 3, 4) == np.inf
    aics = np.full(3, np.inf)
    assert fitting._best_aic_index(aics, np.array([3, 1, 2])) == 1


@pytest.mark.parametrize("fit_function", ["log", "linear"])
def test_model_jacobian_matches_finite_differences(
    fit_function: Literal["log", "linear"],
) -> None:
    """The analytic Jacobian is the model's derivative in each parameter"""
    rng = np.random.default_rng(3)
    freq_arr_hz, ref_freq_hz, stokes_i_arr, error_arr = random_spectrum(rng)
    fit = static_fit(freq_arr_hz, ref_freq_hz, stokes_i_arr, error_arr, 2, fit_function)
    x_arr = freq_arr_hz / ref_freq_hz
    popt = np.asarray(fit.popt, dtype=np.float64)
    jacobian = fitting.model_jacobian(popt, x_arr, fit_function == "log")

    step = 1e-5 * np.maximum(np.abs(popt), 1e-3)
    for k in range(popt.size):
        shift = np.zeros_like(popt)
        shift[k] = step[k]
        numeric = (
            fit.stokes_i_model_func(x_arr, *(popt + shift))
            - fit.stokes_i_model_func(x_arr, *(popt - shift))
        ) / (2 * step[k])
        # atol for round-off where a column crosses zero
        np.testing.assert_allclose(
            jacobian[:, k], numeric, rtol=1e-5, atol=1e-6 * np.abs(numeric).max()
        )


@pytest.mark.parametrize("fit_function", ["log", "linear"])
def test_linear_alpha_error_matches_finite_differences(
    fit_function: Literal["log", "linear"],
) -> None:
    """The linear alpha error is sqrt(g C g^T) with g the numerical gradient of
    the spectral index in the parameters"""
    rng = np.random.default_rng(5)
    freq_arr_hz, ref_freq_hz, stokes_i_arr, error_arr = random_spectrum(rng)
    fit = static_fit(freq_arr_hz, ref_freq_hz, stokes_i_arr, error_arr, 2, fit_function)
    x_arr = freq_arr_hz / ref_freq_hz
    popt = np.asarray(fit.popt, dtype=np.float64)

    def alpha(params: np.ndarray) -> float:
        model = fit.stokes_i_model_func(x_arr, *params)
        return float(fitting._alpha_at_ref(model, freq_arr_hz, ref_freq_hz))

    step = 1e-6 * np.maximum(np.abs(popt), 1e-3)
    gradient = np.empty_like(popt)
    for k in range(popt.size):
        shift = np.zeros_like(popt)
        shift[k] = step[k]
        gradient[k] = (alpha(popt + shift) - alpha(popt - shift)) / (2 * step[k])
    expected = np.sqrt(gradient @ np.asarray(fit.pcov) @ gradient)

    assert np.isclose(
        fitting.linear_alpha_error(
            fit, freq_arr_hz, ref_freq_hz, fit_function == "log"
        ),
        expected,
        rtol=1e-4,
    )


def test_half_spread_is_one_sigma() -> None:
    """Half the 16th to 84th percentile range of Gaussian samples is sigma"""
    samples = np.random.default_rng(0).normal(0.0, 2.0, (200_000, 3))
    np.testing.assert_allclose(fitting._half_spread(samples), 2.0, rtol=0.02)


def test_model_error_option_is_checked() -> None:
    """An unknown model_error is refused"""
    with pytest.raises(ValueError, match="model_error"):
        StokesIFitOptions(model_error="bootstrap")  # type: ignore[arg-type]


@pytest.mark.parametrize("step", [1, -1])
def test_interp_model_flux(step: int) -> None:
    """A power law is exact across a gap, in either channel order; a model that
    goes negative is interpolated linearly, and a blank one gives NaN."""
    freq_arr_hz = np.array([0.8e9, 0.9e9, 1.4e9, 1.5e9])[::step]
    model_arr = (freq_arr_hz / 1e9) ** -1.1
    assert interp_model_flux(1.1e9, freq_arr_hz, model_arr) == pytest.approx(1.1**-1.1)
    crossing = freq_arr_hz / 1e9 - 1
    assert interp_model_flux(1.1e9, freq_arr_hz, crossing) == pytest.approx(0.1)
    assert np.isnan(interp_model_flux(1.1e9, freq_arr_hz, np.full(4, np.nan)))


@pytest.mark.parametrize("n_param", [1, 2, 3, 5])
def test_solve_normal_matches_numpy(n_param: int) -> None:
    rng = np.random.default_rng(n_param)
    jac = rng.normal(size=(30, n_param))
    hess, grad = jac.T @ jac, rng.normal(size=n_param)
    np.testing.assert_allclose(
        _solve_normal(hess, grad), np.linalg.solve(hess, grad), rtol=1e-10
    )


def test_solve_normal_takes_pinv_where_singular() -> None:
    """Two equal columns, and one of zeros, give the least-norm step"""
    jac = np.random.default_rng(0).normal(size=(30, 4))
    jac[:, 2], jac[:, 3] = jac[:, 1], 0.0
    hess, grad = jac.T @ jac, jac.T @ np.ones(30)
    np.testing.assert_allclose(
        _solve_normal(hess, grad), np.linalg.pinv(hess) @ grad, atol=1e-12
    )


@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("f_scale", [3, 3.0])
def test_power_law_index_block_matches_one_at_a_time(
    weighted: bool, f_scale: float
) -> None:
    """Every pixel of a block has `spectrum_power_law_index`'s index, with some
    channels flagged, and one pixel blank, faint, or too flagged to fit"""
    rng = np.random.default_rng(11)
    freq_arr_hz = np.linspace(0.8e9, 1.088e9, 36)
    alpha = rng.normal(-0.7, 0.5, size=(3, 4))
    i_block = 0.1 * (freq_arr_hz[:, None, None] / 0.94e9) ** alpha
    err_block = np.full(i_block.shape, 1e-3 if weighted else 0.0)
    i_block += rng.normal(0, 1e-3, i_block.shape)
    i_block[rng.random(i_block.shape) < 0.05] = np.nan
    i_block[:, 0, 0] = np.nan
    i_block[2:, 0, 1] = np.nan
    if weighted:
        i_block[:, 0, 2] = rng.normal(0, 1e-3, 36)
    freq_arr_hz.flags.writeable = False
    options = StokesIFitOptions(f_scale=f_scale, snr_cut=5.0 if weighted else None)
    result = fitting._power_law_index_block(i_block, err_block, freq_arr_hz, options)
    assert np.isnan(result[0, 0])
    assert result[0, 1] == 0
    assert np.isnan(result[0, 2]) == weighted
    for y, x in np.argwhere(np.isfinite(result) & (result != 0)):
        expected = spectrum_power_law_index(
            freq_arr_hz, i_block[:, y, x], err_block[:, y, x], options
        )
        assert result[y, x] == pytest.approx(expected, rel=1e-9)
    assert np.count_nonzero(np.isfinite(result)) == (10 if weighted else 11)
