"""Tests for the dask-chunked 3D RM-synthesis and RM-CLEAN tools."""

from __future__ import annotations

import importlib.util
import logging
import time
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import dafits.zarr
import dask.array as da
import numpy as np
import pytest
import rm_lite.tools_3d.rmclean as rmclean3d_mod
import rm_lite.tools_3d.rmsynth as rmsynth3d_mod
import rm_lite.utils.clean as clean_mod
import zarr
from astropy.io import fits
from astropy.io.fits import Header
from dask.base import compute
from numpy.typing import NDArray
from rm_lite.tools_1d.rmclean import (
    run_rmclean_from_synth as run_rmclean_from_synth_1d,
)
from rm_lite.tools_1d.rmsynth import run_rmsynth
from rm_lite.tools_3d.rmclean import (
    RMClean3DResults,
    run_rmclean,
    run_rmclean_from_synth,
)
from rm_lite.tools_3d.rmsynth import (
    _freq_arr_hz,
    _match_chunks_to_fdf,
    _read_channel_planes,
    _read_cube,
    _read_image,
    rmsynth_3d,
    rmsynth_3d_from_fits,
    target_chunk_mb_for_worker,
)
from rm_lite.utils import fitting as fitting_mod
from rm_lite.utils.clean import RMCleanOptions, RMSynthArrays, rmclean
from rm_lite.utils.noise import estimate_channel_noise_mad
from rm_lite.utils.synthesis import (
    FDFOptions,
    WeightType,
    calc_faraday_moments,
    calc_faraday_peaks,
    compute_theoretical_noise,
    derotate_to,
    freq_to_lambda2,
    lambda2_to_freq,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

D_PHI_RADM2 = 1.0
MASK_THRESHOLD = 0.15
CLEAN_THRESHOLD = 0.03


class SyntheticCube(NamedTuple):
    freq_arr_hz: NDArray[np.floating]
    stokes_q: NDArray[np.floating]
    stokes_u: NDArray[np.floating]
    rm_map: NDArray[np.floating]
    pa_map: NDArray[np.floating]


@pytest.fixture
def synthetic_cube() -> SyntheticCube:
    """A small Stokes Q/U cube with a different RM/PA/noise draw per pixel."""
    rng = np.random.default_rng(2025)
    freq_arr_hz = (np.arange(744, 1032, 3) * 1e6).astype(np.float64)
    lambda_sq_arr_m2 = freq_to_lambda2(freq_arr_hz)
    ny, nx = 7, 9

    rm_map = rng.uniform(-150, 150, size=(ny, nx))
    pa_map = rng.uniform(0, 180, size=(ny, nx))
    frac_pol = 0.7

    stokes_q = np.zeros((freq_arr_hz.size, ny, nx))
    stokes_u = np.zeros((freq_arr_hz.size, ny, nx))
    for j in range(ny):
        for i in range(nx):
            angle = 2 * rm_map[j, i] * lambda_sq_arr_m2 + 2 * np.deg2rad(pa_map[j, i])
            stokes_q[:, j, i] = frac_pol * np.cos(angle)
            stokes_u[:, j, i] = frac_pol * np.sin(angle)

    # No flagged channels deliberately: 1D derives lam_sq_0/weights per pixel, while
    # 3D shares one global set, so a flag would make the two legitimately diverge.
    stokes_q += rng.normal(0, 0.01, stokes_q.shape)
    stokes_u += rng.normal(0, 0.01, stokes_u.shape)

    return SyntheticCube(freq_arr_hz, stokes_q, stokes_u, rm_map, pa_map)


def require(cube: da.Array | None) -> da.Array:
    """Assert an optional result cube is populated, for the type checker."""
    assert cube is not None
    return cube


@pytest.mark.filterwarnings("ignore: All channels masked")
def test_rmsynth_3d_matches_1d_per_pixel(
    synthetic_cube: SyntheticCube, chunked: Callable[..., da.Array]
):
    """Chunked 3D dirty FDF must match rm_lite.tools_1d.rmsynth per pixel."""
    ny, nx = synthetic_cube.rm_map.shape
    # Deliberately uneven chunking (7, 9 not multiples of 3, 4) to force
    # size-1 edge blocks through the pipeline.
    q_dask = chunked(synthetic_cube.stokes_q, 3, 4)
    u_dask = chunked(synthetic_cube.stokes_u, 3, 4)

    result = rmsynth_3d(
        q_dask, u_dask, synthetic_cube.freq_arr_hz, d_phi_radm2=D_PHI_RADM2
    )
    fdf_cube = result.fdf_dirty_cube.compute()

    for j in range(ny):
        for i in range(nx):
            complex_pol = (
                synthetic_cube.stokes_q[:, j, i] + 1j * synthetic_cube.stokes_u[:, j, i]
            )
            ref = run_rmsynth(
                freq_arr_hz=synthetic_cube.freq_arr_hz,
                complex_pol_arr=complex_pol,
                complex_pol_error=np.ones_like(complex_pol),
                d_phi_radm2=D_PHI_RADM2,
                weight_type="uniform",
            )
            ref_fdf = ref.fdf_arrs.fdf_dirty_complex_arr
            np.testing.assert_allclose(fdf_cube[:, j, i], ref_fdf, atol=1e-8)


@pytest.mark.filterwarnings("ignore: All channels masked")
def test_rmclean_3d_matches_per_pixel_rmclean(
    synthetic_cube: SyntheticCube, chunked: Callable[..., da.Array]
):
    """Chunked 3D RM-CLEAN must match calling utils.clean.rmclean per pixel."""
    ny, nx = synthetic_cube.rm_map.shape
    q_dask = chunked(synthetic_cube.stokes_q, 3, 4)
    u_dask = chunked(synthetic_cube.stokes_u, 3, 4)

    synth = rmsynth_3d(
        q_dask, u_dask, synthetic_cube.freq_arr_hz, d_phi_radm2=D_PHI_RADM2
    )
    clean = run_rmclean(
        synth.fdf_dirty_cube,
        synth.rmsf_arr,
        synth.phi_arr_radm2,
        synth.phi_double_arr_radm2,
        synth.fwhm_rmsf_radm2,
        mask=MASK_THRESHOLD,
        threshold=CLEAN_THRESHOLD,
    )
    clean_cube, model_cube, resid_cube, iter_map = compute(
        clean.clean_fdf_cube,
        clean.model_fdf_cube,
        clean.resid_fdf_cube,
        clean.iter_count_map,
    )

    dirty_cube = synth.fdf_dirty_cube.compute()

    for j in range(ny):
        for i in range(nx):
            ref = rmclean(
                RMSynthArrays(
                    dirty_fdf_arr=dirty_cube[:, j, i],
                    phi_arr_radm2=synth.phi_arr_radm2,
                    rmsf_arr=synth.rmsf_arr,
                    phi_double_arr_radm2=synth.phi_double_arr_radm2,
                    fwhm_rmsf_arr=np.array(synth.fwhm_rmsf_radm2),
                ),
                RMCleanOptions(mask=MASK_THRESHOLD, threshold=CLEAN_THRESHOLD),
            )
            np.testing.assert_allclose(
                clean_cube[:, j, i], ref.clean_fdf_arr, atol=1e-8
            )
            np.testing.assert_allclose(
                model_cube[:, j, i], ref.model_fdf_arr, atol=1e-8
            )
            np.testing.assert_allclose(
                resid_cube[:, j, i], ref.resid_fdf_arr, atol=1e-8
            )
            assert iter_map[j, i] == ref.clean_iter_arr

    # Regression guard for the old attempt's bug: the iteration-count map
    # must not silently come back all-zero.
    assert (iter_map > 0).any()


@pytest.mark.filterwarnings("ignore: All channels masked")
def test_rmclean_3d_block_runs_once_per_chunk(
    synthetic_cube: SyntheticCube,
    monkeypatch,
    chunked: Callable[..., da.Array],
):
    """The expensive per-pixel Hogbom loop must run once per chunk, not once per output."""
    call_count = 0
    original = rmclean3d_mod._rmclean_on_block

    def counting_wrapper(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(rmclean3d_mod, "_rmclean_on_block", counting_wrapper)

    q_dask = chunked(synthetic_cube.stokes_q, 3, 4)
    u_dask = chunked(synthetic_cube.stokes_u, 3, 4)
    synth = rmsynth_3d(
        q_dask, u_dask, synthetic_cube.freq_arr_hz, d_phi_radm2=D_PHI_RADM2
    )
    clean = rmclean3d_mod.run_rmclean(
        synth.fdf_dirty_cube,
        synth.rmsf_arr,
        synth.phi_arr_radm2,
        synth.phi_double_arr_radm2,
        synth.fwhm_rmsf_radm2,
        mask=MASK_THRESHOLD,
        threshold=CLEAN_THRESHOLD,
    )
    compute(
        clean.clean_fdf_cube,
        clean.model_fdf_cube,
        clean.resid_fdf_cube,
        clean.iter_count_map,
        scheduler="synchronous",
    )

    assert (
        call_count
        == synth.fdf_dirty_cube.numblocks[1] * synth.fdf_dirty_cube.numblocks[2]
    )


@pytest.fixture
def counting_patch(monkeypatch: pytest.MonkeyPatch) -> Callable[..., dict[str, int]]:
    """Patch `mod.name` with a wrapper counting real invocations."""

    def patch(mod: object, name: str) -> dict[str, int]:
        counter = {"calls": 0}
        original = getattr(mod, name)

        def wrapper(*args, **kwargs):
            counter["calls"] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(mod, name, wrapper)
        return counter

    return patch


@pytest.mark.filterwarnings("ignore: All channels masked")
def test_mixed_batch_shares_upstream_work(
    counting_patch: Callable[..., dict[str, int]], chunked: Callable[..., da.Array]
):
    """A batch mixing clean-derived and synthesis-derived outputs must not refit."""
    # Coarse Faraday depths on purpose: a deep phi axis makes _match_chunks_to_fdf
    # rechunk, and that layer is a fusion barrier that would hide what is tested.
    rng = np.random.default_rng(2025)
    phi_max_radm2 = 20.0
    d_phi_radm2 = 2.0

    freq_arr_hz = (np.arange(744, 1032, 3) * 1e6).astype(np.float64)
    ny, nx = 6, 8
    ref_freq_hz = float(np.median(freq_arr_hz))
    stokes_i = rng.uniform(1.0, 3.0, size=(ny, nx))[None] * (
        (freq_arr_hz / ref_freq_hz)[:, None, None] ** -0.8
    )
    rm_map = rng.uniform(-100, 100, size=(ny, nx))
    angle = 2 * rm_map[None] * freq_to_lambda2(freq_arr_hz)[:, None, None]
    stokes_q = 0.6 * stokes_i * np.cos(angle)
    stokes_u = 0.6 * stokes_i * np.sin(angle)

    fit_calls = counting_patch(fitting_mod, "_fit_stokes_i_block")
    nufft_calls = counting_patch(rmsynth3d_mod, "rmsynth_nufft")
    clean_calls = counting_patch(rmclean3d_mod, "_rmclean_on_block")

    synth = rmsynth3d_mod.rmsynth_3d(
        chunked(stokes_q, 3, 4),
        chunked(stokes_u, 3, 4),
        freq_arr_hz,
        stokes_i=chunked(stokes_i, 3, 4),
        stokes_i_error=np.full(freq_arr_hz.size, 1e-3),
        phi_max_radm2=phi_max_radm2,
        d_phi_radm2=d_phi_radm2,
    )
    clean = rmclean3d_mod.run_rmclean(
        synth.fdf_dirty_cube,
        synth.rmsf_arr,
        synth.phi_arr_radm2,
        synth.phi_double_arr_radm2,
        synth.fwhm_rmsf_radm2,
        mask=MASK_THRESHOLD,
        threshold=CLEAN_THRESHOLD,
    )
    n_chunks = synth.fdf_dirty_cube.numblocks[1] * synth.fdf_dirty_cube.numblocks[2]
    assert synth.fdf_dirty_cube.chunks[1] == (3, 3), "rechunked, test premise gone"

    # `map_blocks` probes the block function once with a zero-size block while the
    # graph is built, to infer its meta. Count from after that, not from zero.
    for counter in (fit_calls, nufft_calls, clean_calls):
        counter["calls"] = 0

    compute(
        clean.mom0_map,
        clean.mom1_map,
        clean.mom2_map,
        synth.fdf_dirty_cube,
        require(synth.stokes_i_alpha_map),
        require(synth.stokes_i_ref_flux_map),
        require(synth.stokes_i_model_order_map),
        require(synth.stokes_i_coeff_cube),
        require(synth.stokes_i_coeff_error_cube),
        scheduler="synchronous",
    )

    assert fit_calls["calls"] == n_chunks
    assert nufft_calls["calls"] == n_chunks
    assert clean_calls["calls"] == n_chunks


@pytest.mark.filterwarnings("ignore: All channels masked")
def test_write_zarr_group_shares_computation_across_arrays(
    synthetic_cube: SyntheticCube,
    monkeypatch,
    tmp_path,
    chunked: Callable[..., da.Array],
):
    """write_zarr_group must not recompute a shared upstream graph once per array."""
    call_count = 0
    original = rmclean3d_mod._rmclean_on_block

    def counting_wrapper(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(rmclean3d_mod, "_rmclean_on_block", counting_wrapper)

    q_dask = chunked(synthetic_cube.stokes_q, 3, 4)
    u_dask = chunked(synthetic_cube.stokes_u, 3, 4)
    synth = rmsynth_3d(
        q_dask, u_dask, synthetic_cube.freq_arr_hz, d_phi_radm2=D_PHI_RADM2
    )
    clean = rmclean3d_mod.run_rmclean(
        synth.fdf_dirty_cube,
        synth.rmsf_arr,
        synth.phi_arr_radm2,
        synth.phi_double_arr_radm2,
        synth.fwhm_rmsf_radm2,
        mask=MASK_THRESHOLD,
        threshold=CLEAN_THRESHOLD,
    )

    dafits.zarr.write_zarr_group(
        tmp_path / "shared_compute.zarr",
        {
            "fdf_clean": clean.clean_fdf_cube,
            "fdf_model": clean.model_fdf_cube,
            "fdf_resid": clean.resid_fdf_cube,
            "iter_count": clean.iter_count_map,
        },
    )

    n_chunks = synth.fdf_dirty_cube.numblocks[1] * synth.fdf_dirty_cube.numblocks[2]
    assert call_count == n_chunks


@pytest.mark.filterwarnings("ignore: All channels masked")
def test_zarr_round_trip(
    synthetic_cube: SyntheticCube, tmp_path, chunked: Callable[..., da.Array]
):
    """All six output cubes write and read back correctly via zarr."""
    q_dask = chunked(synthetic_cube.stokes_q, 3, 4)
    u_dask = chunked(synthetic_cube.stokes_u, 3, 4)
    synth = rmsynth_3d(
        q_dask,
        u_dask,
        synthetic_cube.freq_arr_hz,
        d_phi_radm2=D_PHI_RADM2,
        per_pixel_rmsf=True,
    )
    clean = run_rmclean(
        synth.fdf_dirty_cube,
        synth.rmsf_arr,
        synth.phi_arr_radm2,
        synth.phi_double_arr_radm2,
        synth.fwhm_rmsf_radm2,
        mask=MASK_THRESHOLD,
        threshold=CLEAN_THRESHOLD,
    )

    store = tmp_path / "rmlite_test.zarr"
    arrays = {
        "fdf_dirty": synth.fdf_dirty_cube,
        "rmsf": synth.rmsf_cube,
        "fdf_clean": clean.clean_fdf_cube,
        "fdf_model": clean.model_fdf_cube,
        "fdf_resid": clean.resid_fdf_cube,
        "iter_count": clean.iter_count_map,
    }
    dafits.zarr.write_zarr_group(store, arrays)

    group = zarr.open(store)
    for name, array in arrays.items():
        # atol for finufft's non-reproducible threaded summation: the graph really is
        # recomputed here, and repeat calls differ at ~1e-15.
        np.testing.assert_allclose(group[name][:], array.compute(), atol=1e-10)


@pytest.mark.filterwarnings("ignore: All channels masked")
def test_rmclean_3d_multiscale_smoke(
    synthetic_cube: SyntheticCube, chunked: Callable[..., da.Array]
):
    """Multiscale RM-CLEAN threads through the delayed/dask 3D path unbroken."""
    q_dask = chunked(synthetic_cube.stokes_q, 3, 4)
    u_dask = chunked(synthetic_cube.stokes_u, 3, 4)

    synth = rmsynth_3d(
        q_dask, u_dask, synthetic_cube.freq_arr_hz, d_phi_radm2=D_PHI_RADM2
    )
    clean = run_rmclean(
        synth.fdf_dirty_cube,
        synth.rmsf_arr,
        synth.phi_arr_radm2,
        synth.phi_double_arr_radm2,
        synth.fwhm_rmsf_radm2,
        mask=MASK_THRESHOLD,
        threshold=CLEAN_THRESHOLD,
        multiscale=True,
    )
    clean_cube, model_cube, iter_map = compute(
        clean.clean_fdf_cube, clean.model_fdf_cube, clean.iter_count_map
    )

    ny, nx = synthetic_cube.rm_map.shape
    assert clean_cube.shape[1:] == (ny, nx)
    assert np.isfinite(clean_cube).all()
    assert np.isfinite(model_cube).all()
    assert (iter_map > 0).any()


@pytest.mark.parametrize(
    ("options", "factor"),
    [({}, 2.5), ({"per_pixel_rmsf": True}, 3.6), ({"debias": True}, 9.0)],
)
def test_target_chunk_mb_for_worker_divides_by_the_measured_factor(options, factor):
    assert target_chunk_mb_for_worker(8192, **options) == pytest.approx(8192 / factor)


def test_worst_option_in_play_sets_the_target():
    assert target_chunk_mb_for_worker(
        8192, per_pixel_rmsf=True, debias=True
    ) == target_chunk_mb_for_worker(8192, debias=True)


def test_a_worker_splits_its_memory_between_its_threads():
    assert target_chunk_mb_for_worker(8192, 4) == pytest.approx(
        target_chunk_mb_for_worker(8192) / 4
    )


def test_estimate_channel_noise_mad_recovers_true_noise(
    chunked: Callable[..., da.Array],
):
    rng = np.random.default_rng(99)
    n_freq, ny, nx = 20, 64, 64
    true_noise = np.linspace(0.05, 0.5, n_freq)
    stokes_q = rng.normal(0, 1, (n_freq, ny, nx)) * true_noise[:, None, None]
    stokes_u = rng.normal(0, 1, (n_freq, ny, nx)) * true_noise[:, None, None]

    q_dask = chunked(stokes_q, 16, 16)
    u_dask = chunked(stokes_u, 16, 16)

    noise = estimate_channel_noise_mad(q_dask, u_dask)

    assert isinstance(noise, np.ndarray)
    assert noise.shape == (n_freq,)
    np.testing.assert_allclose(noise, true_noise, rtol=0.1)


def test_estimate_channel_noise_mad_is_spatial_chunk_invariant(
    chunked: Callable[..., da.Array],
):
    rng = np.random.default_rng(7)
    n_freq, ny, nx = 12, 32, 32
    stokes_q = rng.normal(0, 1, (n_freq, ny, nx))
    stokes_u = rng.normal(0, 1, (n_freq, ny, nx))

    fine = estimate_channel_noise_mad(chunked(stokes_q, 8, 8), chunked(stokes_u, 8, 8))
    coarse = estimate_channel_noise_mad(
        chunked(stokes_q, -1, -1), chunked(stokes_u, -1, -1)
    )
    np.testing.assert_array_equal(fine, coarse)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_estimate_channel_noise_mad_keeps_the_cube_precision(
    dtype, chunked: Callable[..., da.Array]
):
    """A float32 cube gives float32 noise, so the weights stay float32 too."""
    rng = np.random.default_rng(3)
    stokes_q = rng.normal(0, 1, (6, 8, 8)).astype(dtype)
    stokes_u = rng.normal(0, 1, (6, 8, 8)).astype(dtype)

    noise = estimate_channel_noise_mad(
        chunked(stokes_q, -1, -1), chunked(stokes_u, -1, -1)
    )

    assert noise.dtype == dtype


def test_estimate_channel_noise_mad_shape_mismatch_raises(
    chunked: Callable[..., da.Array],
):
    stokes_q = chunked(np.zeros((5, 4, 4)), 2, 2)
    stokes_u = chunked(np.zeros((5, 3, 3)), 2, 2)
    with pytest.raises(ValueError, match="same shape"):
        estimate_channel_noise_mad(stokes_q, stokes_u)


@pytest.mark.filterwarnings("ignore: All channels masked")
def test_rmclean_3d_moment_maps(
    synthetic_cube: SyntheticCube, chunked: Callable[..., da.Array]
):
    """3D RM-CLEAN exposes Faraday moment maps matching a direct call."""
    q_dask = chunked(synthetic_cube.stokes_q, 3, 4)
    u_dask = chunked(synthetic_cube.stokes_u, 3, 4)

    synth = rmsynth_3d(
        q_dask, u_dask, synthetic_cube.freq_arr_hz, d_phi_radm2=D_PHI_RADM2
    )
    moment_threshold = 5.0 * synth.theoretical_noise.fdf_error_noise
    clean = run_rmclean(
        synth.fdf_dirty_cube,
        synth.rmsf_arr,
        synth.phi_arr_radm2,
        synth.phi_double_arr_radm2,
        synth.fwhm_rmsf_radm2,
        mask=MASK_THRESHOLD,
        threshold=CLEAN_THRESHOLD,
        moment_threshold=moment_threshold,
    )

    assert isinstance(clean.mom0_map, da.Array)
    assert clean.mom0_map.shape == synthetic_cube.rm_map.shape

    ref = calc_faraday_moments(
        clean.clean_fdf_cube,
        synth.phi_arr_radm2,
        synth.fwhm_rmsf_radm2,
        threshold=moment_threshold,
        fdf_units="per_rmsf",
    )
    m0, m1, m2, r0, r1, r2 = compute(
        clean.mom0_map, clean.mom1_map, clean.mom2_map, ref.mom0, ref.mom1, ref.mom2
    )
    np.testing.assert_allclose(m0, r0, equal_nan=True)
    np.testing.assert_allclose(m1, r1, equal_nan=True)
    np.testing.assert_allclose(m2, r2, equal_nan=True)


@pytest.mark.filterwarnings("ignore: All channels masked")
def test_rmclean_3d_from_synth_moment_maps(
    synthetic_cube: SyntheticCube, chunked: Callable[..., da.Array]
):
    """The from_synth convenience wrapper scales the moment threshold from SNR."""
    q_dask = chunked(synthetic_cube.stokes_q, 3, 4)
    u_dask = chunked(synthetic_cube.stokes_u, 3, 4)

    synth = rmsynth_3d(
        q_dask, u_dask, synthetic_cube.freq_arr_hz, d_phi_radm2=D_PHI_RADM2
    )
    clean = run_rmclean_from_synth(synth, moment_threshold_snr=5.0)

    assert isinstance(clean.mom1_map, da.Array)
    assert clean.mom1_map.shape == synthetic_cube.rm_map.shape
    # Every pixel holds a strong polarised source, so the moment maps must be
    # populated (positive flux, finite mean Faraday depth), not all-NaN.
    mom0, mom1 = compute(clean.mom0_map, clean.mom1_map)
    assert (mom0 > 0).any()
    assert np.isfinite(mom1).any()


@pytest.mark.filterwarnings("ignore: All channels masked")
def test_rmclean_3d_peak_maps(
    synthetic_cube: SyntheticCube, chunked: Callable[..., da.Array]
):
    """The peak maps come off the clean result, and match `calc_faraday_peaks`."""
    q_dask = chunked(synthetic_cube.stokes_q, 3, 4)
    u_dask = chunked(synthetic_cube.stokes_u, 3, 4)

    synth = rmsynth_3d(
        q_dask, u_dask, synthetic_cube.freq_arr_hz, d_phi_radm2=D_PHI_RADM2
    )
    clean = run_rmclean(
        synth.fdf_dirty_cube,
        synth.rmsf_arr,
        synth.phi_arr_radm2,
        synth.phi_double_arr_radm2,
        synth.fwhm_rmsf_radm2,
        mask=MASK_THRESHOLD,
        threshold=CLEAN_THRESHOLD,
        fdf_noise=synth.theoretical_noise.fdf_error_noise,
        lam_sq_0_m2=synth.lam_sq_0_map,
        lambda_sq_arr_m2=synth.lambda_sq_arr_m2,
    )

    assert isinstance(clean.peak_rm_map, da.Array)
    assert clean.peak_rm_map.shape == synthetic_cube.rm_map.shape

    ref = calc_faraday_peaks(
        clean.clean_fdf_cube,
        synth.phi_arr_radm2,
        synth.fwhm_rmsf_radm2,
        fdf_error=synth.theoretical_noise.fdf_error_noise,
        lam_sq_0_m2=synth.lam_sq_0_map,
        lambda_sq_arr_m2=synth.lambda_sq_arr_m2,
    )
    maps = (
        clean.peak_pi_map,
        clean.peak_pi_debias_map,
        clean.peak_pi_error_map,
        clean.peak_rm_map,
        clean.peak_rm_error_map,
        clean.peak_pa_map,
        clean.peak_pa_error_map,
        clean.peak_pa0_map,
        clean.peak_pa0_error_map,
    )
    for peak_map, ref_map in zip(compute(*maps), compute(*ref), strict=True):
        np.testing.assert_allclose(peak_map, ref_map, equal_nan=True)


def test_peak_maps_have_no_holes_over_noise(chunked: Callable[..., da.Array]):
    """Empty sky still gets a peak in every pixel, dirty and clean.

    The sub-sample fit used to blank a peak that landed on an end of the Faraday
    depth axis. An FDF carries more power at its ends than a white spectrum
    would, so that punched holes through the noise of every peak map, a few
    percent of the image, scattered wherever a noise peak happened to land
    there.
    """
    rng = np.random.default_rng(2026)
    n_freq, ny, nx = 24, 16, 16
    freq_arr_hz = (np.arange(744, 1032, 12) * 1e6).astype(np.float64)
    shape = (n_freq, ny, nx)
    q = rng.normal(0, 1e-3, shape)
    u = rng.normal(0, 1e-3, shape)

    synth = rmsynth_3d(
        chunked(q, 8, 8),
        chunked(u, 8, 8),
        freq_arr_hz,
        d_phi_radm2=D_PHI_RADM2,
        phi_max_radm2=300.0,
        weight_type="uniform",
    )
    clean = run_rmclean_from_synth(synth)
    dirty_peaks = calc_faraday_peaks(
        synth.fdf_dirty_cube, synth.phi_arr_radm2, synth.fwhm_rmsf_radm2
    )
    dirty_pi, clean_pi = compute(dirty_peaks.peak_pi, clean.peak_pi_map)
    assert np.isfinite(dirty_pi).all()
    assert np.isfinite(clean_pi).all()
    assert (dirty_pi > 0).all()


@pytest.mark.filterwarnings("ignore: All channels masked")
def test_rmclean_3d_from_synth_peak_maps(
    synthetic_cube: SyntheticCube, chunked: Callable[..., da.Array]
):
    """Every pixel holds a bright source, so the peak maps must recover it."""
    q_dask = chunked(synthetic_cube.stokes_q, 3, 4)
    u_dask = chunked(synthetic_cube.stokes_u, 3, 4)

    synth = rmsynth_3d(
        q_dask, u_dask, synthetic_cube.freq_arr_hz, d_phi_radm2=D_PHI_RADM2
    )
    clean = run_rmclean_from_synth(synth)

    peak_pi, peak_rm, peak_pa0, peak_rm_error = compute(
        clean.peak_pi_map,
        clean.peak_rm_map,
        clean.peak_pa0_map,
        clean.peak_rm_error_map,
    )
    assert np.isfinite(peak_pi).all()
    np.testing.assert_allclose(peak_rm, synthetic_cube.rm_map, atol=1.0)
    np.testing.assert_allclose(peak_pi, 0.7, rtol=0.05)
    # The intrinsic angle wraps at 180 deg, so compare the wrapped difference.
    pa0_offset = (peak_pa0 - synthetic_cube.pa_map + 90) % 180 - 90
    assert np.abs(pa0_offset).max() < 2.0
    # A detection pins the peak down to better than the RMSF width
    assert (peak_rm_error > 0).all()
    assert (peak_rm_error < synth.fwhm_rmsf_radm2).all()


@pytest.mark.filterwarnings("ignore: All channels masked")
@pytest.mark.parametrize("weight_type", ["variance", "uniform"])
def test_per_pixel_weight_matches_the_shared_one(
    synthetic_cube: SyntheticCube,
    weight_type: WeightType,
    chunked: Callable[..., da.Array],
):
    """A per-pixel weight cube that is uniform must reduce to the per-channel one."""
    q_dask = chunked(synthetic_cube.stokes_q, 3, 4)
    u_dask = chunked(synthetic_cube.stokes_u, 3, 4)
    n_freq = synthetic_cube.freq_arr_hz.size
    ny, nx = synthetic_cube.rm_map.shape
    weight_1d = 1.0 / np.linspace(1e-3, 3e-3, n_freq) ** 2
    weight_3d = np.broadcast_to(weight_1d[:, None, None], (n_freq, ny, nx)).copy()

    def run(weight_arr):
        synth = rmsynth_3d(
            q_dask,
            u_dask,
            synthetic_cube.freq_arr_hz,
            weight_arr=weight_arr,
            weight_type=weight_type,
            d_phi_radm2=D_PHI_RADM2,
        )
        clean = run_rmclean_from_synth(synth)
        return synth, clean

    shared_synth, shared_clean = run(weight_1d)
    pixel_synth, pixel_clean = run(weight_3d)

    # A per-pixel weight gives a per-pixel noise map; a uniform one must put the
    # per-channel answer in every pixel of it.
    pixel_noise = np.asarray(pixel_synth.theoretical_noise.fdf_error_noise)
    assert pixel_noise.shape == (ny, nx)
    np.testing.assert_allclose(
        pixel_noise,
        np.full((ny, nx), shared_synth.theoretical_noise.fdf_error_noise),
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        pixel_synth.rmsf_arr, shared_synth.rmsf_arr, rtol=1e-12, atol=1e-14
    )
    np.testing.assert_allclose(
        pixel_synth.lam_sq_0_m2, shared_synth.lam_sq_0_m2, rtol=1e-12
    )

    shared_fdf, pixel_fdf, shared_iters, pixel_iters = compute(
        shared_clean.clean_fdf_cube,
        pixel_clean.clean_fdf_cube,
        shared_clean.iter_count_map,
        pixel_clean.iter_count_map,
    )
    np.testing.assert_allclose(pixel_fdf, shared_fdf, rtol=1e-10, atol=1e-12)
    np.testing.assert_array_equal(pixel_iters, shared_iters)


def varying_noise_cube(ny: int = 6, nx: int = 6, span: float = 100.0):
    """Q/U with the noise rising across the field, as a mosaic edge does."""
    rng = np.random.default_rng(2025)
    n_freq = 32
    freq_arr_hz = np.linspace(0.9e9, 1.4e9, n_freq)
    lambda_sq = freq_to_lambda2(freq_arr_hz)
    angle = 2 * (
        rng.uniform(-60, 60, (ny, nx))[None] * lambda_sq[:, None, None]
        + rng.uniform(0, np.pi, (ny, nx))[None]
    )
    sigma_map = np.geomspace(1e-4, 1e-4 * span, ny * nx).reshape(ny, nx)
    sigma = np.broadcast_to(sigma_map[None], (n_freq, ny, nx)).copy()
    stokes_q = 0.6 * np.cos(angle) + rng.normal(0, 1, sigma.shape) * sigma
    stokes_u = 0.6 * np.sin(angle) + rng.normal(0, 1, sigma.shape) * sigma
    return freq_arr_hz, stokes_q, stokes_u, sigma


@pytest.mark.filterwarnings("ignore: All channels masked")
def test_noise_map_is_right_pixel_by_pixel(chunked: Callable[..., da.Array]):
    """Spatially varying noise must give each pixel its own theoretical noise."""
    freq_arr_hz, stokes_q, stokes_u, sigma = varying_noise_cube()
    weight_arr = 1.0 / sigma**2

    synth = rmsynth_3d(
        chunked(stokes_q, 3, 3),
        chunked(stokes_u, 3, 3),
        freq_arr_hz,
        weight_arr=weight_arr,
        d_phi_radm2=D_PHI_RADM2,
    )
    noise_map = np.asarray(synth.theoretical_noise.fdf_error_noise)
    ny, nx = sigma.shape[1:]
    assert noise_map.shape == (ny, nx)

    # Each pixel against the same formula run on that pixel's own spectrum.
    for pixel in ((0, 0), (0, nx - 1), (ny - 1, nx - 1)):
        column = sigma[(slice(None), *pixel)]
        expected = compute_theoretical_noise(
            (column + 1j * column).astype(np.complex128),
            1.0 / column**2,
        ).fdf_error_noise
        np.testing.assert_allclose(noise_map[pixel], expected, rtol=1e-12)

    # And the map really does span the field's dynamic range, not one value.
    assert noise_map.max() / noise_map.min() > 50


@pytest.mark.filterwarnings("ignore: All channels masked")
def test_clean_thresholds_follow_the_noise_map(chunked: Callable[..., da.Array]):
    """A noisy pixel must not be cleaned to a quiet pixel's threshold."""
    freq_arr_hz, stokes_q, stokes_u, sigma = varying_noise_cube()
    synth = rmsynth_3d(
        chunked(stokes_q, 3, 3),
        chunked(stokes_u, 3, 3),
        freq_arr_hz,
        weight_arr=1.0 / sigma**2,
        d_phi_radm2=D_PHI_RADM2,
    )
    noise_map = np.asarray(synth.theoretical_noise.fdf_error_noise)
    per_pixel = run_rmclean_from_synth(synth)

    # The same run, but told the whole image has the quietest pixel's noise:
    # that is what a single scalar amounts to.
    flat = synth._replace(
        theoretical_noise=synth.theoretical_noise._replace(
            fdf_error_noise=float(noise_map.min())
        )
    )
    uniform = run_rmclean_from_synth(flat)

    per_pixel_iters, uniform_iters = compute(
        per_pixel.iter_count_map, uniform.iter_count_map
    )
    noisiest = np.unravel_index(np.argmax(noise_map), noise_map.shape)
    assert per_pixel_iters[noisiest] < uniform_iters[noisiest]
    quietest = np.unravel_index(np.argmin(noise_map), noise_map.shape)
    assert per_pixel_iters[quietest] == uniform_iters[quietest]


@pytest.mark.filterwarnings("ignore: All channels masked")
def test_shared_rmsf_kept_when_pixels_only_differ_in_scale(
    chunked: Callable[..., da.Array],
):
    """Noise varying across the image but not with frequency still shares an RMSF."""
    freq_arr_hz, stokes_q, stokes_u, sigma = varying_noise_cube(ny=4, nx=4)
    synth = rmsynth_3d(
        chunked(stokes_q, 2, 2),
        chunked(stokes_u, 2, 2),
        freq_arr_hz,
        weight_arr=1.0 / sigma**2,
        d_phi_radm2=D_PHI_RADM2,
    )
    assert synth.rmsf_cube is None

    per_pixel = rmsynth_3d(
        chunked(stokes_q, 2, 2),
        chunked(stokes_u, 2, 2),
        freq_arr_hz,
        weight_arr=1.0 / sigma**2,
        d_phi_radm2=D_PHI_RADM2,
        per_pixel_rmsf=True,
    )
    cube = require(per_pixel.rmsf_cube).compute()
    for pixel in ((0, 0), (3, 3)):
        np.testing.assert_allclose(
            cube[(slice(None), *pixel)], synth.rmsf_arr, rtol=1e-10, atol=1e-12
        )


@pytest.mark.filterwarnings("ignore: All channels masked")
def test_per_pixel_rmsf_forced_when_spectra_differ(
    caplog, chunked: Callable[..., da.Array]
):
    """When the noise spectrum itself varies per pixel, no one RMSF fits."""
    freq_arr_hz, stokes_q, stokes_u, _ = varying_noise_cube(ny=4, nx=4)
    ny, nx = 4, 4
    # Each pixel's band tilts differently, so no rescaling maps one onto another.
    tilt = np.linspace(-1.0, 1.0, ny * nx).reshape(ny, nx)
    sigma = 1e-3 * (freq_arr_hz[:, None, None] / freq_arr_hz[0]) ** tilt[None]

    with caplog.at_level(logging.INFO, logger="rm-lite"):
        synth = rmsynth_3d(
            chunked(stokes_q, 2, 2),
            chunked(stokes_u, 2, 2),
            freq_arr_hz,
            weight_arr=1.0 / sigma**2,
            d_phi_radm2=D_PHI_RADM2,
        )

    assert synth.rmsf_cube is not None
    assert "do not share one" in caplog.text
    cube = require(synth.rmsf_cube).compute()
    corner_to_corner = np.max(np.abs(cube[:, 0, 0] - cube[:, -1, -1])) / np.max(
        np.abs(cube[:, 0, 0])
    )
    assert corner_to_corner > 0.1


def mosaic_cube(ny: int = 8, nx: int = 8, edge: float = 0.78):
    """A linmos-like cube whose contributing channel count varies across the image."""
    rng = np.random.default_rng(2025)
    n_freq = 96
    freq_arr_hz = np.linspace(744e6, 1032e6, n_freq)
    lambda_sq = freq_to_lambda2(freq_arr_hz)
    yy, xx = np.mgrid[0:ny, 0:nx]
    radius = np.sqrt((yy - (ny - 1) / 2) ** 2 + (xx - (nx - 1) / 2) ** 2)
    radius = edge * radius / radius.max()
    # Primary beam radius goes as 1/nu.
    inside = radius[None] <= (freq_arr_hz[0] / freq_arr_hz)[:, None, None]
    angle = 2 * (
        rng.uniform(-60, 60, (ny, nx))[None] * lambda_sq[:, None, None]
        + rng.uniform(0, np.pi, (ny, nx))[None]
    )
    stokes_q = np.where(inside, 0.6 * np.cos(angle), np.nan)
    stokes_u = np.where(inside, 0.6 * np.sin(angle), np.nan)
    # linmos blanks the noise cube the same way it blanks the data.
    weight_arr = np.where(inside, 1.0 / 1e-3**2, np.nan)
    return freq_arr_hz, stokes_q, stokes_u, weight_arr, inside


@pytest.mark.filterwarnings("ignore: All channels masked")
def test_mosaic_edge_channels_are_handled(chunked: Callable[..., da.Array]):
    """A frequency-dependent primary beam blanks the band per pixel."""
    freq_arr_hz, stokes_q, stokes_u, weight_arr, inside = mosaic_cube()
    n_freq = freq_arr_hz.size
    n_chan = inside.sum(axis=0)
    assert n_chan.min() < n_chan.max() == n_freq, "premise: the edge loses channels"

    synth = rmsynth_3d(
        chunked(stokes_q, 4, 4),
        chunked(stokes_u, 4, 4),
        freq_arr_hz,
        weight_arr=weight_arr,
        phi_max_radm2=200.0,
        d_phi_radm2=2.0,
    )

    # lam_sq_0_m2 must weight every channel by how many pixels actually kept it.
    lambda_sq = freq_to_lambda2(freq_arr_hz)
    channel_weight = inside.sum(axis=(1, 2))
    expected = float(np.sum(channel_weight * lambda_sq) / np.sum(channel_weight))
    np.testing.assert_allclose(synth.lam_sq_0_m2, expected, rtol=1e-12)

    # Pixels no longer weight the channels alike, so they cannot share an RMSF:
    # the per-pixel cube is switched on without being asked for.
    cube = require(synth.rmsf_cube).compute()
    ny, nx = n_chan.shape
    centre = cube[:, ny // 2, nx // 2]
    corner = cube[:, 0, 0]
    assert np.max(np.abs(centre - corner)) / np.max(np.abs(centre)) > 0.1

    # And an edge pixel's noise reflects the channels it actually has.
    noise_map = np.asarray(synth.theoretical_noise.fdf_error_noise)
    assert noise_map.shape == (ny, nx)
    quiet, loud = np.argmax(n_chan), np.argmin(n_chan)
    np.testing.assert_allclose(
        noise_map.ravel()[loud] / noise_map.ravel()[quiet],
        np.sqrt(n_chan.ravel()[quiet] / n_chan.ravel()[loud]),
        rtol=1e-10,
    )


@pytest.mark.filterwarnings("ignore: All channels masked")
@pytest.mark.parametrize("mode", ["auto", "per_pixel", 0.1])
def test_lam_sq_0_modes_keep_one_reference(mode, chunked: Callable[..., da.Array]):
    """Whatever picks the reference, the phase and flux references are the same."""
    freq_arr_hz, stokes_q, stokes_u, weight_arr, _ = mosaic_cube(ny=4, nx=4)
    ref = float(np.median(freq_arr_hz))
    stokes_i = np.where(
        np.isfinite(stokes_q),
        (freq_arr_hz / ref)[:, None, None] ** -0.8,
        np.nan,
    )
    synth = rmsynth_3d(
        chunked(stokes_q, 2, 2),
        chunked(stokes_u, 2, 2),
        freq_arr_hz,
        weight_arr=weight_arr,
        lam_sq_0_m2=mode,
        stokes_i=chunked(stokes_i, 2, 2),
        stokes_i_error=np.full(freq_arr_hz.size, 1e-3),
        phi_max_radm2=200.0,
        d_phi_radm2=2.0,
    )

    lam_sq_0_map = synth.lam_sq_0_map.compute()
    assert lam_sq_0_map.shape == stokes_q.shape[1:]
    ref_freq = synth.stokes_i_ref_freq_hz
    ref_freq_arr = np.asarray(
        ref_freq.compute() if isinstance(ref_freq, da.Array) else ref_freq
    )
    # The one invariant: the flux reference is the phase reference, in Hz.
    np.testing.assert_allclose(
        np.broadcast_to(ref_freq_arr, lam_sq_0_map.shape),
        lambda2_to_freq(lam_sq_0_map),
        rtol=1e-12,
    )

    if mode == "per_pixel":
        # Edge pixels lost the top of the band, so their reference moved.
        assert lam_sq_0_map.max() > lam_sq_0_map.min()
        assert isinstance(ref_freq, da.Array)
        # A per-pixel reference means a per-pixel RMSF, whether or not it was
        # asked for: CLEAN needs the RMSF at the FDF's own reference.
        assert synth.rmsf_cube is not None
    else:
        expected = synth.lam_sq_0_m2
        np.testing.assert_allclose(lam_sq_0_map, expected, rtol=1e-12)
        assert not isinstance(ref_freq, da.Array)
        if not isinstance(mode, str):
            assert synth.lam_sq_0_m2 == pytest.approx(mode)


@pytest.mark.filterwarnings("ignore: All channels masked")
def test_per_pixel_reference_is_an_exact_derotation(chunked: Callable[..., da.Array]):
    """Choosing a reference only ever moves phase, never amplitude."""
    freq_arr_hz, stokes_q, stokes_u, weight_arr, _ = mosaic_cube(ny=4, nx=4)
    common: dict[str, Any] = {
        "freq_arr_hz": freq_arr_hz,
        "weight_arr": weight_arr,
        "phi_max_radm2": 200.0,
        "d_phi_radm2": 2.0,
    }
    shared = rmsynth_3d(
        chunked(stokes_q, 2, 2), chunked(stokes_u, 2, 2), lam_sq_0_m2="auto", **common
    )
    per_pixel = rmsynth_3d(
        chunked(stokes_q, 2, 2),
        chunked(stokes_u, 2, 2),
        lam_sq_0_m2="per_pixel",
        **common,
    )

    shared_fdf, pixel_fdf, lam_sq_0_map = compute(
        shared.fdf_dirty_cube, per_pixel.fdf_dirty_cube, per_pixel.lam_sq_0_map
    )
    # Amplitudes are untouched bar the last bit of the phase multiply.
    np.testing.assert_allclose(np.abs(shared_fdf), np.abs(pixel_fdf), rtol=1e-14)
    np.testing.assert_allclose(
        derotate_to(shared_fdf, shared.phi_arr_radm2, shared.lam_sq_0_m2, lam_sq_0_map),
        pixel_fdf,
        rtol=1e-12,
        atol=1e-14,
    )
    # And it inverts: back to the shared reference is where it started.
    np.testing.assert_allclose(
        derotate_to(pixel_fdf, shared.phi_arr_radm2, lam_sq_0_map, shared.lam_sq_0_m2),
        shared_fdf,
        rtol=1e-12,
        atol=1e-14,
    )


def test_lam_sq_0_option_is_validated():
    """A typo in the mode is caught when the options are built, not at compute."""
    bad_values: list[Any] = ["nope", -1.0, 0.0, np.nan]
    for bad in bad_values:
        with pytest.raises(ValueError, match="lam_sq_0_m2"):
            FDFOptions(lam_sq_0_m2=bad)


def test_channel_noise_warns_on_spatially_chunked_input(
    caplog, chunked: Callable[..., da.Array]
):
    """Spatially chunked input still works, but says it is gathering the cube."""
    rng = np.random.default_rng(2025)
    stokes_q = rng.normal(0, 1, (4, 8, 8))
    stokes_u = rng.normal(0, 1, (4, 8, 8))

    with caplog.at_level(logging.WARNING, logger="rm-lite"):
        estimate_channel_noise_mad(chunked(stokes_q, 4, 4), chunked(stokes_u, 4, 4))

    assert "whole image planes" in caplog.text


def test_rmsynth_3d_output_chunks_meet_the_target_chunk_size(
    chunked: Callable[..., da.Array],
):
    """Spatial chunks shrink until an FDF chunk fits `target_chunk_mb`."""
    rng = np.random.default_rng(2025)
    n_freq, ny, nx = 128, 64, 32
    freq_arr_hz = np.linspace(8.0e8, 1.0e9, n_freq)
    stokes_q = rng.normal(0, 1, (n_freq, ny, nx))
    stokes_u = rng.normal(0, 1, (n_freq, ny, nx))
    target_chunk_mb = 0.25

    synth = rmsynth_3d(
        chunked(stokes_q, 32, nx),
        chunked(stokes_u, 32, nx),
        freq_arr_hz,
        phi_max_radm2=100.0,
        d_phi_radm2=2.0,
        per_pixel_rmsf=True,
        target_chunk_mb=target_chunk_mb,
    )

    assert synth.rmsf_cube is not None
    for cube in (synth.fdf_dirty_cube, synth.rmsf_cube):
        chunk_bytes = np.prod(cube.chunksize) * cube.dtype.itemsize
        assert chunk_bytes <= target_chunk_mb * 1024**2
    # Rows are given up first, so a chunk is still one contiguous read.
    assert synth.fdf_dirty_cube.chunksize[2] == nx
    # And the result is unchanged by the rechunking.
    np.testing.assert_allclose(
        synth.fdf_dirty_cube.compute(),
        rmsynth_3d(
            chunked(stokes_q, 1, nx),
            chunked(stokes_u, 1, nx),
            freq_arr_hz,
            phi_max_radm2=100.0,
            d_phi_radm2=2.0,
        ).fdf_dirty_cube.compute(),
    )


@pytest.mark.parametrize(
    ("in_dtype", "out_dtype"),
    [(np.float32, np.complex64), (np.float64, np.complex128)],
)
def test_rmsynth_3d_follows_the_input_precision(
    in_dtype, out_dtype, chunked: Callable[..., da.Array]
):
    """Single-precision cubes give a single-precision FDF, RMSF, CLEAN and maps."""
    rng = np.random.default_rng(2025)
    n_freq, ny, nx = 64, 8, 8
    freq_arr_hz = np.linspace(8.0e8, 1.0e9, n_freq)
    stokes_q = rng.normal(0, 1, (n_freq, ny, nx)).astype(in_dtype)
    stokes_u = rng.normal(0, 1, (n_freq, ny, nx)).astype(in_dtype)

    synth = rmsynth_3d(
        chunked(stokes_q, 4, nx),
        chunked(stokes_u, 4, nx),
        freq_arr_hz,
        phi_max_radm2=100.0,
        d_phi_radm2=2.0,
        per_pixel_rmsf=True,
    )
    clean = run_rmclean_from_synth(synth)

    assert synth.rmsf_cube is not None
    # Both what dask is told and what the blocks actually produce.
    for cube in (synth.fdf_dirty_cube, synth.rmsf_cube, clean.clean_fdf_cube):
        assert cube.dtype == out_dtype
        assert cube.compute().dtype == out_dtype
    assert synth.rmsf_arr.dtype == out_dtype
    for peak_map in (clean.mom0_map, clean.peak_rm_map, clean.peak_pa0_error_map):
        assert peak_map.dtype == in_dtype
        assert peak_map.compute().dtype == in_dtype


def test_rmclean_3d_builds_the_rmsf_in_its_own_task(
    synthetic_cube: SyntheticCube, chunked: Callable[..., da.Array]
):
    """Building the RMSF inside CLEAN must match reading it from a cube."""
    q_dask = chunked(synthetic_cube.stokes_q, 3, 4)
    u_dask = chunked(synthetic_cube.stokes_u, 3, 4)
    noise = np.linspace(1e-3, 3e-3, synthetic_cube.freq_arr_hz.size)
    weight = np.broadcast_to(noise[:, None, None], synthetic_cube.stokes_q.shape).copy()

    synth = rmsynth_3d(
        q_dask,
        u_dask,
        synthetic_cube.freq_arr_hz,
        weight_arr=da.from_array(weight, chunks=(-1, 3, 4)),
        d_phi_radm2=D_PHI_RADM2,
        per_pixel_rmsf=True,
    )
    assert synth.per_pixel_rmsf is not None
    assert synth.rmsf_cube is not None

    fused = run_rmclean(
        synth.fdf_dirty_cube,
        synth.rmsf_arr,
        synth.phi_arr_radm2,
        synth.phi_double_arr_radm2,
        synth.fwhm_rmsf_radm2,
        mask=MASK_THRESHOLD,
        threshold=CLEAN_THRESHOLD,
        per_pixel_rmsf=synth.per_pixel_rmsf,
    )
    # The RMSF is built inside the CLEAN task, so it is not a graph layer.
    assert not any(
        "_rmsf_on_block" in str(key) for key in fused.clean_fdf_cube.__dask_graph__()
    )

    from_cube = run_rmclean(
        synth.fdf_dirty_cube,
        synth.rmsf_cube,
        synth.phi_arr_radm2,
        synth.phi_double_arr_radm2,
        synth.fwhm_rmsf_radm2,
        mask=MASK_THRESHOLD,
        threshold=CLEAN_THRESHOLD,
    )
    np.testing.assert_allclose(
        fused.clean_fdf_cube.compute(), from_cube.clean_fdf_cube.compute()
    )


def test_rmsynth_3d_narrows_a_cube_too_wide_for_one_row():
    """A cube whose row alone busts the target is split across its width too."""
    dtype = np.dtype(np.complex64)
    wide = da.zeros((100, 8, 4000), chunks=(-1, 8, 4000), dtype=np.float32)
    narrow = da.zeros((100, 64, 32), chunks=(-1, 64, 32), dtype=np.float32)

    kept, _ = _match_chunks_to_fdf(narrow, narrow, 1000, dtype, target_chunk_mb=1.0)
    assert kept.chunksize[2] == 32

    split, _ = _match_chunks_to_fdf(wide, wide, 1000, dtype, target_chunk_mb=1.0)
    assert split.chunksize[2] < 4000
    assert 1000 * np.prod(split.chunksize[1:]) * dtype.itemsize <= 1024**2


def test_rmsynth_3d_keeps_chunks_when_the_fdf_is_no_bigger(
    chunked: Callable[..., da.Array],
):
    """Coarse chunks survive when the output is no larger than the input."""
    rng = np.random.default_rng(2025)
    n_freq, ny, nx = 400, 8, 8
    freq_arr_hz = np.linspace(8.0e8, 1.4e9, n_freq)
    q_dask = chunked(rng.normal(0, 1, (n_freq, ny, nx)), 4, nx)
    u_dask = chunked(rng.normal(0, 1, (n_freq, ny, nx)), 4, nx)

    synth = rmsynth_3d(q_dask, u_dask, freq_arr_hz, d_phi_radm2=200.0)

    assert synth.fdf_dirty_cube.chunksize[1] == 4


def test_shared_rmsf_is_what_the_per_pixel_cube_holds(
    synthetic_cube: SyntheticCube, chunked: Callable[..., da.Array]
):
    """Every pixel of the per-pixel cube is the shared RMSF."""
    q_dask = chunked(synthetic_cube.stokes_q, 3, 4)
    u_dask = chunked(synthetic_cube.stokes_u, 3, 4)

    default = rmsynth_3d(
        q_dask, u_dask, synthetic_cube.freq_arr_hz, d_phi_radm2=D_PHI_RADM2
    )
    assert default.rmsf_cube is None
    assert default.rmsf_arr.shape == default.phi_double_arr_radm2.shape

    per_pixel = rmsynth_3d(
        q_dask,
        u_dask,
        synthetic_cube.freq_arr_hz,
        d_phi_radm2=D_PHI_RADM2,
        per_pixel_rmsf=True,
    )
    cube = require(per_pixel.rmsf_cube).compute()
    ny, nx = synthetic_cube.rm_map.shape
    assert cube.shape == (default.phi_double_arr_radm2.size, ny, nx)
    # atol, not exact: finufft splits a batched multithreaded type-3 differently
    # from a single transform.
    for j in range(ny):
        for i in range(nx):
            np.testing.assert_allclose(cube[:, j, i], default.rmsf_arr, atol=1e-12)


def test_rmsynth_3d_fits_the_shared_rmsf(
    synthetic_cube: SyntheticCube, chunked: Callable[..., da.Array]
):
    """`do_fit_rmsf` swaps the analytic FWHM for a fit to `rmsf_arr`."""
    q_dask = chunked(synthetic_cube.stokes_q, 3, 4)
    u_dask = chunked(synthetic_cube.stokes_u, 3, 4)
    analytic = rmsynth_3d(
        q_dask, u_dask, synthetic_cube.freq_arr_hz, d_phi_radm2=D_PHI_RADM2
    )
    fitted = rmsynth_3d(
        q_dask,
        u_dask,
        synthetic_cube.freq_arr_hz,
        d_phi_radm2=D_PHI_RADM2,
        do_fit_rmsf=True,
        rmsf_fitting_size=1.0,
    )
    lambda_sq_range = np.ptp(analytic.lambda_sq_arr_m2)
    assert analytic.fwhm_rmsf_radm2 == 3.8 / lambda_sq_range
    expected = fitting_mod.fit_rmsf(
        np.abs(fitted.rmsf_arr),
        fitted.phi_double_arr_radm2,
        analytic.fwhm_rmsf_radm2,
        fitting_size=1.0,
    )
    assert np.isclose(fitted.fwhm_rmsf_radm2, expected)
    assert fitted.fwhm_rmsf_radm2 != analytic.fwhm_rmsf_radm2


@pytest.mark.filterwarnings("ignore: All channels masked")
def test_rmclean_agrees_between_shared_and_per_pixel_rmsf(
    synthetic_cube: SyntheticCube,
    chunked: Callable[..., da.Array],
):
    """One shared spectrum cleans exactly as a cube of copies of it."""
    q_dask = chunked(synthetic_cube.stokes_q, 3, 4)
    u_dask = chunked(synthetic_cube.stokes_u, 3, 4)
    synth = rmsynth_3d(
        q_dask,
        u_dask,
        synthetic_cube.freq_arr_hz,
        d_phi_radm2=D_PHI_RADM2,
        per_pixel_rmsf=True,
    )
    common = (
        synth.phi_arr_radm2,
        synth.phi_double_arr_radm2,
        synth.fwhm_rmsf_radm2,
    )
    shared = run_rmclean(
        synth.fdf_dirty_cube,
        synth.rmsf_arr,
        *common,
        mask=MASK_THRESHOLD,
        threshold=CLEAN_THRESHOLD,
    )
    per_pixel = run_rmclean(
        synth.fdf_dirty_cube,
        require(synth.rmsf_cube),
        *common,
        mask=MASK_THRESHOLD,
        threshold=CLEAN_THRESHOLD,
    )
    shared_fdf, per_pixel_fdf = compute(shared.clean_fdf_cube, per_pixel.clean_fdf_cube)
    np.testing.assert_allclose(shared_fdf, per_pixel_fdf, atol=1e-10)


def test_rmclean_rejects_an_rmsf_it_cannot_use(
    synthetic_cube: SyntheticCube, chunked: Callable[..., da.Array]
):
    """Only a shared spectrum or a matching per-pixel cube make sense."""
    q_dask = chunked(synthetic_cube.stokes_q, 3, 4)
    u_dask = chunked(synthetic_cube.stokes_u, 3, 4)
    synth = rmsynth_3d(
        q_dask,
        u_dask,
        synthetic_cube.freq_arr_hz,
        d_phi_radm2=D_PHI_RADM2,
        per_pixel_rmsf=True,
    )
    rmsf_cube = require(synth.rmsf_cube)

    def clean_with(rmsf):
        return run_rmclean(
            synth.fdf_dirty_cube,
            rmsf,
            synth.phi_arr_radm2,
            synth.phi_double_arr_radm2,
            synth.fwhm_rmsf_radm2,
            mask=MASK_THRESHOLD,
            threshold=CLEAN_THRESHOLD,
        )

    # Neither one spectrum nor a cube.
    with pytest.raises(ValueError, match="must be 1D"):
        clean_with(synth.rmsf_arr[:, np.newaxis])

    # A computed cube: the right shape, but the blocks have to stay lazy.
    with pytest.raises(TypeError, match="must be a dask array"):
        clean_with(rmsf_cube.compute())

    # Chunked differently from the FDF, so block N of each would be different
    # pixels.
    with pytest.raises(ValueError, match="identical .*spatial chunking"):
        clean_with(rmsf_cube.rechunk({1: 1, 2: 1}))

    # Split along Faraday depth: CLEAN indexes the RMSF by the FDF's block index, so
    # each block would silently get the first depth chunk rather than the spectrum.
    with pytest.raises(ValueError, match="per-pixel rmsf must be chunked spatially"):
        clean_with(rmsf_cube.rechunk({0: 1}))


def partly_covered_cube(coverage: tuple[float, ...] = (1.0, 0.5, 0.1)):
    """Q/U whose columns the band only partly covers, as a mosaic edge does."""
    rng = np.random.default_rng(1234)
    n_freq, ny = 64, 3
    freq_arr_hz = np.linspace(0.9e9, 1.4e9, n_freq)
    sigma = 1e-3
    shape = (n_freq, ny, len(coverage))
    stokes_q = rng.normal(0, sigma, shape)
    stokes_u = rng.normal(0, sigma, shape)
    for index, fraction in enumerate(coverage):
        stokes_q[int(fraction * n_freq) :, :, index] = np.nan
        stokes_u[int(fraction * n_freq) :, :, index] = np.nan
    return freq_arr_hz, stokes_q, stokes_u, sigma


@pytest.mark.filterwarnings("ignore: All channels masked")
@pytest.mark.parametrize("per_pixel_weights", [False, True])
def test_noise_map_follows_each_pixels_channel_coverage(
    chunked: Callable[..., da.Array], per_pixel_weights: bool
):
    """A pixel the band only partly covers has a noisier FDF, and must say so.

    `rmsynth_nufft` normalises each pixel by the sum of its own unblanked
    channels' weights, so summing over every channel instead understates the
    noise by sqrt(n_channels / n_kept), enough to turn an SNR-scaled CLEAN
    mask into a few sigma at a mosaic's edge.
    """
    coverage = (1.0, 0.5, 0.1)
    freq_arr_hz, stokes_q, stokes_u, sigma = partly_covered_cube(coverage)
    # Both of the ways a caller supplies noise: one spectrum for the cube, or a
    # noise cube per pixel. The blanking is what matters, so both must track it.
    weight_arr: da.Array | NDArray[np.floating] = (
        chunked(np.full(stokes_q.shape, 1.0 / sigma**2), 3, 2)
        if per_pixel_weights
        else np.full(stokes_q.shape[0], 1.0 / sigma**2)
    )

    synth = rmsynth_3d(
        chunked(stokes_q, 3, 2),
        chunked(stokes_u, 3, 2),
        freq_arr_hz,
        weight_arr=weight_arr,
        d_phi_radm2=D_PHI_RADM2,
    )
    noise_map, fdf = compute(
        synth.theoretical_noise.fdf_error_noise, synth.fdf_dirty_cube
    )
    assert noise_map.shape == stokes_q.shape[1:]

    n_kept = np.isfinite(stokes_q).sum(axis=0)
    for index, fraction in enumerate(coverage):
        # Equal weights, so the pixel's noise is sigma over root its own channels.
        np.testing.assert_allclose(
            noise_map[:, index], sigma / np.sqrt(n_kept[:, index]), rtol=1e-6
        )
        # And that is the scatter the FDF really has. Loose: a pixel down to a
        # tenth of the band has few enough channels to be a noisy estimate of
        # its own noise.
        column = fdf[:, :, index]
        measured = np.nanstd(np.concatenate([column.real.ravel(), column.imag.ravel()]))
        np.testing.assert_allclose(noise_map[:, index], measured, rtol=0.3)
        if fraction < 1.0:
            assert (noise_map[:, index] > noise_map[:, 0]).all()


def test_rmsynth_3d_rejects_mismatched_stokes_shapes():
    freq_arr_hz = np.linspace(1.0e9, 1.4e9, 8)
    stokes_q = da.zeros((8, 4, 4), chunks=(8, 2, 2))
    stokes_u = da.zeros((8, 4, 5), chunks=(8, 2, 2))

    with pytest.raises(ValueError, match="same shape"):
        rmsynth_3d(stokes_q, stokes_u, freq_arr_hz, d_phi_radm2=D_PHI_RADM2)


def test_rmsynth_3d_rejects_mismatched_stokes_chunking():
    # Same shape, different blocks: `map_blocks` would silently pair up
    # mismatched pixels, so this is caught before any of it is built.
    freq_arr_hz = np.linspace(1.0e9, 1.4e9, 8)
    stokes_q = da.zeros((8, 4, 4), chunks=(8, 2, 2))
    stokes_u = da.zeros((8, 4, 4), chunks=(8, 4, 4))

    with pytest.raises(ValueError, match="identical chunking"):
        rmsynth_3d(stokes_q, stokes_u, freq_arr_hz, d_phi_radm2=D_PHI_RADM2)


@pytest.mark.filterwarnings("ignore: All channels masked")
def test_run_rmclean_passes_the_loop_options_on(
    synthetic_cube: SyntheticCube,
    chunked: Callable[..., da.Array],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """cycle_factor, noise_samples and clark reach the minor loop of every block"""
    seen: list[clean_mod.MinorLoopOptions] = []
    real = clean_mod.minor_loop

    def spy(
        arrays: clean_mod.MinorLoopArrays, options: clean_mod.MinorLoopOptions
    ) -> clean_mod.MinorLoopResults:
        seen.append(options)
        result: clean_mod.MinorLoopResults = real(arrays, options)
        return result

    monkeypatch.setattr(clean_mod, "minor_loop", spy)
    synth = rmsynth_3d(
        chunked(synthetic_cube.stokes_q, 3, 4),
        chunked(synthetic_cube.stokes_u, 3, 4),
        synthetic_cube.freq_arr_hz,
        d_phi_radm2=D_PHI_RADM2,
    )
    clean_results = run_rmclean(
        synth.fdf_dirty_cube,
        synth.rmsf_arr,
        synth.phi_arr_radm2,
        synth.phi_double_arr_radm2,
        synth.fwhm_rmsf_radm2,
        mask=MASK_THRESHOLD,
        threshold=CLEAN_THRESHOLD,
        fdf_noise=CLEAN_THRESHOLD,
        cycle_factor=0.2,
        noise_samples=64,
        clark=False,
    )
    clean_results.model_fdf_cube.compute(scheduler="synchronous")
    assert seen
    for options in seen:
        assert (options.cycle_factor, options.noise_samples, options.clark) == (
            0.2,
            64,
            False,
        )


def test_freq_arr_hz_reads_the_spectral_wcs():
    header = Header()
    header["NAXIS"] = 3
    header["NAXIS1"] = 10
    header["NAXIS2"] = 10
    header["NAXIS3"] = 4
    header["CTYPE3"] = "FREQ"
    header["CRVAL3"] = 1.0e9
    header["CDELT3"] = 1.0e6
    header["CRPIX3"] = 1
    header["CUNIT3"] = "Hz"

    freq_arr_hz = _freq_arr_hz(header, n_freq=4)

    np.testing.assert_allclose(freq_arr_hz, [1.000e9, 1.001e9, 1.002e9, 1.003e9])


def write_cube(path, data: NDArray[np.floating]) -> None:
    """Write a cube to FITS in FITS-native big-endian float32."""
    fits.PrimaryHDU(data.astype(">f4")).writeto(path, overwrite=True)


def read_in_bands(path: Path, rows: int) -> da.Array:
    """A cube read in full-width bands of `rows` rows, all channels."""
    n_freq, _, nx = (size for size in fits.getdata(path).shape if size != 1)
    return _read_cube(path, (n_freq, rows, nx))


def read_in_planes(path: Path, many: bool) -> da.Array:
    """A cube read one channel plane per block, or in one block."""
    return _read_channel_planes(path, 1e-9 if many else 256)


@pytest.mark.parametrize(
    "reader",
    [lambda path, many: read_in_bands(path, 1 if many else 64), read_in_planes],
    ids=["spatial", "channel"],
)
def test_readers_emit_one_graph_layer_whatever_the_block_count(tmp_path, reader):
    """The whole block grid is one layer, not a layer per block plus a concatenate."""
    rng = np.random.default_rng(2025)
    path = tmp_path / "cube.fits"
    write_cube(path, rng.normal(0, 1, (8, 64, 4)))

    one_block = reader(path, False)
    many_blocks = reader(path, True)

    assert many_blocks.npartitions > one_block.npartitions
    assert len(one_block.dask.layers) == 1
    assert len(many_blocks.dask.layers) == 1


def rmclean_graph(path, rows: int) -> tuple[float, RMClean3DResults]:
    """Build the RM-CLEAN graph over a cube read in `rows`-tall bands, and time it."""
    n_phi = 5
    cube = read_in_bands(path, rows)
    fdf_dirty_cube = da.map_blocks(
        lambda block: block.astype(np.complex128)[:n_phi],
        cube,
        chunks=((n_phi,), cube.chunks[1], cube.chunks[2]),
        dtype=np.complex128,
    )
    tick = time.perf_counter()
    results = run_rmclean(
        fdf_dirty_cube,
        np.zeros(2 * n_phi - 1, dtype=np.complex128),
        np.linspace(-6, 6, n_phi),
        np.linspace(-12, 12, 2 * n_phi - 1),
        fwhm_rmsf_radm2=1.0,
        mask=MASK_THRESHOLD,
        threshold=CLEAN_THRESHOLD,
    )
    return time.perf_counter() - tick, results


def test_rmclean_graph_build_stays_linear_in_chunk_count(tmp_path):
    """Quadrupling the chunk count must not blow up graph building."""
    n_freq, ny, nx = 4, 8192, 8
    path = tmp_path / "cube.fits"
    write_cube(path, np.zeros((n_freq, ny, nx)))

    def best_of(rows: int) -> float:
        # Min over repeats: a loaded runner inflates individual builds, but
        # nothing makes one spuriously fast.
        return min(rmclean_graph(path, rows)[0] for _ in range(5))

    coarse_time = best_of(16)
    fine_time = best_of(4)

    _, coarse = rmclean_graph(path, 16)
    _, fine = rmclean_graph(path, 4)
    assert fine.clean_fdf_cube.npartitions == 4 * coarse.clean_fdf_cube.npartitions
    # Layers stay flat; only the number of tasks in them grows.
    assert len(fine.clean_fdf_cube.dask.layers) == len(
        coarse.clean_fdf_cube.dask.layers
    )
    # 4x the chunks is ~4x the tasks to build if linear, ~16x if quadratic (the
    # per-layer version came in around 15x). 8x splits them on a log scale, so
    # a busy runner stays under it and a quadratic build cannot.
    assert fine_time < 8 * coarse_time, (coarse_time, fine_time)


# (n_freq, ny, nx) of the squeezed cube used by the degenerate-axis matrix.
DEGEN_NF, DEGEN_NY, DEGEN_NX = 13, 17, 11

DEGENERATE_SHAPES = {
    "plain-3d": (DEGEN_NF, DEGEN_NY, DEGEN_NX),
    "leading": (1, DEGEN_NF, DEGEN_NY, DEGEN_NX),
    # The ASKAP/CASA dummy-Stokes layout.
    "middle": (DEGEN_NF, 1, DEGEN_NY, DEGEN_NX),
    "trailing": (DEGEN_NF, DEGEN_NY, DEGEN_NX, 1),
    "several": (1, DEGEN_NF, 1, DEGEN_NY, DEGEN_NX, 1),
}


@pytest.mark.parametrize(
    "reader",
    [lambda path, many: read_in_bands(path, 1 if many else DEGEN_NY), read_in_planes],
    ids=["spatial", "channel"],
)
@pytest.mark.parametrize("many", [True, False], ids=["many-chunks", "one-chunk"])
@pytest.mark.parametrize(
    "disk_shape", list(DEGENERATE_SHAPES.values()), ids=list(DEGENERATE_SHAPES)
)
def test_readers_drop_degenerate_axes(tmp_path, reader, many: bool, disk_shape):
    """Both readers return the squeezed cube whatever the degenerate-axis layout."""
    expected = np.arange(DEGEN_NF * DEGEN_NY * DEGEN_NX, dtype=">f4").reshape(
        DEGEN_NF, DEGEN_NY, DEGEN_NX
    )
    path = tmp_path / "cube.fits"
    fits.PrimaryHDU(expected.reshape(disk_shape)).writeto(path)

    arr = reader(path, many)

    assert arr.shape == (DEGEN_NF, DEGEN_NY, DEGEN_NX)
    # Both halves of the matrix have to bite: one block for the big target,
    # many for the small one.
    assert (int(np.prod(arr.numblocks)) == 1) != many
    np.testing.assert_array_equal(arr.compute(), expected)


@pytest.mark.parametrize("dtype", [">f4", ">f8", ">i2"])
def test_readers_agree_byte_for_byte_across_dtypes(tmp_path, dtype: str):
    """Each on-disk dtype reads back natively, with no astype layer, in both readers."""
    expected = (
        np.arange(DEGEN_NF * DEGEN_NY * DEGEN_NX)
        .reshape(DEGEN_NF, DEGEN_NY, DEGEN_NX)
        .astype(dtype)
    )
    path = tmp_path / "cube.fits"
    fits.PrimaryHDU(expected.reshape(DEGEN_NF, 1, DEGEN_NY, DEGEN_NX)).writeto(path)

    spatial = read_in_bands(path, 1)
    channels = read_in_planes(path, True)

    assert spatial.dtype == np.dtype(dtype).newbyteorder("=")
    prefixes = {str(key[0]).split("-")[0] for key in spatial.__dask_graph__()}
    assert not any("astype" in prefix for prefix in prefixes), prefixes
    np.testing.assert_array_equal(spatial.compute(), expected)
    np.testing.assert_array_equal(channels.compute(), spatial.compute())


@pytest.fixture
def qu_fits_cubes(
    tmp_path: Path, synthetic_cube: SyntheticCube, fits_cube: Callable[..., Path]
) -> dict[str, Path]:
    """Stokes Q/U/I FITS cubes with a usable spectral WCS."""
    return {
        name: fits_cube(tmp_path / f"{name}.fits", data, synthetic_cube.freq_arr_hz)
        for name, data in (
            ("q", synthetic_cube.stokes_q),
            ("u", synthetic_cube.stokes_u),
            ("i", np.ones_like(synthetic_cube.stokes_q)),
        )
    }


def test_rmsynth_3d_from_fits_reads_at_the_final_chunking(
    tmp_path, synthetic_cube: SyntheticCube
):
    """Reading straight into the FDF's chunking leaves nothing to rechunk."""
    freq_arr_hz = synthetic_cube.freq_arr_hz
    header = Header()
    header["CTYPE3"] = "FREQ"
    header["CRVAL3"] = freq_arr_hz[0]
    header["CDELT3"] = freq_arr_hz[1] - freq_arr_hz[0]
    header["CRPIX3"] = 1
    header["CUNIT3"] = "Hz"
    for name, data in (
        ("q", synthetic_cube.stokes_q),
        ("u", synthetic_cube.stokes_u),
        ("i", np.ones_like(synthetic_cube.stokes_q)),
    ):
        fits.PrimaryHDU(data.astype(">f4"), header=header).writeto(
            tmp_path / f"{name}.fits"
        )

    synth = rmsynth_3d_from_fits(
        tmp_path / "q.fits",
        tmp_path / "u.fits",
        stokes_i_file=tmp_path / "i.fits",
        stokes_i_snr_cut=None,
        d_phi_radm2=D_PHI_RADM2,
        phi_max_radm2=250.0,
        per_pixel_rmsf=True,
    )
    clean = run_rmclean_from_synth(synth)

    # Full image width, so only rows were chosen and the read delivers them.
    assert synth.fdf_dirty_cube.chunksize[2] == synthetic_cube.stokes_q.shape[2]
    assert not any(
        "rechunk" in str(key) for key in clean.clean_fdf_cube.__dask_graph__()
    )


def test_rmsynth_3d_from_fits_on_a_dummy_stokes_axis(
    tmp_path, synthetic_cube: SyntheticCube
):
    """End-to-end on the ASKAP (n_freq, 1, ny, nx) layout with noise weighting."""
    freq_arr_hz = synthetic_cube.freq_arr_hz
    header = Header()
    header["CTYPE3"] = "FREQ"
    header["CRVAL3"] = freq_arr_hz[0]
    header["CDELT3"] = freq_arr_hz[1] - freq_arr_hz[0]
    header["CRPIX3"] = 1
    header["CUNIT3"] = "Hz"

    for name, data in (("q", synthetic_cube.stokes_q), ("u", synthetic_cube.stokes_u)):
        fits.PrimaryHDU(data[:, np.newaxis].astype(">f4"), header=header).writeto(
            tmp_path / f"{name}.fits"
        )

    synth = rmsynth_3d_from_fits(
        tmp_path / "q.fits",
        tmp_path / "u.fits",
        d_phi_radm2=D_PHI_RADM2,
        phi_max_radm2=250.0,
    )
    fdf_cube = synth.fdf_dirty_cube.compute()

    peak_rm = synth.phi_arr_radm2[np.abs(fdf_cube).argmax(axis=0)]
    np.testing.assert_allclose(
        peak_rm, synthetic_cube.rm_map, atol=2 * synth.fwhm_rmsf_radm2
    )


def test_weight_as_stokes_i_error_is_quiet_outside_the_beam(tmp_path):
    """A zeroed linmos weight blanks the pixels outside the beam, and warns nothing."""
    rng = np.random.default_rng(2025)
    freq_arr_hz = (np.arange(744, 1032, 6) * 1e6).astype(np.float64)
    ny = nx = 12
    alpha = -0.9
    cutoff = 3.0
    ref_freq_hz = float(np.median(freq_arr_hz))

    yy, xx = np.mgrid[0:ny, 0:nx]
    radius = np.hypot(yy - (ny - 1) / 2, xx - (nx - 1) / 2)
    inside = radius <= cutoff
    taper = np.where(inside, np.exp(-(radius**2) / (2 * cutoff**2)), 0.0)
    weight = np.repeat(taper[np.newaxis], freq_arr_hz.size, axis=0)

    spectrum = (freq_arr_hz / ref_freq_hz)[:, np.newaxis, np.newaxis] ** alpha
    stokes_i = np.broadcast_to(2.0 * spectrum, weight.shape).copy()
    rm_map = rng.uniform(-100, 100, (ny, nx))
    angle = 2 * rm_map[np.newaxis] * freq_to_lambda2(freq_arr_hz)[:, None, None]
    stokes_q = 0.5 * np.cos(angle) * stokes_i
    stokes_u = 0.5 * np.sin(angle) * stokes_i

    header = Header()
    header["CTYPE3"] = "FREQ"
    header["CRVAL3"] = freq_arr_hz[0]
    header["CDELT3"] = freq_arr_hz[1] - freq_arr_hz[0]
    header["CRPIX3"] = 1
    header["CUNIT3"] = "Hz"
    for name, data in (
        ("q", stokes_q),
        ("u", stokes_u),
        ("i", stokes_i),
        ("weight", weight),
    ):
        fits.PrimaryHDU(data.astype(">f4"), header=header).writeto(
            tmp_path / f"{name}.fits"
        )

    synth = rmsynth_3d_from_fits(
        tmp_path / "q.fits",
        tmp_path / "u.fits",
        stokes_i_file=tmp_path / "i.fits",
        stokes_i_error_file=tmp_path / "weight.fits",
        noise_files_are_weight=True,
        d_phi_radm2=D_PHI_RADM2,
        phi_max_radm2=150.0,
        fit_order=1,
        stokes_i_snr_cut=None,
    )
    alpha_map = require(synth.stokes_i_alpha_map)

    # Inverting the zero weight is a blanked division on this path.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        computed = alpha_map.compute()
        fdf_cube = synth.fdf_dirty_cube.compute()
    blanked = [
        str(warning.message)
        for warning in caught
        if issubclass(warning.category, RuntimeWarning)
        and (
            "divide by zero" in str(warning.message)
            or "invalid value encountered in divide" in str(warning.message)
        )
    ]
    assert blanked == []

    # An infinite error leaves the fit nothing to weight or cut against, so
    # those pixels report no alpha and, with no Stokes I correction, no FDF.
    assert np.all(np.isnan(computed[~inside]))
    np.testing.assert_allclose(computed[inside], alpha, atol=1e-5)
    assert np.all(np.isnan(fdf_cube[:, ~inside]))
    assert np.all(np.isfinite(fdf_cube[:, inside]))


def test_channel_noise_from_channel_chunks_matches_whole_cube(
    tmp_path, chunked: Callable[..., da.Array]
):
    """Per-channel noise off a channel-chunked read matches a whole-cube reduction."""
    rng = np.random.default_rng(2025)
    n_freq, ny, nx = 8, 16, 16
    stokes_q = rng.normal(0, 1, (n_freq, ny, nx))
    stokes_u = rng.normal(0, 1, (n_freq, ny, nx))
    q_path, u_path = tmp_path / "q.fits", tmp_path / "u.fits"
    write_cube(q_path, stokes_q)
    write_cube(u_path, stokes_u)

    q_chunked = _read_channel_planes(q_path, 2 * ny * nx * 4 / 1024**2)
    u_chunked = _read_channel_planes(u_path, 2 * ny * nx * 4 / 1024**2)
    assert q_chunked.chunks[0] == (2, 2, 2, 2)
    chunked_noise = estimate_channel_noise_mad(q_chunked, u_chunked)

    whole_cube_noise = estimate_channel_noise_mad(
        chunked(stokes_q, -1, -1),
        chunked(stokes_u, -1, -1),
    )
    np.testing.assert_allclose(chunked_noise, whole_cube_noise, rtol=1e-6)


def test_a_store_without_a_header_is_rejected(tmp_path):
    """A store written by anything else has no WCS, so it cannot be read as a cube."""
    store = tmp_path / "headerless.zarr"
    zarr.create_array(store=str(store), shape=(2, 2, 2), chunks=(2, 2, 2), dtype="f4")

    with pytest.raises(ValueError, match="carries no FITS header"):
        _read_image(store)


def test_rmsynth_3d_from_fits_takes_the_noise_from_error_cubes(
    qu_fits_cubes, tmp_path, synthetic_cube
):
    """Q/U error cubes give the per-pixel noise, instead of estimating it."""
    header = fits.getheader(qu_fits_cubes["q"])
    for name in ("q_error", "u_error"):
        fits.PrimaryHDU(
            np.full_like(synthetic_cube.stokes_q, 0.5).astype(">f4"), header=header
        ).writeto(tmp_path / f"{name}.fits")

    results = rmsynth_3d_from_fits(
        qu_fits_cubes["q"],
        qu_fits_cubes["u"],
        stokes_q_error_file=tmp_path / "q_error.fits",
        stokes_u_error_file=tmp_path / "u_error.fits",
        d_phi_radm2=D_PHI_RADM2,
        phi_max_radm2=150.0,
    )

    assert np.isfinite(results.fdf_dirty_cube.compute()).any()


def test_rmsynth_3d_from_fits_estimates_the_stokes_i_noise(qu_fits_cubes):
    """With no Stokes I error cube, the noise comes from the cube itself."""

    results = rmsynth_3d_from_fits(
        qu_fits_cubes["q"],
        qu_fits_cubes["u"],
        stokes_i_file=qu_fits_cubes["i"],
        estimate_stokes_i_noise=True,
        stokes_i_snr_cut=None,
        d_phi_radm2=D_PHI_RADM2,
        phi_max_radm2=150.0,
    )

    assert np.isfinite(results.fdf_dirty_cube.compute()).any()


def test_rmsynth_3d_from_fits_reads_a_zarr_store_as_written(qu_fits_cubes, tmp_path):
    """A store written by dafits gives the FDF the FITS cubes give."""
    from_fits = rmsynth_3d_from_fits(
        qu_fits_cubes["q"],
        qu_fits_cubes["u"],
        d_phi_radm2=D_PHI_RADM2,
        phi_max_radm2=150.0,
    )
    stores = {}
    for name in ("q", "u"):
        stores[name] = tmp_path / f"{name}.zarr"
        dafits.zarr.fits_to_zarr(
            qu_fits_cubes[name], stores[name], chunks=(-1, 2, 4), overwrite=True
        )
    from_zarr = rmsynth_3d_from_fits(
        stores["q"], stores["u"], d_phi_radm2=D_PHI_RADM2, phi_max_radm2=150.0
    )

    assert from_zarr.fdf_dirty_cube.chunksize[1:] == (2, 4)
    # float32 cubes, summed in differently shaped blocks
    np.testing.assert_allclose(
        from_zarr.fdf_dirty_cube.compute(),
        from_fits.fdf_dirty_cube.compute(),
        rtol=1e-5,
        atol=1e-6,
    )


def test_rmsynth_3d_from_fits_converts_to_zarr_on_request(qu_fits_cubes):
    """Converting first must not change the answer, only where it is read from."""
    plain = rmsynth_3d_from_fits(
        qu_fits_cubes["q"],
        qu_fits_cubes["u"],
        stokes_i_file=qu_fits_cubes["i"],
        stokes_i_snr_cut=None,
        d_phi_radm2=D_PHI_RADM2,
        phi_max_radm2=150.0,
    )
    converted = rmsynth_3d_from_fits(
        qu_fits_cubes["q"],
        qu_fits_cubes["u"],
        stokes_i_file=qu_fits_cubes["i"],
        stokes_i_snr_cut=None,
        d_phi_radm2=D_PHI_RADM2,
        phi_max_radm2=150.0,
        convert_to_zarr=True,
    )

    # Named after the cube it came from, so two cubes cannot collide.
    assert qu_fits_cubes["q"].with_suffix(".zarr").is_dir()
    assert qu_fits_cubes["u"].with_suffix(".zarr").is_dir()
    assert converted.fdf_dirty_cube.chunksize == plain.fdf_dirty_cube.chunksize
    np.testing.assert_array_equal(
        converted.fdf_dirty_cube.compute(), plain.fdf_dirty_cube.compute()
    )


def test_rmsynth_3d_from_fits_names_the_io_extra_without_dafits(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *args: None if name == "dafits" else find_spec(name, *args),
    )
    with pytest.raises(
        ModuleNotFoundError, match=r"needs dafits: pip install 'rm-lite\[io\]'"
    ):
        rmsynth_3d_from_fits(tmp_path / "q.fits", tmp_path / "u.fits")


def test_read_image_refuses_a_table(tmp_path):
    path = tmp_path / "table.fits"
    column = fits.Column(name="FLUX", format="E", array=np.zeros(3))
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns([column])]).writeto(
        path
    )
    with pytest.raises(TypeError, match="holds a table"):
        _read_image(path)


def test_rmsynth_3d_from_fits_refuses_more_than_three_long_axes(tmp_path):
    path = tmp_path / "cube.fits"
    write_cube(path, np.zeros((2, 3, 4, 5)))
    with pytest.raises(ValueError, match="Expected a 3D"):
        rmsynth_3d_from_fits(path, path)


def test_rmsynth_3d_from_fits_needs_both_error_cubes(qu_fits_cubes):
    with pytest.raises(ValueError, match="Must pass both Q and U error file"):
        rmsynth_3d_from_fits(
            qu_fits_cubes["q"],
            qu_fits_cubes["u"],
            stokes_q_error_file=qu_fits_cubes["q"],
        )


def test_rmsynth_3d_from_fits_takes_error_cubes_as_weights_on_request(
    qu_fits_cubes, tmp_path, synthetic_cube
):
    """Weights of 4 give the FDF that errors of 0.5 do."""
    header = fits.getheader(qu_fits_cubes["q"])
    for name, value in (("error", 0.5), ("weight", 4.0)):
        fits.PrimaryHDU(
            np.full_like(synthetic_cube.stokes_q, value).astype(">f4"), header=header
        ).writeto(tmp_path / f"{name}.fits")

    def fdf(name: str, noise_files_are_weight: bool) -> NDArray[np.complex128]:
        results = rmsynth_3d_from_fits(
            qu_fits_cubes["q"],
            qu_fits_cubes["u"],
            stokes_q_error_file=tmp_path / f"{name}.fits",
            stokes_u_error_file=tmp_path / f"{name}.fits",
            noise_files_are_weight=noise_files_are_weight,
            d_phi_radm2=D_PHI_RADM2,
            phi_max_radm2=150.0,
        )
        return np.asarray(results.fdf_dirty_cube.compute())

    np.testing.assert_allclose(fdf("weight", True), fdf("error", False))


def test_rmsynth_3d_from_fits_reads_a_stokes_i_model_cube(
    qu_fits_cubes, synthetic_cube
):
    """A model cube on disk gives the FDF the same model in memory does."""
    model = qu_fits_cubes["i"].with_name("model.fits")
    with fits.open(qu_fits_cubes["i"]) as hdul:
        fits.PrimaryHDU(2 * hdul[0].data, header=hdul[0].header).writeto(model)
    weight_arr = np.ones(synthetic_cube.freq_arr_hz.size)

    from_fits = rmsynth_3d_from_fits(
        qu_fits_cubes["q"],
        qu_fits_cubes["u"],
        stokes_i_model_file=model,
        weight_arr=weight_arr,
        d_phi_radm2=D_PHI_RADM2,
        phi_max_radm2=150.0,
    )
    in_memory = rmsynth_3d(
        stokes_q=da.from_array(synthetic_cube.stokes_q.astype(np.float32)),
        stokes_u=da.from_array(synthetic_cube.stokes_u.astype(np.float32)),
        freq_arr_hz=synthetic_cube.freq_arr_hz,
        stokes_i_model=da.from_array(
            np.full_like(synthetic_cube.stokes_q, 2, dtype=np.float32)
        ),
        weight_arr=weight_arr,
        d_phi_radm2=D_PHI_RADM2,
        phi_max_radm2=150.0,
    )

    np.testing.assert_allclose(
        from_fits.fdf_dirty_cube.compute(),
        in_memory.fdf_dirty_cube.compute(),
        rtol=1e-5,
        atol=1e-6,
    )


@pytest.mark.parametrize("fit_real", [False, True])
def test_fitted_rmsf_width_is_each_pixels_own(
    chunked: Callable[..., da.Array], fit_real: bool
):
    """With per-pixel RMSFs, `do_fit_rmsf` fits each pixel's, as 1D fits each
    spectrum's."""
    freq_arr_hz, stokes_q, stokes_u, weight_arr, inside = mosaic_cube(ny=4, nx=4)
    synth = rmsynth_3d(
        chunked(stokes_q, 2, 2),
        chunked(stokes_u, 2, 2),
        freq_arr_hz,
        weight_arr=weight_arr,
        d_phi_radm2=D_PHI_RADM2,
        per_pixel_rmsf=True,
        do_fit_rmsf=True,
        do_fit_rmsf_real=fit_real,
    )
    fwhm_map = require(synth.fwhm_rmsf_map).compute()
    for j, i in np.ndindex(fwhm_map.shape):
        one = run_rmsynth(
            freq_arr_hz,
            stokes_q[:, j, i] + 1j * stokes_u[:, j, i],
            np.full(freq_arr_hz.size, 1e-3 * (1 + 1j)),
            d_phi_radm2=D_PHI_RADM2,
            phi_max_radm2=float(synth.phi_arr_radm2.max()),
            lam_sq_0_m2=synth.lam_sq_0_m2,
            do_fit_rmsf=True,
            do_fit_rmsf_real=fit_real,
        )
        np.testing.assert_allclose(
            fwhm_map[j, i], one.fdf_parameters["fwhm_rmsf_radm2"].item(), rtol=1e-6
        )
    # Edge pixels lose the low band, so their RMSFs are wider
    assert fwhm_map[0, 0] > fwhm_map[1, 1]


@pytest.mark.filterwarnings("ignore: All channels masked")
@pytest.mark.parametrize("weights", ["per_pixel", "per_channel"])
@pytest.mark.parametrize("with_stokes_i", [False, True])
def test_errors_and_width_use_each_pixels_channels(
    chunked: Callable[..., da.Array], weights: str, with_stokes_i: bool
):
    """A pixel missing part of the band gets the RM error, intrinsic angle error
    and RMSF width that 1D gives the channels it has."""
    freq_arr_hz, stokes_q, stokes_u, weight_arr, inside = mosaic_cube(ny=4, nx=4)
    stokes_i = np.broadcast_to(
        ((freq_arr_hz / 888e6) ** -0.8)[:, None, None], stokes_q.shape
    )
    options: dict[str, Any] = {
        "phi_max_radm2": 500.0,
        "d_phi_radm2": 2.0,
        "lam_sq_0_m2": 0.12,
        "stokes_i_weight_alpha": -0.8,
    }
    cube_options = {
        "stokes_i": chunked(stokes_i, 2, 2),
        "stokes_i_error": np.full(freq_arr_hz.size, 1e-3),
    }
    synth = rmsynth_3d(
        chunked(stokes_q, 2, 2),
        chunked(stokes_u, 2, 2),
        freq_arr_hz,
        weight_arr=weight_arr
        if weights == "per_pixel"
        else np.full(freq_arr_hz.size, 1e6),
        per_pixel_rmsf=True,
        **options,
        **(cube_options if with_stokes_i else {}),
    )
    clean = run_rmclean_from_synth(synth)
    fwhm_map, rm_error_map, pa0_error_map = compute(
        require(synth.fwhm_rmsf_map), clean.peak_rm_error_map, clean.peak_pa0_error_map
    )
    for j, i in np.ndindex(fwhm_map.shape):
        used = inside[:, j, i]
        stokes_i_options = {
            "stokes_i_arr": stokes_i[used, j, i],
            "stokes_i_error_arr": np.full(used.sum(), 1e-3),
        }
        parameters = run_rmclean_from_synth_1d(
            run_rmsynth(
                freq_arr_hz[used],
                (stokes_q + 1j * stokes_u)[used, j, i],
                np.full(used.sum(), 1e-3 * (1 + 1j)),
                **options,
                **(stokes_i_options if with_stokes_i else {}),
            )
        ).fdf_parameters
        for name, value in (
            ("fwhm_rmsf_radm2", fwhm_map),
            ("peak_rm_fit_error", rm_error_map),
            ("peak_pa0_fit_deg_error", pa0_error_map),
        ):
            np.testing.assert_allclose(
                value[j, i], parameters[name].item(), rtol=1e-3, err_msg=name
            )
    # The corners lose the top of the band
    assert rm_error_map[0, 0] > 1.2 * rm_error_map[1, 1]


@pytest.mark.filterwarnings("ignore: All channels masked")
def test_rmclean_3d_uses_each_pixels_rmsf_width(chunked: Callable[..., da.Array]):
    """A width map restores and measures each pixel with its own width."""
    freq_arr_hz, stokes_q, stokes_u, weight_arr, _ = mosaic_cube(ny=4, nx=4)
    synth = rmsynth_3d(
        chunked(stokes_q, 2, 2),
        chunked(stokes_u, 2, 2),
        freq_arr_hz,
        weight_arr=weight_arr,
        d_phi_radm2=D_PHI_RADM2,
        per_pixel_rmsf=True,
        do_fit_rmsf=True,
    )
    fwhm_map = require(synth.fwhm_rmsf_map)
    clean = run_rmclean(
        synth.fdf_dirty_cube,
        synth.rmsf_arr,
        synth.phi_arr_radm2,
        synth.phi_double_arr_radm2,
        fwhm_map,
        mask=MASK_THRESHOLD,
        threshold=CLEAN_THRESHOLD,
        fdf_noise=1e-3,
        per_pixel_rmsf=synth.per_pixel_rmsf,
    )
    dirty_cube, rmsf_cube, fwhm_arr, clean_cube, peak_rm_error_map = compute(
        synth.fdf_dirty_cube,
        require(synth.rmsf_cube),
        fwhm_map,
        clean.clean_fdf_cube,
        clean.peak_rm_error_map,
    )
    for j, i in np.ndindex(fwhm_arr.shape):
        ref = rmclean(
            RMSynthArrays(
                dirty_fdf_arr=dirty_cube[:, j, i],
                phi_arr_radm2=synth.phi_arr_radm2,
                rmsf_arr=rmsf_cube[:, j, i],
                phi_double_arr_radm2=synth.phi_double_arr_radm2,
                fwhm_rmsf_arr=np.array(fwhm_arr[j, i]),
            ),
            RMCleanOptions(
                mask=MASK_THRESHOLD, threshold=CLEAN_THRESHOLD, fdf_noise=1e-3
            ),
        )
        np.testing.assert_allclose(clean_cube[:, j, i], ref.clean_fdf_arr, atol=1e-8)
        peaks = calc_faraday_peaks(
            clean_cube[:, j, i],
            synth.phi_arr_radm2,
            fwhm_rmsf_radm2=fwhm_arr[j, i],
            fdf_error=1e-3,
        )
        np.testing.assert_allclose(
            peak_rm_error_map[j, i], peaks.peak_rm_error_radm2, rtol=1e-10
        )
