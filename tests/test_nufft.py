"""Tests for the NUFFT sections"""

from __future__ import annotations

import contextlib
from time import time
from typing import Any, Literal, NamedTuple

import numpy as np
import pytest
from numpy.typing import NDArray
from rm_lite.utils.logging import logger
from rm_lite.utils.synthesis import (
    get_rmsf_nufft,
    make_double_phi_arr,
    nufft_over_phi,
    rmsynth_nufft,
)
from tqdm import trange


class FakeData(NamedTuple):
    """Fake data for testing RM-synthesis"""

    freq: NDArray[np.floating]
    """Frequency array (Hz)"""
    lsq: NDArray[np.floating]
    """Wavelength^2 array (m^2)"""
    rm: float
    """Rotation Measure (rad/m^2)"""
    stokes_q: NDArray[np.floating]
    """Stokes Q array"""
    stokes_u: NDArray[np.floating]
    """Stokes U array"""
    weights: NDArray[np.floating]
    """Weights array"""
    lsq_0: float
    """Weighted mean of lsq"""
    phis: NDArray[np.floating]
    """Faraday depth array (rad/m^2)"""


def do_rmsynth_planes_old(
    dataQ,
    dataU,
    lambdaSqArr_m2,
    phiArr_radm2,
    weightArr=None,
    lam0Sq_m2=None,
    verbose=False,
    log=print,
):
    """Perform RM-synthesis on Stokes Q and U cubes, a plane at a time."""

    # Work in the precision of the inputs
    dtFloat = np.result_type(dataQ, dataU, lambdaSqArr_m2)
    dtComplex = np.result_type(dtFloat, np.complex64)

    # Set the weight array
    if weightArr is None:
        weightArr = np.ones(lambdaSqArr_m2.shape, dtype=dtFloat)
    weightArr = np.where(np.isnan(weightArr), 0.0, weightArr)

    # Sanity check on array sizes
    if weightArr.shape != lambdaSqArr_m2.shape:
        log("Err: Lambda^2 and weight arrays must be the same shape.")
        return None, None
    if dataQ.shape != dataU.shape:
        log("Err: Stokes Q and U data arrays must be the same shape.")
        return None, None
    nDims = len(dataQ.shape)
    if not nDims <= 3:
        log("Err: data dimensions must be <= 3.")
        return None, None
    if dataQ.shape[0] != lambdaSqArr_m2.shape[0]:
        log(
            f"Err: Data depth does not match lambda^2 vector ({dataQ.shape[0]} vs {lambdaSqArr_m2.shape[0]}).",
            end=" ",
        )
        log("     Check that data is in [z, y, x] order.")
        return None, None

    # Reshape the data arrays to 3 dimensions
    if nDims == 1:
        dataQ = np.reshape(dataQ, (dataQ.shape[0], 1, 1))
        dataU = np.reshape(dataU, (dataU.shape[0], 1, 1))
    elif nDims == 2:
        dataQ = np.reshape(dataQ, (dataQ.shape[0], dataQ.shape[1], 1))
        dataU = np.reshape(dataU, (dataU.shape[0], dataU.shape[1], 1))

    # Create a complex polarised cube, B&dB Eqns. (8) and (14)
    # Array has dimensions [nFreq, nY, nX]
    pCube = (dataQ + 1j * dataU) * weightArr[:, np.newaxis, np.newaxis]

    # Check for NaNs (flagged data) in the cube & set to zero
    mskCube = np.isnan(pCube)
    pCube = np.nan_to_num(pCube)

    # If full planes are flagged then set corresponding weights to zero
    mskPlanes = np.sum(np.sum(~mskCube, axis=1), axis=1)
    mskPlanes = np.where(mskPlanes == 0, 0, 1)
    weightArr *= mskPlanes

    # Initialise the complex Faraday Dispersion Function cube
    nX = dataQ.shape[-1]
    nY = dataQ.shape[-2]
    nPhi = phiArr_radm2.shape[0]
    FDFcube = np.zeros((nPhi, nY, nX), dtype=dtComplex)

    # lam0Sq_m2 is the weighted mean of lambda^2 distribution (B&dB Eqn. 32)
    # Calculate a global lam0Sq_m2 value, ignoring isolated flagged voxels
    K = 1.0 / np.sum(weightArr)
    if lam0Sq_m2 is None:
        lam0Sq_m2 = K * np.sum(weightArr * lambdaSqArr_m2)
    if not np.isfinite(lam0Sq_m2):  # Can happen if all channels are NaNs/zeros
        lam0Sq_m2 = 0.0

    # The K value used to scale each FDF spectrum must take into account
    # flagged voxels data in the datacube and can be position dependent
    weightCube = np.invert(mskCube) * weightArr[:, np.newaxis, np.newaxis]
    with np.errstate(divide="ignore", invalid="ignore"):
        KArr = np.true_divide(1.0, np.sum(weightCube, axis=0))
        KArr[KArr == np.inf] = 0
        KArr = np.nan_to_num(KArr)

    # Do the RM-synthesis on each plane
    a = lambdaSqArr_m2 - lam0Sq_m2
    for i in trange(nPhi, desc="Running RM-synthesis by channel", disable=not verbose):
        arg = np.exp(-2.0j * phiArr_radm2[i] * a)[:, np.newaxis, np.newaxis]
        FDFcube[i, :, :] = KArr * np.sum(pCube * arg, axis=0)

    # Check for pixels that have Re(FDF)=Im(FDF)=0. across ALL Faraday depths
    # These pixels will be changed to NaN in the output
    zeromap = np.all(FDFcube == 0.0, axis=0)
    zeropxlist = np.where(zeromap)
    if np.shape(zeropxlist)[1] != 0:
        FDFcube[:, zeropxlist[0], zeropxlist[1]] = np.nan + 1.0j * np.nan

    # Remove redundant dimensions in the FDF array
    FDFcube = np.squeeze(FDFcube)

    return FDFcube, lam0Sq_m2


def extrap(x, xp, yp):
    """Wrapper to allow np.interp to linearly extrapolate at function ends."""

    y = np.interp(x, xp, yp)
    y = np.where(x < xp[0], yp[0] + (x - xp[0]) * (yp[0] - yp[1]) / (xp[0] - xp[1]), y)
    return np.where(
        x > xp[-1], yp[-1] + (x - xp[-1]) * (yp[-1] - yp[-2]) / (xp[-1] - xp[-2]), y
    )


def get_rmsf_planes_old(
    lambdaSqArr_m2,
    phiArr_radm2,
    weightArr=None,
    mskArr=None,
    lam0Sq_m2=None,
    double=True,
    verbose=False,
    log=print,
):
    """Calculate the Rotation Measure Spread Function from inputs."""

    # Work in the precision of the inputs
    dtFloat = np.result_type(lambdaSqArr_m2, phiArr_radm2)
    dtComplex = np.result_type(dtFloat, np.complex64)

    # For cleaning the RMSF should extend by 1/2 on each side in phi-space
    phi2Arr = make_double_phi_arr(phiArr_radm2) if double else phiArr_radm2

    # Set the weight array
    if weightArr is None:
        weightArr = np.ones(lambdaSqArr_m2.shape, dtype=dtFloat)
    weightArr = np.where(np.isnan(weightArr), 0.0, weightArr)

    # Set the mask array (default to 1D, no masked channels)
    if mskArr is None:
        mskArr = np.zeros_like(lambdaSqArr_m2, dtype="bool")
        nDims = 1
    else:
        mskArr = mskArr.astype("bool")
        nDims = len(mskArr.shape)

    # Sanity checks on array sizes
    if weightArr.shape != lambdaSqArr_m2.shape:
        log("Err: wavelength^2 and weight arrays must be the same shape.")
        return None, None, None, None
    if not nDims <= 3:
        log("Err: mask dimensions must be <= 3.")
        return None, None, None, None
    if mskArr.shape[0] != lambdaSqArr_m2.shape[0]:
        log(
            f"Err: mask depth does not match lambda^2 vector ({mskArr.shape[0]} vs {lambdaSqArr_m2.shape[-1]}).",
            end=" ",
        )
        log("     Check that the mask is in [z, y, x] order.")
        return None, None, None, None

    # Reshape the mask array to 3 dimensions
    if nDims == 1:
        mskArr = np.reshape(mskArr, (mskArr.shape[0], 1, 1))
    elif nDims == 2:
        mskArr = np.reshape(mskArr, (mskArr.shape[0], mskArr.shape[1], 1))

    # Create a unit cube for use in RMSF calculation (negative of mask)
    # CVE: unit cube removed: it wasn't accurate for non-uniform weights, and was no longer used

    # Initialise the complex RM Spread Function cube
    nX = mskArr.shape[-1]
    nY = mskArr.shape[-2]
    nPix = nX * nY
    nPhi = phi2Arr.shape[0]
    RMSFcube = np.ones((nPhi, nY, nX), dtype=dtComplex)

    # If full planes are flagged then set corresponding weights to zero
    xySum = np.sum(np.sum(mskArr, axis=1), axis=1)
    mskPlanes = np.where(xySum == nPix, 0, 1)
    weightArr *= mskPlanes

    # Check for isolated clumps of flags (# flags in a plane not 0 or nPix)
    flagTotals = np.unique(xySum).tolist()
    with contextlib.suppress(Exception):
        flagTotals.remove(0)
    with contextlib.suppress(Exception):
        flagTotals.remove(nPix)
    do1Dcalc = True
    if len(flagTotals) > 0:
        do1Dcalc = False

    # lam0Sq is the weighted mean of LambdaSq distribution (B&dB Eqn. 32)
    # Calculate a single lam0Sq_m2 value, ignoring isolated flagged voxels
    K = 1.0 / np.nansum(weightArr)
    if lam0Sq_m2 is None:
        lam0Sq_m2 = K * np.nansum(weightArr * lambdaSqArr_m2)

    # Calculate the analytical FWHM width of the main lobe
    fwhmRMSF = 3.8 / (np.nanmax(lambdaSqArr_m2) - np.nanmin(lambdaSqArr_m2))

    # Do a simple 1D calculation and replicate along X & Y axes
    if do1Dcalc:
        if verbose:
            log("Calculating 1D RMSF and replicating along X & Y axes.")

        # Calculate the RMSF
        a = (-2.0 * 1j * phi2Arr).astype(dtComplex)
        b = lambdaSqArr_m2 - lam0Sq_m2
        RMSFArr = K * np.sum(weightArr * np.exp(np.outer(a, b)), 1)

        # Fit the RMSF main lobe
        fitStatus = -1

        # Replicate along X and Y axes
        RMSFcube = np.tile(RMSFArr[:, np.newaxis, np.newaxis], (1, nY, nX))
        fwhmRMSFArr = np.ones((nY, nX), dtype=dtFloat) * fwhmRMSF
        statArr = np.ones((nY, nX), dtype="int") * fitStatus

    # Calculate the RMSF at each pixel
    else:
        if verbose:
            log()

        # The K value used to scale each RMSF must take into account
        # isolated flagged voxels data in the datacube
        weightCube = np.invert(mskArr) * weightArr[:, np.newaxis, np.newaxis]
        with np.errstate(divide="ignore", invalid="ignore"):
            KArr = np.true_divide(1.0, np.sum(weightCube, axis=0))
            KArr[KArr == np.inf] = 0
            KArr = np.nan_to_num(KArr)

        # Calculate the RMSF for each plane
        a = lambdaSqArr_m2 - lam0Sq_m2
        for i in trange(nPhi, desc="Calculating RMSF by channel", disable=not verbose):
            arg = np.exp(-2.0j * phi2Arr[i] * a)[:, np.newaxis, np.newaxis]
            RMSFcube[i, :, :] = KArr * np.sum(weightCube * arg, axis=0)

        # Default to the analytical RMSF
        fwhmRMSFArr = np.ones((nY, nX), dtype=dtFloat) * fwhmRMSF
        statArr = np.ones((nY, nX), dtype="int") * (-1)

    # Remove redundant dimensions
    RMSFcube = np.squeeze(RMSFcube)
    fwhmRMSFArr = np.squeeze(fwhmRMSFArr)
    statArr = np.squeeze(statArr)

    return RMSFcube, phi2Arr, fwhmRMSFArr, statArr


@pytest.fixture
def fake_data() -> FakeData:
    # Set up
    freq = (np.arange(744, 1032, 1) * 1e6).astype(np.float64)
    lsq = ((2.998e8 / freq) ** 2).astype(np.float64)
    rm = -100

    # Make fake data
    quArr = 1 * np.exp(2j * (np.radians(0) + rm * lsq))
    stokes_q = quArr.real
    stokes_u = quArr.imag
    weights = np.ones_like(freq)
    lsq_0 = np.average(lsq, weights=weights)
    phis = np.linspace(-500, 500, 10_000)

    return FakeData(
        freq=freq,
        lsq=lsq,
        rm=rm,
        stokes_q=stokes_q,
        stokes_u=stokes_u,
        weights=weights,
        lsq_0=lsq_0,
        phis=phis,
    )


def relative_error(actual: NDArray[Any], desired: NDArray[Any]) -> float:
    """L2 error of `actual` relative to `desired`, the measure finufft bounds."""
    return float(np.linalg.norm(actual - desired) / np.linalg.norm(desired))


NUFFT_TOLERANCE = {np.float64: 1e-11, np.float32: 1e-6}
"""Relative error allowed of the NUFFT, by the precision of the data"""


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_rmsynth(fake_data: FakeData, dtype: type[np.floating]) -> None:
    """The NUFFT FDF matches a double-precision DFT."""
    tick = time()
    FDFcube = rmsynth_nufft(
        complex_pol_arr=(fake_data.stokes_q + 1j * fake_data.stokes_u).astype(
            np.result_type(dtype, np.complex64)
        ),
        lambda_sq_arr_m2=fake_data.lsq,
        phi_arr_radm2=fake_data.phis,
        weight_arr=fake_data.weights.astype(dtype),
        lam_sq_0_m2=fake_data.lsq_0,
    )
    tock = time()
    msg = f"Time taken for NUFFT: {(tock - tick) * 1000:0.2f} ms"
    logger.info(msg)

    tick = time()
    FDFcube_old, lam0Sq_m2_old = do_rmsynth_planes_old(  # type: ignore[no-untyped-call]
        dataQ=fake_data.stokes_q,
        dataU=fake_data.stokes_u,
        lambdaSqArr_m2=fake_data.lsq,
        phiArr_radm2=fake_data.phis,
        weightArr=fake_data.weights,
        lam0Sq_m2=fake_data.lsq_0,
    )
    tock = time()
    msg = f"Time taken for DFT: {(tock - tick) * 1000:0.2f} ms"
    logger.info(msg)

    assert relative_error(FDFcube, FDFcube_old) <= NUFFT_TOLERANCE[dtype]


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_rmsf(fake_data: FakeData, dtype: type[np.floating]):
    """The NUFFT RMSF matches a double-precision DFT."""
    tick = time()
    RMSFcube, phi2Arr, fwhmRMSFArr, statArr = get_rmsf_nufft(
        lambda_sq_arr_m2=fake_data.lsq,
        phi_arr_radm2=fake_data.phis,
        weight_arr=fake_data.weights.astype(dtype),
        lam_sq_0_m2=fake_data.lsq_0,
    )
    tock = time()
    msg = f"Time taken for NUFFT: {(tock - tick) * 1000:0.2f} ms"
    logger.info(msg)

    tick = time()
    RMSFcube_old, phi2Arr_old, fwhmRMSFArr_old, statArr_old = get_rmsf_planes_old(  # type: ignore[no-untyped-call]
        lambdaSqArr_m2=fake_data.lsq,
        phiArr_radm2=fake_data.phis,
        weightArr=fake_data.weights,
        lam0Sq_m2=fake_data.lsq_0,
    )
    tock = time()
    msg = f"Time taken for DFT: {(tock - tick) * 1000:0.2f} ms"
    logger.info(msg)

    assert np.array_equal(phi2Arr, phi2Arr_old)
    assert relative_error(RMSFcube, RMSFcube_old) <= NUFFT_TOLERANCE[dtype]
    fwhm_tolerance = 100 * np.finfo(dtype).eps
    assert np.allclose(fwhmRMSFArr, fwhmRMSFArr_old, rtol=fwhm_tolerance, atol=0)


def rmsf_for_mask(
    fake_data: FakeData,
    mask_arr: NDArray[np.bool_],
    reuse_rmsf: bool,
    nthreads: int = 1,
) -> NDArray[Any]:
    # rmsf_cube is annotated float64 but is complex128 at runtime, hence NDArray[Any].
    # nthreads=1 is what the dask path uses; at nthreads=0 finufft splits the work
    # differently and the last couple of bits move. See the tolerance case below.
    return get_rmsf_nufft(
        lambda_sq_arr_m2=fake_data.lsq,
        phi_arr_radm2=fake_data.phis,
        weight_arr=fake_data.weights,
        lam_sq_0_m2=fake_data.lsq_0,
        mask_arr=mask_arr,
        reuse_rmsf=reuse_rmsf,
        nthreads=nthreads,
    ).rmsf_cube


def test_rmsf_reuse_matches_per_pixel(fake_data: FakeData):
    """Reuse matches per-pixel exactly, and only when the flagging really is shared."""
    n_freq = fake_data.lsq.size
    ny, nx = 4, 6

    # Uniform flagging: same channels flagged in every pixel
    uniform = np.zeros((n_freq, ny, nx), dtype=bool)
    uniform[2] = True
    uniform[7] = True

    # Same, but one pixel is blanked in every channel (a mosaic edge)
    mixed = uniform.copy()
    mixed[:, 0, 0] = True

    for label, mask_arr, expect_shared in (
        ("uniform", uniform, True),
        ("one blank pixel", mixed, False),
    ):
        flat = mask_arr.reshape(n_freq, -1)
        shared = bool(np.array_equal(flat.all(axis=1), flat.any(axis=1)))
        assert shared is expect_shared, label

        per_pixel = rmsf_for_mask(fake_data, mask_arr, reuse_rmsf=False)
        reused = rmsf_for_mask(fake_data, mask_arr, reuse_rmsf=True)
        assert reused.shape == per_pixel.shape, label
        assert np.array_equal(reused, per_pixel, equal_nan=True), label

    # And the reuse really is a single spectrum repeated, not a coincidence
    reused = rmsf_for_mask(fake_data, uniform, reuse_rmsf=True)
    flat_reused = reused.reshape(reused.shape[0], -1)
    assert np.array_equal(
        flat_reused, np.repeat(flat_reused[:, :1], flat_reused.shape[1], axis=1)
    )


def test_rmsf_reuse_fits_one_spectrum_for_every_pixel(fake_data: FakeData):
    """With `do_fit_rmsf`, sharing fits one spectrum and fans the fit out."""
    n_freq = fake_data.lsq.size
    ny, nx = 3, 5
    mask_arr = np.zeros((n_freq, ny, nx), dtype=bool)
    mask_arr[2] = True

    def _fit(reuse_rmsf: bool) -> tuple[NDArray[Any], NDArray[Any]]:
        result = get_rmsf_nufft(
            lambda_sq_arr_m2=fake_data.lsq,
            phi_arr_radm2=fake_data.phis,
            weight_arr=fake_data.weights,
            lam_sq_0_m2=fake_data.lsq_0,
            mask_arr=mask_arr,
            do_fit_rmsf=True,
            reuse_rmsf=reuse_rmsf,
            nthreads=1,
        )
        return np.asarray(result.fwhm_rmsf_arr), np.asarray(result.fit_status_arr)

    reused_fwhm, reused_status = _fit(reuse_rmsf=True)
    per_pixel_fwhm, per_pixel_status = _fit(reuse_rmsf=False)

    assert reused_fwhm.shape == (ny, nx)
    assert np.isfinite(reused_fwhm).all()
    # One value, held by every pixel, and it is the per-pixel answer.
    assert np.array_equal(reused_fwhm, np.full((ny, nx), reused_fwhm.flat[0]))
    assert np.array_equal(reused_fwhm, per_pixel_fwhm)
    assert np.array_equal(reused_status, per_pixel_status)


def test_rmsf_reuse_at_default_nthreads_is_within_nufft_tolerance(fake_data: FakeData):
    """At finufft's default thread count the two paths agree, but not to the bit."""
    n_freq = fake_data.lsq.size
    uniform = np.zeros((n_freq, 4, 6), dtype=bool)
    uniform[2] = True

    per_pixel = rmsf_for_mask(fake_data, uniform, reuse_rmsf=False, nthreads=0)
    reused = rmsf_for_mask(fake_data, uniform, reuse_rmsf=True, nthreads=0)
    assert np.abs(reused - per_pixel).max() < 1e-9


@pytest.mark.parametrize("dtype", [np.complex128, np.complex64])
@pytest.mark.parametrize("isign", [-1, 1])
@pytest.mark.parametrize(
    "phi_arr_radm2",
    [
        np.linspace(-500, 500, 401),
        np.linspace(-500, 500, 400),
        np.linspace(-5000, 5000, 40_001),
        np.linspace(100, 900, 300),
        np.linspace(500, -500, 401),
        np.sort(np.random.default_rng(1).uniform(-500, 500, 400)),
        np.array([20.0]),
    ],
    ids=["odd", "even", "long", "off zero", "descending", "uneven", "one depth"],
)
def test_nufft_over_phi_matches_a_direct_sum(
    fake_data: FakeData,
    phi_arr_radm2: NDArray[np.floating],
    isign: Literal[-1, 1],
    dtype: type[np.complexfloating],
) -> None:
    rng = np.random.default_rng(2)
    lam_sq_offset_m2 = fake_data.lsq - fake_data.lsq_0
    shape = (3, lam_sq_offset_m2.size)
    strengths = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(dtype)
    phase = 2 * np.outer(lam_sq_offset_m2, phi_arr_radm2)
    result = nufft_over_phi(lam_sq_offset_m2, strengths, phi_arr_radm2, isign)
    assert result.dtype == dtype
    expected = strengths @ np.exp(isign * 1j * phase)
    tolerance = NUFFT_TOLERANCE[np.finfo(dtype).dtype.type]
    assert relative_error(result, expected) <= tolerance
