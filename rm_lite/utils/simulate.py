"""Synthetic FDF data: the single source of truth for simulated RM-synthesis"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from rm_lite.utils.fitting import unit_centred_gaussian
from rm_lite.utils.spectra import (
    ComponentKind,
    _burn_envelope,
    faraday_gaussian_spectrum,
    faraday_simple_spectrum,
    faraday_slab_spectrum,
)
from rm_lite.utils.synthesis import (
    compute_theoretical_noise,
    freq_to_lambda2,
    get_fwhm_rmsf,
    get_rmsf_nufft,
    inverse_rmsynth_nufft,
    make_phi_arr,
    rmsynth_nufft,
)

# Re-exported so the example notebooks import all synthetic-spectrum builders
# from one place; the physical-unit builders themselves live in `spectra`.
__all__ = [
    "faraday_gaussian_spectrum",
    "faraday_simple_spectrum",
    "faraday_slab_spectrum",
]


class Component(NamedTuple):
    """One source component (Burn model); widths and RM centre in RMSF FWHM units."""

    kind: ComponentKind
    width_fwhm: float = (
        0.0  # gauss Faraday sigma / slab and internal full depth; 0 for delta
    )
    center_fwhm: float = 0.0  # RM (Faraday rotation) in FWHM units
    amp: float = 1.0  # intrinsic polarised fraction |P(lambda^2=0)|
    sigma_rm_fwhm: float = 0.0  # turbulent only: internal Faraday dispersion sigma


class FDFSpec(NamedTuple):
    """A source as a sum of Burn components, each with |P(0)| = amp."""

    components: tuple[Component, ...]


def delta(center_fwhm: float = 0.0, amp: float = 1.0) -> FDFSpec:
    """Faraday-thin point at RM center_fwhm (flat |P| = amp)."""
    return FDFSpec((Component("delta", 0.0, center_fwhm, amp),))


def gauss(sigma_fwhm: float, center_fwhm: float = 0.0, amp: float = 1.0) -> FDFSpec:
    """External Faraday dispersion; Gaussian FDF of sigma (FWHM units)."""
    return FDFSpec((Component("gauss", sigma_fwhm, center_fwhm, amp),))


def slab(width_fwhm: float, center_fwhm: float = 0.0, amp: float = 1.0) -> FDFSpec:
    """Burn slab of full Faraday width (FWHM units)."""
    return FDFSpec((Component("slab", width_fwhm, center_fwhm, amp),))


def turbulent(
    width_fwhm: float,
    sigma_rm_fwhm: float,
    center_fwhm: float = 0.0,
    amp: float = 1.0,
) -> FDFSpec:
    """Turbulent slab, internal Faraday dispersion (Sokoloff et al. 1998, eq. 34).

    Full depth `width_fwhm` with RM scatter `sigma_rm_fwhm`; a `slab` at zero
    scatter. Its depolarisation falls off as a power of lambda^2, far slower than
    `gauss`.
    """
    return FDFSpec(
        (Component("turbulent", width_fwhm, center_fwhm, amp, sigma_rm_fwhm),)
    )


def build_channel_spectrum(
    spec: FDFSpec, lambda_sq_arr_m2: NDArray[np.floating], fwhm: float
) -> NDArray[np.complexfloating]:
    """Channel Q + iU of a Burn-law source, with |P(lambda^2=0)| = amp.

    Widths and centres in RMSF FWHM; see `faraday_*_spectrum` for rad/m^2.

    Args:
        spec (FDFSpec): Source as a sum of Burn components.
        lambda_sq_arr_m2 (NDArray[np.floating]): Channel lambda^2 in m^2.
        fwhm (float): RMSF FWHM in rad/m^2.

    Returns:
        NDArray[np.complexfloating]: Channel Q + iU.
    """
    pol = np.zeros_like(lambda_sq_arr_m2, dtype=np.complex128)
    for comp in spec.components:
        rotation = np.exp(2j * comp.center_fwhm * fwhm * lambda_sq_arr_m2)
        envelope = _burn_envelope(
            comp.kind,
            lambda_sq_arr_m2,
            comp.width_fwhm * fwhm,
            comp.sigma_rm_fwhm * fwhm,
        )
        pol += comp.amp * rotation * envelope
    return pol.astype(np.complex128)


def build_model_fdf(
    spec: FDFSpec, phi_arr_radm2: NDArray[np.floating], fwhm: float
) -> NDArray[np.complexfloating]:
    """Reference true-FDF shape on phi_arr (peak-normalised to amp), for plots only.

    Channel data comes from `build_channel_spectrum`, not from inverting this.

    Args:
        spec (FDFSpec): Source as a sum of Burn components.
        phi_arr_radm2 (NDArray[np.floating]): Faraday depth axis in rad/m^2.
        fwhm (float): RMSF FWHM in rad/m^2.

    Returns:
        NDArray[np.complexfloating]: Model FDF on `phi_arr_radm2`.
    """
    fdf = np.zeros_like(phi_arr_radm2, dtype=np.complex128)
    for comp in spec.components:
        center = comp.center_fwhm * fwhm
        if comp.kind == "delta":
            idx = int(np.argmin(np.abs(phi_arr_radm2 - center)))
            fdf[idx] += comp.amp
        elif comp.kind == "gauss":
            fdf += comp.amp * unit_centred_gaussian(
                phi_arr_radm2 - center, stddev=comp.width_fwhm * fwhm
            ).astype(np.complex128)
        elif comp.kind == "turbulent":
            # Depth distribution: uniform over the slab, Gaussian-scattered.
            half = comp.width_fwhm * fwhm / 2.0
            tophat = (np.abs(phi_arr_radm2 - center) <= half).astype(np.float64)
            if not tophat.any():
                tophat[int(np.argmin(np.abs(phi_arr_radm2 - center)))] = 1.0
            if comp.sigma_rm_fwhm > 0:
                kern = unit_centred_gaussian(
                    phi_arr_radm2 - phi_arr_radm2[len(phi_arr_radm2) // 2],
                    stddev=comp.sigma_rm_fwhm * fwhm,
                )
                tophat = np.convolve(tophat, kern / kern.sum(), mode="same")
            fdf += comp.amp * (tophat / tophat.max()).astype(np.complex128)
        else:  # slab
            half = comp.width_fwhm * fwhm / 2.0
            fdf += comp.amp * (np.abs(phi_arr_radm2 - center) <= half).astype(
                np.complex128
            )
    return fdf


def model_to_channel(
    model_fdf: NDArray[np.complexfloating],
    lambda_sq_arr_m2: NDArray[np.floating],
    phi_arr_radm2: NDArray[np.floating],
    lam_sq_0_m2: float,
) -> NDArray[np.complexfloating]:
    """Transform a model FDF (phi domain) to noise-free channel Q + iU.

    Args:
        model_fdf (NDArray[np.complexfloating]): Model FDF on the phi axis.
        lambda_sq_arr_m2 (NDArray[np.floating]): Channel lambda^2 in m^2.
        phi_arr_radm2 (NDArray[np.floating]): Faraday depth axis in rad/m^2.
        lam_sq_0_m2 (float): Reference lambda^2 in m^2.

    Returns:
        NDArray[np.complexfloating]: Noise-free channel Q + iU.
    """
    return inverse_rmsynth_nufft(
        complex_fdf_arr=model_fdf,
        lambda_sq_arr_m2=lambda_sq_arr_m2,
        phi_arr_radm2=phi_arr_radm2,
        lam_sq_0_m2=lam_sq_0_m2,
    )


class NoisyChannels(NamedTuple):
    """Channel Q + iU with per-channel complex noise added, and the error array."""

    complex_pol_arr: NDArray[np.complexfloating]
    complex_pol_error: NDArray[np.complexfloating]  # sigma in real and imag per channel


def add_channel_noise(
    complex_pol_arr: NDArray[np.complexfloating],
    sigma: float,
    rng: np.random.Generator,
) -> NoisyChannels:
    """Add iid complex Gaussian noise (std sigma in Q and in U) per channel.

    Args:
        complex_pol_arr (NDArray[np.complexfloating]): Noise-free channel Q + iU.
        sigma (float): Noise std per channel, applied to Q and U.
        rng (np.random.Generator): Random generator.

    Returns:
        NoisyChannels: Noisy channels and the per-channel error array.
    """
    n = complex_pol_arr.shape[0]
    noise = rng.normal(scale=sigma, size=n) + 1j * rng.normal(scale=sigma, size=n)
    error = np.full(n, sigma + 1j * sigma, dtype=np.complex128)
    return NoisyChannels((complex_pol_arr + noise).astype(np.complex128), error)


class Geometry(NamedTuple):
    """Coverage geometry: everything the forward model and RMSF need."""

    lambda_sq_arr_m2: NDArray[np.floating]
    weight_arr: NDArray[np.floating]
    lam_sq_0_m2: float
    fwhm: float
    phi_arr_radm2: NDArray[np.floating]
    phi_double_arr_radm2: NDArray[np.floating]
    rmsf_arr: NDArray[np.complexfloating]


def build_geometry(
    freq_arr_hz: NDArray[np.floating],
    phi_max_fwhm: float = 40.0,
    weight_arr: NDArray[np.floating] | None = None,
) -> Geometry:
    """Geometry and RMSF for a frequency coverage.

    Args:
        freq_arr_hz (NDArray[np.floating]): Channel frequencies in Hz.
        phi_max_fwhm (float): Phi window half-width in RMSF FWHM units.
        weight_arr (NDArray[np.floating] | None): Channel weights; None is uniform.

    Returns:
        Geometry: lambda^2, weights, reference, FWHM, phi axes, and RMSF.
    """
    lam2 = freq_to_lambda2(freq_arr_hz)
    weight = np.ones_like(lam2) if weight_arr is None else np.asarray(weight_arr)
    lam_sq_0 = float(np.average(lam2, weights=weight))
    fwhm = get_fwhm_rmsf(lam2).fwhm_rmsf_radm2
    phi_arr = make_phi_arr(phi_max_radm2=phi_max_fwhm * fwhm, d_phi_radm2=fwhm / 10.0)
    rmsf = get_rmsf_nufft(
        lambda_sq_arr_m2=lam2,
        phi_arr_radm2=phi_arr,
        weight_arr=weight,
        lam_sq_0_m2=lam_sq_0,
    )
    return Geometry(
        lambda_sq_arr_m2=lam2,
        weight_arr=weight,
        lam_sq_0_m2=lam_sq_0,
        fwhm=fwhm,
        phi_arr_radm2=phi_arr,
        phi_double_arr_radm2=rmsf.phi_double_arr_radm2,
        rmsf_arr=np.asarray(rmsf.rmsf_cube, dtype=np.complex128),
    )


class SimResult(NamedTuple):
    """A simulated dirty FDF plus the channel data and geometry behind it."""

    dirty_fdf: NDArray[np.complexfloating]
    rmsf_arr: NDArray[np.complexfloating]
    phi_arr_radm2: NDArray[np.floating]
    phi_double_arr_radm2: NDArray[np.floating]
    fwhm: float
    lam_sq_0_m2: float
    fdf_noise: float  # theoretical FDF noise (0 if noise-free)
    complex_pol_arr: NDArray[np.complexfloating]  # channel Q + iU (with any noise)
    lambda_sq_arr_m2: NDArray[np.floating]  # channel lambda^2


def simulate_fdf(
    spec: FDFSpec,
    freq_arr_hz: NDArray[np.floating],
    rng: np.random.Generator | None = None,
    sigma: float | None = None,
    signal_to_noise: float | None = None,
    phi_max_fwhm: float = 40.0,
    geometry: Geometry | None = None,
) -> SimResult:
    """Forward-model a spec through channel space to a dirty FDF.

    Noise-free unless a channel `sigma` (or `signal_to_noise`, against the model
    channel peak) is given. Pass a prebuilt `geometry` to reuse the RMSF.

    Args:
        spec (FDFSpec): Source as a sum of Burn components.
        freq_arr_hz (NDArray[np.floating]): Channel frequencies in Hz.
        rng (np.random.Generator | None): Random generator; required if `sigma` or `signal_to_noise` is set.
        sigma (float | None): Per-channel noise std. Defaults to None.
        signal_to_noise (float | None): Target S/N against the model channel peak (sets sigma). Defaults to None.
        phi_max_fwhm (float): Phi window half-width in RMSF FWHM units.
        geometry (Geometry | None): Prebuilt geometry to reuse; None builds one.

    Raises:
        ValueError: If noise is requested (`sigma` or `signal_to_noise`) without `rng`.

    Returns:
        SimResult: Dirty FDF with the channel data and geometry behind it.
    """
    geom = (
        geometry if geometry is not None else build_geometry(freq_arr_hz, phi_max_fwhm)
    )
    pol = build_channel_spectrum(spec, geom.lambda_sq_arr_m2, geom.fwhm)

    error = np.zeros(pol.shape[0], dtype=pol.dtype)
    if sigma is not None or signal_to_noise is not None:
        if rng is None:
            msg = "rng is required when injecting noise."
            raise ValueError(msg)
        if sigma is None:
            assert signal_to_noise is not None
            sigma = float(np.nanmax(np.abs(pol))) / signal_to_noise
        noisy = add_channel_noise(pol, sigma, rng)
        pol, error = noisy.complex_pol_arr, noisy.complex_pol_error

    dirty = rmsynth_nufft(
        complex_pol_arr=pol,
        lambda_sq_arr_m2=geom.lambda_sq_arr_m2,
        phi_arr_radm2=geom.phi_arr_radm2,
        weight_arr=geom.weight_arr,
        lam_sq_0_m2=geom.lam_sq_0_m2,
    )
    fdf_noise = compute_theoretical_noise(error, geom.weight_arr).fdf_error_noise
    return SimResult(
        dirty_fdf=np.asarray(dirty, dtype=np.complex128),
        rmsf_arr=geom.rmsf_arr,
        phi_arr_radm2=geom.phi_arr_radm2,
        phi_double_arr_radm2=geom.phi_double_arr_radm2,
        fwhm=geom.fwhm,
        lam_sq_0_m2=geom.lam_sq_0_m2,
        fdf_noise=float(fdf_noise),
        complex_pol_arr=np.asarray(pol, dtype=np.complex128),
        lambda_sq_arr_m2=geom.lambda_sq_arr_m2,
    )
