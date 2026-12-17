"""RM-synthesis on Stokes cubes read from FITS files or zarr stores, via dafits."""

from __future__ import annotations

import logging
import math
import time
from functools import partial
from pathlib import Path
from typing import Literal, get_args

import astropy.units as u
import dask.array as da
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from numpy.typing import NDArray

from rm_lite.tools_3d.rmsynth import (
    DEFAULT_TARGET_CHUNK_MB,
    RMSynth3DResults,
    fdf_spatial_chunk,
    rmsynth_3d,
)
from rm_lite.utils.arrays import complex_dtype, error_from_weight_cube
from rm_lite.utils.fitting import RobustLoss
from rm_lite.utils.logging import logger
from rm_lite.utils.noise import (
    estimate_channel_noise_mad,
    estimate_single_stokes_channel_noise,
)
from rm_lite.utils.synthesis import (
    FDFOptions,
    LamSq0Mode,
    NoiseWeightType,
    StokesIWeighting,
    WeightType,
    compute_phi_grid,
    make_double_phi_arr,
)

try:
    import dafits
    import dafits.zarr
    from dafits.chunks import ChunkSpec, choose_chunks
    from zarr.codecs import BloscCodec, BloscShuffle
except ModuleNotFoundError as error:
    msg = "Reading cubes from disk needs dafits: pip install 'rm-lite[io]'"
    raise ModuleNotFoundError(msg) from error


def _read_image(
    path: str | Path, chunks: ChunkSpec = "auto"
) -> tuple[da.Array, fits.Header]:
    """A FITS image, or a zarr store at its stored chunks, with its header."""
    if Path(path).suffix == ".zarr":
        data, stored_header = dafits.zarr.read_zarr(path)
        if stored_header is None:
            msg = (
                f"{path} carries no FITS header, so its frequency axis is unknown. "
                "Write it with `dafits.zarr.fits_to_zarr`."
            )
            raise ValueError(msg)
        return data, stored_header
    image, header = dafits.getdata(path, header=True, chunks=chunks)
    if not isinstance(image, da.Array):
        msg = f"{path} holds a table, not an image."
        raise TypeError(msg)
    return image, header


def _drop_length_one_axes(image: da.Array, path: str | Path) -> da.Array:
    """The (freq, y, x) cube left once length-1 axes, such as Stokes, are dropped."""
    if sum(size != 1 for size in image.shape) != 3:
        msg = (
            "Expected a 3D (freq, y, x) cube after dropping length-1 axes, "
            f"got shape {image.shape} from {path}."
        )
        raise ValueError(msg)
    return image[tuple(0 if size == 1 else slice(None) for size in image.shape)]


def _read_cube(path: str | Path, cube_chunks: tuple[int, int, int]) -> da.Array:
    """A (freq, y, x) cube chunked `cube_chunks`, or as stored for zarr."""
    image, _ = _read_image(path)
    sizes = iter(cube_chunks)
    chunks = tuple(1 if size == 1 else next(sizes) for size in image.shape)
    image, _ = _read_image(path, chunks)
    return _drop_length_one_axes(image, path)


def _read_channel_planes(path: str | Path, target_chunk_mb: float) -> da.Array:
    """A (freq, y, x) cube chunked in whole image planes, or as stored for zarr."""
    image, _ = _read_image(path)
    spatial_axes = [axis for axis, size in enumerate(image.shape) if size != 1][-2:]
    chunks = choose_chunks(
        image.shape, image.dtype, int(target_chunk_mb * 1024**2), spatial_axes
    )
    image, _ = _read_image(path, chunks)
    return _drop_length_one_axes(image, path)


def _freq_arr_hz(header: fits.Header, n_freq: int) -> NDArray[np.float64]:
    """Frequencies in Hz from a header's spectral WCS."""
    spectral_wcs = WCS(header).spectral
    # `pixel_to_world_values` rather than `pixel_to_world`: the latter builds a
    # `SpectralCoord`, which raises without a `SPECSYS`, common in ASKAP/RACS
    # cutouts. The pixel-to-frequency transform needs no observer frame.
    freq_values = spectral_wcs.pixel_to_world_values(np.arange(n_freq))
    freq_unit = u.Unit(spectral_wcs.world_axis_units[0])
    freq_quantity = freq_values * freq_unit
    return freq_quantity.to(u.Hz, equivalencies=u.spectral()).value


def _weight_arr_from_files(
    stokes_q_file: str | Path,
    stokes_u_file: str | Path,
    stokes_q_error_file: str | Path | None,
    stokes_u_error_file: str | Path | None,
    read_cube: partial[da.Array],
    target_chunk_mb: float,
    noise_files_are_weight: bool,
) -> NDArray[np.float64] | da.Array:
    """The weight array for `rmsynth_3d`, from error cubes or from Q/U themselves.

    Error cubes give a lazy per-pixel (n_freq, ny, nx) weight array; without
    them, the noise of each channel of Q/U gives a computed (n_freq,) one.
    `noise_files_are_weight` takes the error cubes as weights directly.
    """
    if stokes_q_error_file is None and stokes_u_error_file is None:
        # Per-channel noise needs whole image planes, so it gets its own read
        noise_arr = estimate_channel_noise_mad(
            _read_channel_planes(stokes_q_file, target_chunk_mb),
            _read_channel_planes(stokes_u_file, target_chunk_mb),
        )
        return 1.0 / noise_arr**2

    if stokes_q_error_file is None or stokes_u_error_file is None:
        msg = f"Must pass both Q and U error file! Got {stokes_q_error_file=} {stokes_u_error_file=}"
        raise ValueError(msg)
    noise_cube = (read_cube(stokes_q_error_file) + read_cube(stokes_u_error_file)) / 2
    if noise_files_are_weight:
        logger.warning(
            "Interpreting Q and U error files directly as weights! Will not invert and square"
        )
        return noise_cube
    return 1.0 / noise_cube**2


def _convert_cubes_to_zarr(
    cube_files: dict[str, str | Path | None],
    chunk_budget: tuple[int, int],
    target_chunk_mb: float,
) -> tuple[dict[str, Path | None], tuple[int, int]]:
    """Copy each cube to a zarr store beside it, chunked for the FDF.

    `cube.fits` gives `cube.zarr`, so a store is always named after the cube it
    came from and two cubes can never land on the same one.

    Rewritten every run rather than reused: a store that no longer matches its
    cube would be used without anyone noticing. Convert once with
    `dafits.zarr.fits_to_zarr` and pass the stores in directly to keep them
    between runs.

    Returns:
        tuple[dict[str, Path | None], tuple[int, int]]: The stores, and the
        `(cy, cx)` of their chunks.
    """
    converted: dict[str, Path | None] = {}
    spatial_chunk = chunk_budget
    # One at a time, so each logs its own time. Batching them into one graph
    # gains nothing: a cube already has far more bands than there are workers.
    for name, path in cube_files.items():
        if path is None or Path(path).suffix == ".zarr":
            converted[name] = None if path is None else Path(path)
            continue
        image, _ = _read_image(path)
        freq_axis = next(axis for axis, size in enumerate(image.shape) if size != 1)
        # A zarr chunk is its own object, so the full-width rule the budget was
        # sized under does not apply: the same area as a tile reads a region
        # for the cost of the tile. One task owns a whole shard and holds it
        # about three times over: the read, zarr's encode buffer, and a copy.
        chunks, shards = dafits.zarr.choose_store_layout(
            image.shape,
            image.dtype,
            chunk_bytes=math.prod(chunk_budget)
            * image.shape[freq_axis]
            * image.dtype.itemsize,
            shard_bytes=int(target_chunk_mb * 1024**2 / 3),
            whole_axes=[freq_axis],
        )
        store = Path(path).with_suffix(".zarr")
        tick = time.time()
        dafits.zarr.fits_to_zarr(
            path,
            store,
            chunks=chunks,
            shards=shards,
            # Reads back several times faster than zarr's own zstd, for the same size
            compressors=(
                BloscCodec(cname="lz4", clevel=5, shuffle=BloscShuffle.shuffle),
            ),
            overwrite=True,
        )
        logger.info(
            f"Wrote {path} to {store} in {time.time() - tick:.3g} seconds, "
            f"chunked {chunks} in shards of {shards}."
        )
        converted[name] = store
        spatial_chunk = (chunks[-2], chunks[-1])
    return converted, spatial_chunk


def rmsynth_3d_from_fits(
    stokes_q_file: str | Path,
    stokes_u_file: str | Path,
    stokes_q_error_file: str | Path | None = None,
    stokes_u_error_file: str | Path | None = None,
    noise_files_are_weight: bool = False,
    weight_arr: NDArray[np.float64] | da.Array | None = None,
    lam_sq_0_m2: float | LamSq0Mode = "auto",
    phi_max_radm2: float | None = None,
    d_phi_radm2: float | None = None,
    n_samples: float | None = 10.0,
    weight_type: WeightType = "variance",
    robust: float | None = None,
    stokes_i_file: str | Path | None = None,
    stokes_i_error_file: str | Path | None = None,
    stokes_i_model_file: str | Path | None = None,
    estimate_stokes_i_noise: bool = False,
    fit_order: int = 2,
    fit_function: Literal["log", "linear"] = "log",
    stokes_i_snr_cut: float | None = 5.0,
    stokes_i_model_floor_sigma: float = 0.01,
    stokes_i_robust_loss: RobustLoss = "cauchy",
    stokes_i_f_scale: float = 3.0,
    stokes_i_weighting: StokesIWeighting | None = "global",
    stokes_i_weight_alpha: float | Literal["auto"] = "auto",
    compute_model_error: bool = False,
    n_error_samples: int = 1000,
    per_pixel_rmsf: bool = False,
    do_fit_rmsf: bool = False,
    rmsf_fitting_size: float = 1.25,
    nufft_nthreads: int = 1,
    target_chunk_mb: float = DEFAULT_TARGET_CHUNK_MB,
    convert_to_zarr: bool = False,
    log_level: int = logging.WARNING,
) -> RMSynth3DResults:
    """Run RM-synthesis directly on Stokes Q/U cubes on disk.

    Reads FITS cubes, or zarr stores written by `dafits.zarr.fits_to_zarr`, with
    dafits, and passes them to `rmsynth_3d`. Length-1 axes, such as a Stokes
    axis, are dropped. The frequencies come from the Stokes Q header's spectral
    WCS, and, if `weight_arr` is not given, so does the per-channel weight array
    (via `rm_lite.utils.noise.estimate_channel_noise_mad`).

    FITS cubes are read straight into the chunks the FDF needs. A zarr store is
    read at the chunks it was written with, which is the point of writing one:
    a FITS block narrower than the image still costs a full-width read. Write
    the stores with `convert_to_zarr`, or size their chunks with
    `rm_lite.tools_3d.rmsynth.fdf_spatial_chunk`.

    Args:
        stokes_q_file (str | Path): Path to the Stokes Q cube.
        stokes_u_file (str | Path): Path to the Stokes U cube.
        stokes_q_error_file (str | Path | None, optional): Path to the Stokes Q error cube.
        stokes_u_error_file (str | Path | None, optional): Path to the Stokes U error cube.
        noise_files_are_weight (bool): Interpret 'error' files directly as weights.
        weight_arr (NDArray[np.float64] | da.Array | None, optional): Weight
            array. Defaults to an estimate from the cube noise.
        lam_sq_0_m2 (float | LamSq0Mode, optional): See `rmsynth_3d`. Defaults to "auto".
        phi_max_radm2 (float | None, optional): Maximum Faraday depth. Defaults to None.
        d_phi_radm2 (float | None, optional): Faraday depth resolution. Defaults to None.
        n_samples (float | None, optional): Number of samples across the RMSF. Defaults to 10.0.
        weight_type (WeightType, optional): See `rmsynth_3d`. Defaults to "variance".
        robust (float | None, optional): Briggs robust parameter, required for weight_type='briggs'. Defaults to None.
        stokes_i_file (str | Path | None, optional): Path to a Stokes I cube
            (measurements) to fit per pixel for fractional-polarization
            correction. See `rmsynth_3d`. Defaults to None.
        stokes_i_error_file (str | Path | None, optional): Path to a Stokes I
            error cube used to weight the per-pixel fit. Defaults to None.
        stokes_i_model_file (str | Path | None, optional): Path to a pre-computed
            Stokes I model cube, used directly (no fitting). Takes precedence
            over `stokes_i_file`. Defaults to None.
        estimate_stokes_i_noise (bool, optional): See `rmsynth_3d`. Defaults to False.
        fit_order (int, optional): See `rmsynth_3d`. Defaults to 2.
        fit_function ("log", "linear", optional): See `rmsynth_3d`. Defaults to "log".
        stokes_i_snr_cut (float | None, optional): See `rmsynth_3d`. Defaults to 5.0.
        stokes_i_model_floor_sigma (float, optional): See `rmsynth_3d`. Defaults to 0.01.
        stokes_i_robust_loss (RobustLoss, optional): See `rmsynth_3d`. Defaults to "cauchy".
        stokes_i_f_scale (float, optional): See `rmsynth_3d`. Defaults to 3.0.
        stokes_i_weighting ("global", "per_pixel", None, optional): See `rmsynth_3d`. Defaults to "global".
        stokes_i_weight_alpha (float | "auto", optional): See `rmsynth_3d`. Defaults to "auto".
        compute_model_error (bool, optional): See `rmsynth_3d`. Defaults to False.
        n_error_samples (int, optional): See `rmsynth_3d`. Defaults to 1000.
        per_pixel_rmsf (bool, optional): See `rmsynth_3d`. Defaults to False.
        do_fit_rmsf (bool, optional): See `rmsynth_3d`. Defaults to False.
        rmsf_fitting_size (float, optional): See `rmsynth_3d`. Defaults to 1.25.
        nufft_nthreads (int, optional): See `rmsynth_3d`. Defaults to 1.
        target_chunk_mb (float, optional): Target memory footprint of one FDF
            chunk in MB. Defaults to 256.
        convert_to_zarr (bool, optional): Copy each cube to a zarr store
            beside it before reading, chunked as the FDF needs: `cube.fits`
            gives `cube.zarr`. Worth it for a cube wide enough that the
            chunking has to split the image width, since a FITS block narrower
            than the image still costs a full-width read where a zarr chunk
            costs itself. Defaults to False, reading the cubes where they are.
        log_level (int, optional): See `rmsynth_3d`. Defaults to `logging.WARNING`.

    Returns:
        RMSynth3DResults: Lazy dirty FDF cube, the shared RMSF, and associated
            parameters.
    """
    image_q, header_q = _read_image(stokes_q_file)
    n_freq, ny, nx = _drop_length_one_axes(image_q, stokes_q_file).shape
    freq_arr_hz = _freq_arr_hz(header_q, n_freq)

    # The Faraday depth grid follows from the frequencies and options alone, so
    # the chunking the FDF needs is known before any cube is read. Reading
    # straight into it leaves nothing to rechunk afterwards.
    phi_arr_radm2 = compute_phi_grid(
        freq_arr_hz,
        FDFOptions(
            phi_max_radm2=phi_max_radm2,
            d_phi_radm2=d_phi_radm2,
            n_samples=n_samples,
        ),
    ).phi_arr_radm2
    cy, cx = fdf_spatial_chunk(
        make_double_phi_arr(phi_arr_radm2).size,
        complex_dtype(image_q.dtype),
        target_chunk_mb,
        ny,
        nx,
    )
    spatial_q_file: str | Path = stokes_q_file
    spatial_u_file: str | Path = stokes_u_file
    spatial_i_file: str | Path | None = stokes_i_file
    if convert_to_zarr:
        converted, (cy, cx) = _convert_cubes_to_zarr(
            {
                "q": stokes_q_file,
                "u": stokes_u_file,
                "q_error": stokes_q_error_file,
                "u_error": stokes_u_error_file,
                "i": stokes_i_file,
                "i_error": stokes_i_error_file,
                "i_model": stokes_i_model_file,
            },
            (cy, cx),
            target_chunk_mb,
        )
        # Only the spatial reads move to the stores. The per-channel noise
        # estimates want whole planes, which a spatially chunked store can only
        # give by gathering the cube, so those keep reading the FITS.
        spatial_q_file = converted["q"] or stokes_q_file
        spatial_u_file = converted["u"] or stokes_u_file
        stokes_q_error_file = converted["q_error"]
        stokes_u_error_file = converted["u_error"]
        spatial_i_file = converted["i"]
        stokes_i_error_file = converted["i_error"]
        stokes_i_model_file = converted["i_model"]
    read_cube = partial(_read_cube, cube_chunks=(n_freq, cy, cx))

    stokes_q = read_cube(spatial_q_file)
    stokes_u = read_cube(spatial_u_file)

    # Noise-based types use 1/sigma^2 as their base (uniform_lsq/briggs then apply
    # the geometric lambda^2 factor); per-channel `uniform` deliberately ignores noise.
    if weight_arr is None and weight_type in get_args(NoiseWeightType):
        weight_arr = _weight_arr_from_files(
            stokes_q_file,
            stokes_u_file,
            stokes_q_error_file,
            stokes_u_error_file,
            read_cube,
            target_chunk_mb,
            noise_files_are_weight,
        )

    stokes_i = None
    stokes_i_model = None
    stokes_i_error: NDArray[np.float64] | da.Array | None = None
    if stokes_i_model_file is not None:
        stokes_i_model = read_cube(stokes_i_model_file)
    elif stokes_i_file is not None:
        stokes_i = read_cube(spatial_i_file or stokes_i_file)
        if stokes_i_error_file is not None:
            stokes_i_error = read_cube(stokes_i_error_file)
            if noise_files_are_weight:
                logger.warning(
                    "Interpreting Stokes I error file as weight! Will sqrt & invert"
                )
                stokes_i_error = error_from_weight_cube(stokes_i_error)
        elif estimate_stokes_i_noise:
            # Same reason as the Q/U noise: a read in whole image planes.
            stokes_i_error = estimate_single_stokes_channel_noise(
                _read_channel_planes(stokes_i_file, target_chunk_mb)
            )

    return rmsynth_3d(
        stokes_q=stokes_q,
        stokes_u=stokes_u,
        freq_arr_hz=freq_arr_hz,
        weight_arr=weight_arr,
        lam_sq_0_m2=lam_sq_0_m2,
        phi_max_radm2=phi_max_radm2,
        d_phi_radm2=d_phi_radm2,
        n_samples=n_samples,
        weight_type=weight_type,
        robust=robust,
        stokes_i=stokes_i,
        stokes_i_error=stokes_i_error,
        stokes_i_model=stokes_i_model,
        estimate_stokes_i_noise=estimate_stokes_i_noise,
        fit_order=fit_order,
        fit_function=fit_function,
        stokes_i_snr_cut=stokes_i_snr_cut,
        stokes_i_model_floor_sigma=stokes_i_model_floor_sigma,
        stokes_i_robust_loss=stokes_i_robust_loss,
        stokes_i_f_scale=stokes_i_f_scale,
        stokes_i_weighting=stokes_i_weighting,
        stokes_i_weight_alpha=stokes_i_weight_alpha,
        compute_model_error=compute_model_error,
        n_error_samples=n_error_samples,
        per_pixel_rmsf=per_pixel_rmsf,
        do_fit_rmsf=do_fit_rmsf,
        rmsf_fitting_size=rmsf_fitting_size,
        nufft_nthreads=nufft_nthreads,
        target_chunk_mb=target_chunk_mb,
        log_level=log_level,
    )
