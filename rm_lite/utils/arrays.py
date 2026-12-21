"""Array utils"""

from __future__ import annotations

import logging
import math
from typing import Any, TypeVar, cast

import dask.array as da
import numba
import numpy as np
from numpy.typing import NDArray

from rm_lite.utils.logging import TqdmToLogger, logger

TQDM_OUT = TqdmToLogger(logger, level=logging.INFO)

DType = TypeVar("DType", bound=np.generic)
ArrayT = TypeVar("ArrayT", bound=NDArray[np.floating] | da.Array)


def zero_nonfinite(arr: ArrayT) -> ArrayT:
    """Replace nan/+inf/-inf with 0.0, working for both numpy and dask arrays.

    `np.nan_to_num`'s `nan=`/`posinf=`/`neginf=` kwargs aren't supported by
    dask's implementation, so use `isfinite` + `where` instead -- these
    dispatch identically for numpy and dask inputs.
    """
    return cast(ArrayT, np.where(np.isfinite(arr), arr, 0.0))


def complex_dtype(dtype: np.typing.DTypeLike) -> np.dtype[np.complexfloating]:
    """The complex dtype matching a real one: float32 gives complex64."""
    return cast("np.dtype[np.complexfloating]", np.promote_types(dtype, np.complex64))


def real_dtype(dtype: np.typing.DTypeLike) -> np.dtype[np.floating]:
    """The real dtype matching a complex one: complex64 gives float32."""
    return cast("np.dtype[np.floating]", np.empty(0, dtype=dtype).real.dtype)


def at_precision(arr: NDArray[Any], dtype: np.typing.DTypeLike) -> NDArray[Any]:
    """`arr` at the precision of `dtype`, complex staying complex and real real.

    Anything else (bool, int) is left as it is.
    """
    if np.iscomplexobj(arr):
        return arr.astype(complex_dtype(real_dtype(dtype)), copy=False)
    if arr.dtype.kind == "f":
        return arr.astype(real_dtype(dtype), copy=False)
    return arr


def broadcast_over_channels(
    arr_1d: NDArray[DType], target: NDArray[Any]
) -> NDArray[DType]:
    """Reshape a per-channel 1D array to broadcast against `target`.

    `target` has frequency/channel as its leading axis and may carry extra
    trailing spatial axes, e.g. `(nchan,)` or `(nchan, ny, nx)`. Right-aligned
    numpy broadcasting can't match a 1D array against a leading axis on its
    own, so pad with trailing singleton axes when `target` has more than one
    dimension.
    """
    if target.ndim == 1:
        return arr_1d
    return arr_1d.reshape(arr_1d.shape[0], *([1] * (target.ndim - 1)))


def divide_quiet(numerator: da.Array, denominator: da.Array) -> da.Array:
    """Elementwise divide, quiet where the denominator is a blank NaN pixel."""

    def _block(
        numerator_block: NDArray[np.complexfloating],
        denominator_block: NDArray[np.floating],
    ) -> NDArray[np.complexfloating]:
        with np.errstate(invalid="ignore"):
            return numerator_block / denominator_block

    return da.map_blocks(
        _block,
        numerator,
        denominator,
        dtype=np.result_type(numerator.dtype, denominator.dtype),
    )


def error_from_weight_cube(weight_arr: da.Array) -> da.Array:
    """Weight cube to the error cube it implies, `error = 1/sqrt(weight)`."""

    def _block(block: NDArray[np.floating]) -> NDArray[np.floating]:
        with np.errstate(divide="ignore", invalid="ignore"):
            return cast(NDArray[np.floating], 1.0 / np.sqrt(block))

    return da.map_blocks(
        _block, weight_arr, dtype=np.result_type(weight_arr.dtype, np.float32)
    )


def float_if_scalar(value: Any) -> float | NDArray[np.float64] | da.Array:
    """A plain float for a 0-d value; anything else is left alone, and lazy."""
    if np.ndim(value) == 0:
        return float(value)
    return cast("NDArray[np.float64] | da.Array", value)


def format_scalar_or_map(value: float | NDArray[np.float64] | da.Array) -> str:
    """Log-friendly string for a scalar, or the finite range of a map."""
    if np.ndim(value) == 0:
        return f"{float(value):0.3g}"
    if isinstance(value, da.Array):
        return f"a lazy {'x'.join(str(size) for size in value.shape)} map"
    values = np.asarray(value)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return "all non-finite"
    return f"{finite.min():0.3g} to {finite.max():0.3g} per pixel"


def interp_rows(
    x: NDArray[np.float64], xp: NDArray[np.float64], fp: NDArray[Any]
) -> NDArray[Any]:
    """`np.interp(x[i], xp, fp[i])` for every row `i` of `fp`, in one call.

    Args:
        x (NDArray[np.float64]): One point per row, (n_row,).
        xp (NDArray[np.float64]): Ascending sample positions shared by every row, (n,).
        fp (NDArray[Any]): Sample values, (n_row, n).

    Returns:
        NDArray[Any]: The interpolated values, (n_row,). Past either end of `xp`
            the end value holds, as `np.interp`.
    """
    # The samples either side of each point. Capping `below` at the
    # second-to-last sample keeps an `above` for points at or past the end.
    below = np.clip(np.searchsorted(xp, x, side="right") - 1, 0, xp.size - 2)
    above = below + 1
    # How far along from `below` to `above` each point lies, held to the ends
    weight = np.clip((x - xp[below]) / (xp[above] - xp[below]), 0.0, 1.0)

    rows = np.arange(fp.shape[0])
    fp_below = fp[rows, below]
    fp_above = fp[rows, above]
    result: NDArray[Any] = fp_below + weight * (fp_above - fp_below)
    return result


def nd_to_two_d(arr: NDArray[DType]) -> NDArray[DType]:
    """Convert an array to 2D.

    - If arr is 1D, it will be reshaped as a column vector (shape: (N, 1)).
    - If arr is already 2D, it is returned as is.
    - If arr has more than 2 dimensions, the first axis is kept intact
      and all remaining axes are flattened. For example, an array with
      shape (a, b, c, d) will become shape (a, b*c*d).

    Args:
        arr (NDArray[Any]): N-dimensional array.

    Returns:
        NDArray[Any]: 2D array.
    """
    arr = np.asarray(arr)
    if arr.ndim == 0:
        return arr.reshape(1, 1)
    if arr.ndim == 1:
        return arr.reshape(-1, 1)
    if arr.ndim == 2:
        return arr
    return arr.reshape(arr.shape[0], -1)


def two_d_to_nd(
    arr2d: NDArray[DType], original_shape: tuple[int, ...]
) -> NDArray[DType]:
    """
    Reverse the to_2d operation.

    Parameters:
        arr2d (array-like): the 2D array (result from to_2d).
        original_shape (tuple): the shape of the original array before flattening.

    Returns:
        The array reshaped back to its original shape.

    The function assumes:
        - For an original 1D array, original_shape is (N,). In this case, arr2d is of shape (N, 1)
          and will be flattened back to (N,).
        - For an original 2D array, original_shape is (M, N) and arr2d is already (M, N).
        - For an original N_D array (N_D > 2) with shape (a, b, c, ...), arr2d is assumed to have shape
          (a, b*c*...) and will be reshaped back to (a, b, c, ...).
    """
    arr2d = np.asarray(arr2d)
    # If the original was 1D, simply flatten the second axis.
    if len(original_shape) == 1:
        # (N,1) -> (N,)
        return arr2d.ravel()
    # If the original was 2D, reshape directly.
    if len(original_shape) == 2:
        return arr2d.reshape(original_shape)

    # For N_D arrays (with ndim > 2), the to_2d function preserved the first axis
    # and flattened the remaining dimensions.
    expected_first_dim = original_shape[0]
    expected_rest = int(np.prod(original_shape[1:]))
    if arr2d.shape != (expected_first_dim, expected_rest):
        msg = "The provided original shape is not consistent with the 2D array shape."
        raise ValueError(msg)
    return arr2d.reshape(original_shape)


# from https://stackoverflow.com/questions/50299172/range-or-numpy-arange-with-end-limit-include
def arange(
    start: float | int,
    stop: float | int,
    step: float | int,
    rtol: float = 1e-05,
    atol: float = 1e-08,
    include_start: bool = True,
    include_stop: bool = False,
    **kwargs: Any,
) -> NDArray[np.float64]:
    """
    Combines numpy.arange and numpy.isclose to mimic open, half-open and closed intervals.

    Avoids also floating point rounding errors as with
    >>> np.arange(1, 1.3, 0.1)
    array([1., 1.1, 1.2, 1.3])


    Args:
        start (float | int): Start of the interval.
        stop (float | int): End of the interval.
        step (float | int): Spacing between values.
        rtol (float, optional): if last element of array is within this relative tolerance to stop and include[0]==False, it is skipped. Defaults to 1e-05.
        atol (float, optional): if last element of array is within this relative tolerance to stop and include[1]==False, it is skipped. Defaults to 1e-08.
        include_start (bool, optional): if first element is included in the returned array. Defaults to True.
        include_stop (bool, optional): if last elements are included in the returned array if stop equals last element. Defaults to False.
        kwargs: passed to np.arange

    Returns:
        _type_: as np.arange but eventually with first and last element stripped/added
    """
    arr = np.arange(start, stop, step, **kwargs)
    if not include_start:
        arr = np.delete(arr, 0)

    if include_stop:
        if np.isclose(arr[-1] + step, stop, rtol=rtol, atol=atol):
            arr = np.append(arr, arr[-1] + step)
    elif np.isclose(arr[-1], stop, rtol=rtol, atol=atol):
        arr = np.delete(arr, -1)
    return arr


@numba.njit(cache=True, nogil=True)  # type: ignore[misc]
def nb_partition(arr: NDArray[np.floating], kth: int) -> None:
    """In-place `arr.partition(kth)`, by Floyd-Rivest selection.

    numba's own np.partition and np.median pivot on the median of three, which
    goes quadratic on smooth, structured data such as RMSF sidelobes.

    Args:
        arr (NDArray[np.floating]): 1D array to partition, without NaN.
        kth (int): Index that ends up holding its sorted value.

    Returns:
        None: `arr` is partitioned in place.
    """
    # Ranges still to partition around arr[kth], innermost last. A range over
    # 600 long first pushes a sample range around kth (selection on that puts a
    # good pivot at kth); `sampled` marks it as done. Each sample is about
    # n**(2/3) long, so the stack stays shallow.
    lefts = np.zeros(64, dtype=np.int64)
    rights = np.zeros(64, dtype=np.int64)
    sampled = np.zeros(64, dtype=np.bool_)
    lefts[0], rights[0], depth = 0, arr.size - 1, 1
    while depth:
        left, right = lefts[depth - 1], rights[depth - 1]
        if right <= left:
            depth -= 1
            continue
        if right - left > 600 and not sampled[depth - 1]:
            n = right - left + 1
            i = kth - left + 1
            z = math.log(n)
            s = 0.5 * math.exp(2 * z / 3)
            sd = 0.5 * math.sqrt(z * s * (n - s) / n) * (-1.0 if i < n / 2 else 1.0)
            sampled[depth - 1] = True
            lefts[depth] = max(left, math.floor(kth - i * s / n + sd))
            rights[depth] = min(right, math.floor(kth + (n - i) * s / n + sd))
            sampled[depth] = False
            depth += 1
            continue
        # Partition around pivot = arr[kth], parked at `left` (or `right`)
        pivot = arr[kth]
        i, j = left, right
        arr[left], arr[kth] = arr[kth], arr[left]
        if arr[right] > pivot:
            arr[right], arr[left] = arr[left], arr[right]
        while i < j:
            arr[i], arr[j] = arr[j], arr[i]
            i += 1
            j -= 1
            while arr[i] < pivot:
                i += 1
            while arr[j] > pivot:
                j -= 1
        if arr[left] == pivot:
            arr[left], arr[j] = arr[j], arr[left]
        else:
            j += 1
            arr[j], arr[right] = arr[right], arr[j]
        # The pivot is now at j: carry on in the side holding kth
        if j <= kth:
            left = j + 1
        if kth <= j:
            right = j - 1
        lefts[depth - 1], rights[depth - 1] = left, right
        sampled[depth - 1] = False


@numba.njit(cache=True, nogil=True)  # type: ignore[misc]
def nb_median(arr: NDArray[np.floating]) -> float:
    """`np.median` of a 1D array.

    Args:
        arr (NDArray[np.floating]): Values.

    Returns:
        float: Median, NaN if any value is NaN or there are none.
    """
    if arr.size == 0 or np.isnan(arr).any():
        return np.nan
    # Floyd-Rivest samples the values around kth, so give it them in a
    # scrambled order: smooth, structured input (sidelobes) slows it right down.
    # A large step coprime to the size visits every index once.
    work = np.empty(arr.size, dtype=np.float64)
    step = 1_000_003 % arr.size
    while math.gcd(step, arr.size) != 1:
        step += 1
    index = 0
    for scrambled in range(arr.size):
        work[scrambled] = arr[index]
        index += step
        if index >= arr.size:
            index -= arr.size
    half = work.size // 2
    nb_partition(work, half)
    if work.size % 2:
        return float(work[half])
    # Everything below `half` is now <= work[half]; its max is the other middle
    return float((work[:half].max() + work[half]) / 2)


@numba.njit(cache=True, nogil=True)  # type: ignore[misc]
def nb_nanargmax_abs(arr: NDArray[np.complexfloating]) -> NDArray[np.int64]:
    """`np.nanargmax(np.abs(arr), axis=-1)`, one row at a time.

    Args:
        arr (NDArray[np.complexfloating]): Values, C-contiguous; 1D is one row.

    Returns:
        NDArray[np.int64]: First index of each row's largest amplitude, or -1
            for a row that is all NaN.
    """
    rows = arr.reshape(-1, arr.shape[-1])
    peak_index = np.full(rows.shape[0], -1, dtype=np.int64)
    for row in range(rows.shape[0]):
        peak_sq = -1.0
        for index in range(rows.shape[1]):
            # |value|**2 in float64, which cannot overflow for complex64
            re, im = (
                np.float64(rows[row, index].real),
                np.float64(rows[row, index].imag),
            )
            if re * re + im * im > peak_sq:
                peak_sq, peak_index[row] = re * re + im * im, index
    return peak_index
