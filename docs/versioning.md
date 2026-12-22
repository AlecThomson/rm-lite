# Versioning

rm-lite uses [semantic versioning](https://semver.org) from 0.33.0. Releases
before that used calendar versions, such as 2026.12.6.

## What a version number means

Until 1.0:

- A minor release (0.33 to 0.34) changes the public API or a default. It may
  break your code.
- A patch release (0.33.0 to 0.33.1) only has fixes, docs or dependency changes.

The public API is every name without a leading underscore, including those in
`rm_lite.utils`.

If your package depends on rm-lite, pin one minor series:

```
rm-lite>=0.33,<0.34
```

## Moving from a calendar version

pip sorts 2026.12.6 above 0.33.0, so `pip install -U rm-lite` leaves a calendar
version in place. Ask for the new versions instead:

```
pip install "rm-lite>=0.33,<1"
```

The calendar versions will be yanked from PyPI. An exact pin, such as
`rm-lite==2026.9.14`, still installs a yanked release. A range, such as
`rm-lite>=2026.7`, does not.

## When 1.0 comes

1.0 has no date. It will be released when:

- The public API is written down. It will cover `rm_lite.tools_1d`,
  `rm_lite.tools_3d`, their results, and the few functions in `rm_lite.utils`
  that other packages use. The rest will become private.
- Results are documented as read by field name, not by position, so that adding
  a field breaks nothing.
- The packages known to depend on rm-lite run on a 0.x release.
- Three minor releases in a row have not broken that API.

From 1.0, only a major release will break the public API.

## Calendar versions and their equivalents

This is the number each calendar release would have had. Use it to judge how
much changed between two releases. Nothing is published under the equivalent
numbers.

2025.4.0a0 and 2025.4.0b0 came out after 2025.4.0, so they count as patches to
it.

| Calendar version | Equivalent | Main change                                                                            |
| ---------------- | ---------- | -------------------------------------------------------------------------------------- |
| 2025.4.0         | 0.1.0      | Refactored CLEAN; multiscale and array helpers moved module                            |
| 2025.4.0a0       | 0.1.1      | Docs only                                                                              |
| 2025.4.0b0       | 0.1.2      | Docs only                                                                              |
| 2025.4.1         | 0.1.3      | Survive failed Stokes I and FDF fits                                                   |
| 2025.5.0         | 0.1.4      | Survive fully flagged spectra                                                          |
| 2025.5.1         | 0.2.0      | `FractionalSpectra` fields changed; `ignore_stokes_i` added                            |
| 2026.7.0         | 0.3.0      | 3D dask tools added; Python 3.9 dropped                                                |
| 2026.7.1         | 0.4.0      | `mask` and `threshold` became `auto_mask` and `auto_threshold` in 3D CLEAN             |
| 2026.7.2         | 0.5.0      | Faraday moments added                                                                  |
| 2026.7.3         | 0.5.1      | Quieter progress bars in notebooks                                                     |
| 2026.7.4         | 0.6.0      | 3D Stokes I fitting; fit functions take an options object                              |
| 2026.7.5         | 0.7.0      | NUFFT thread options added                                                             |
| 2026.7.6         | 0.8.0      | Multiscale CLEAN rewritten; robust weighting; `rmclean` signature changed              |
| 2026.7.7         | 0.9.0      | `rmclean_3d` renamed `run_rmclean`; faster CLEAN                                       |
| 2026.8.0         | 0.10.0     | Channel-chunked FITS reader added                                                      |
| 2026.8.1         | 0.10.1     | Fix reads of cubes with degenerate axes                                                |
| 2026.8.2         | 0.11.0     | Stokes I model terms saved; `run_rmclean` takes `rmsf`, not `rmsf_cube`                |
| 2026.8.3         | 0.11.1     | Fix repeated work in the CLEAN graph                                                   |
| 2026.8.4         | 0.12.0     | Error cubes as weights; `estimate_stokes_i_channel_noise` removed                      |
| 2026.8.5         | 0.13.0     | Noise, weights and RMSF per pixel; `lam_sq_0_m2` option                                |
| 2026.8.6         | 0.13.1     | Fix a warning per chunk on blanked pixels                                              |
| 2026.8.7         | 0.14.0     | FDF peak statistics maps added                                                         |
| 2026.9.0         | 0.14.1     | Fix weights for unusable errors                                                        |
| 2026.9.1         | 0.15.0     | Moment errors added; `calc_faraday_peaks` lost `threshold`                             |
| 2026.9.2         | 0.16.0     | Robust Stokes I fit, on by default                                                     |
| 2026.9.3         | 0.17.0     | Zarr reading and writing; Python 3.10 dropped                                          |
| 2026.9.4         | 0.18.0     | `convert_to_zarr` takes a bool, not a path                                             |
| 2026.9.5         | 0.19.0     | `tile_spatial_chunk` and a compressor option added                                     |
| 2026.9.6         | 0.20.0     | `faraday_maps` made public                                                             |
| 2026.9.7         | 0.21.0     | Noise floor for the Stokes I model; `FWHM` field renamed                               |
| 2026.9.8         | 0.22.0     | Worker memory and zarr layout helpers added                                            |
| 2026.9.9         | 0.22.1     | Fix blanked peak PI pixels                                                             |
| 2026.9.10        | 0.22.2     | Reject Stokes I models too large for float32                                           |
| 2026.9.11        | 0.23.0     | Faraday moments require `fdf_units`                                                    |
| 2026.9.12        | 0.24.0     | FDF noise uses each pixel's channels; `fractional_theoretical_noise` signature changed |
| 2026.9.13        | 0.25.0     | Adaptive mask fix; `find_significant_scale` signature changed                          |
| 2026.9.14        | 0.26.0     | Stokes I weighting and RMSF fit options added                                          |
| 2026.10.0        | 0.26.1     | Docs only                                                                              |
| 2026.11.0        | 0.27.0     | Compiled minor loop and Stokes I fit; numba required                                   |
| 2026.11.1        | 0.28.0     | `cycle_factor`, `noise_samples` and `clark` added, on by default                       |
| 2026.12.0        | 0.28.1     | Fix FDF peak fit sticking at zero for small RMs                                        |
| 2026.12.1        | 0.28.2     | Docs only                                                                              |
| 2026.12.2        | 0.29.0     | `eps` removed from the NUFFT functions; finufft 2.6 required                           |
| 2026.12.3        | 0.30.0     | `dask_io` readers removed; `io` extra added                                            |
| 2026.12.4        | 0.31.0     | `fit_fdf` removed; MAD noise fix; faster 1D CLEAN                                      |
| 2026.12.5        | 0.32.0     | Batched 1D functions; 1D arrays returned as numpy                                      |
| 2026.12.6        | 0.32.1     | numba 0.68 required; no code change                                                    |
