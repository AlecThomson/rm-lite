# Performance

The options that cost the most in 3D and batch, which share the same code. A
plain run does one NUFFT per chunk and shares the RMSF, its width and the
reference lambda^2 between pixels.

| Option                              | Cost                                                                         | Buys                                                 | Pay when                                                      |
| ----------------------------------- | ---------------------------------------------------------------------------- | ---------------------------------------------------- | ------------------------------------------------------------- |
| Per-pixel RMSF                      | A second NUFFT per pixel, and a cube `2 n_phi_double / n_phi` the FDF's size | CLEAN with each pixel's own response                 | Pixels have different channels or weights, as at mosaic edges |
| `lam_sq_0_m2="per_pixel"`           | Per-pixel RMSF                                                               | Each pixel's angle at its own weighted mean lambda^2 | Coverage varies; angles are then at different wavelengths     |
| `stokes_i_weighting="per_pixel"`    | Per-pixel RMSF                                                               | Highest SNR in every pixel                           | SNR matters more than one RMSF across the map                 |
| `do_fit_rmsf` with a per-pixel RMSF | A fit per pixel                                                              | True width for the RM error and restoring function   | Weighting or flagging reshapes the main lobe                  |
| Robust `stokes_i_robust_loss`       | Iterative fit per pixel                                                      | Fit resists bad channels                             | Some channels may be bad                                      |
| Negative `fit_order`                | A fit per order per pixel                                                    | Order chosen by AIC                                  | Spectral curvature varies                                     |
| `model_error="linear"`              | A Jacobian per pixel                                                         | Model and spectral index errors, in the Q/U noise    | Model errors matter                                           |
| `model_error="monte_carlo"`         | `n_error_samples` models per pixel                                           | The same errors, valid at low SNR                    | The fit is poorly constrained                                 |
| Lower CLEAN `auto_mask`             | More pixels, more iterations                                                 | Fainter components, and more noise cleaned           | Faint emission matters                                        |
| `multiscale=True`                   | One pixel at a time, every scale                                             | A model that follows Faraday-thick sources           | Thick sources; still experimental                             |
| Debiased FDF                        | Several times the chunk memory                                               | Zero-mean off-source amplitudes                      | One component per sightline                                   |

Weights that differ in shape between pixels also turn on the per-pixel RMSF. In
a batch, so does one spectrum flagged differently from the rest, for every
spectrum; run such spectra on their own to keep the rest cheap. `rmsynth_3d`
logs the reason at INFO level. For chunk sizes against worker memory, see the
[parallel 3D notebook](examples/parallel_3d_dask.ipynb).
