# Performance

The options that cost the most in 3D and batch, which share the same code. A
plain run does one NUFFT per chunk and shares the RMSF, its width and the
reference lambda^2 between pixels.

| Kwarg                            | What it does                                        | Cost                                                                         | Benefit / use case                                                                                        |
| -------------------------------- | --------------------------------------------------- | ---------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| `per_pixel_rmsf=True`            | Builds each pixel's own RMSF                        | A second NUFFT per pixel, and a cube `2 n_phi_double / n_phi` the FDF's size | CLEAN with each pixel's own response, where pixels have different channels or weights, as at mosaic edges |
| `lam_sq_0_m2="per_pixel"`        | Refers each pixel to its own weighted mean lambda^2 | Turns on `per_pixel_rmsf`                                                    | Angles at each pixel's own reference where coverage varies; the maps are then at different wavelengths    |
| `stokes_i_weighting="per_pixel"` | Weights each pixel by its own Stokes I model        | Turns on `per_pixel_rmsf`                                                    | Highest SNR in every pixel, giving up one RMSF across the map                                             |
| `do_fit_rmsf=True`               | Fits the RMSF main lobe for its width               | One fit, or one per pixel with `per_pixel_rmsf`                              | True width for the RM error and restoring function, where weighting or flagging reshapes the main lobe    |
| `stokes_i_robust_loss="cauchy"`  | Downweights Stokes I channels far from the model    | An iterative fit per pixel                                                   | Fit resists bad channels; `"linear"` is cheaper and best for Gaussian errors                              |
| `fit_order` below 0              | Picks the Stokes I order by AIC                     | A fit per order per pixel                                                    | Spectral curvature that varies across the field                                                           |
| `model_error="linear"`           | Propagates the Stokes I fit covariance              | A Jacobian per pixel                                                         | Model and spectral index errors, carried into the Q/U noise                                               |
| `model_error="monte_carlo"`      | Propagates it by sampling                           | `n_error_samples` models per pixel                                           | The same errors, valid when the fit is poorly constrained                                                 |
| `auto_mask`, `auto_threshold`    | SNR at which CLEAN starts and stops                 | Lower values clean more pixels for longer                                    | Fainter components, at the risk of cleaning noise                                                         |
| `multiscale=True`                | Cleans with kernels at several Faraday depth scales | One pixel at a time, at each scale                                           | Models Faraday-thick sources; still experimental                                                          |

Weights that differ in shape between pixels also turn on the per-pixel RMSF. In
a batch, so does one spectrum flagged differently from the rest, for every
spectrum; run such spectra on their own to keep the rest cheap. `rmsynth_3d`
logs the reason at INFO level. For chunk sizes against worker memory, see the
[parallel 3D notebook](examples/parallel_3d_dask.ipynb).
