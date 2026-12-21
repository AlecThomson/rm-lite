# Performance

Which options cost the most in 3D (`rmsynth_3d`, `run_rmclean`) and in the batch
path (`run_rmsynth_batch`, `run_rmclean_from_synth_batch`), what each one buys,
and when the cost is worth paying. The batch path runs through the 3D code, so
the same notes apply to both.

A plain run does one NUFFT per chunk for the FDF and works out everything the
pixels share, the RMSF, its width and the reference lambda^2, once. The options
below add work per pixel, or stop the pixels sharing something.

## One RMSF, or one per pixel

By default every pixel shares one RMSF. A per-pixel RMSF needs a second NUFFT
per pixel over twice the Faraday depth range. Kept as `rmsf_cube`, it is
`2 * n_phi_double / n_phi` times the size of the FDF cube. In 3D, RM-CLEAN
builds each pixel's RMSF again inside its own task.

What it buys: each pixel is deconvolved with its own response. A shared RMSF is
only right for pixels with the cube's channels and weights. Elsewhere RM-CLEAN
subtracts the wrong response and leaves residuals, and widths measured against
the RMSF are off.

Any of these turns it on:

- `per_pixel_rmsf=True`.
- `lam_sq_0_m2="per_pixel"`. Each pixel's angle is at its own weighted mean
  lambda^2, the reference Brentjens & de Bruyn (2005) define for its weights and
  flags. Angle and `pi_lam_sq_0` maps are then at a different wavelength in each
  pixel, so put them on one reference before comparing pixels.
- `stokes_i_weighting="per_pixel"`. The highest SNR in every pixel, but the RMSF
  width and effective frequency follow each pixel's spectral index and scatter
  with the noise in its fit. `"global"` gives one RMSF and one effective
  frequency for the map, so PI, RM and Faraday-complexity maps compare pixel to
  pixel, at some loss of SNR where a spectrum is far from the template.
- Weights whose spectrum differs in shape from pixel to pixel. A scaled copy is
  still shared.
- In a batch, one spectrum with different channels flagged from the rest, or
  errors that differ in shape. One such spectrum gives every spectrum in the
  batch its own RMSF.

`rmsynth_3d` logs the reason at INFO level when it switches.

Pay for it when the pixels really have different channels or weights, as at the
edges of a mosaic or with per-pixel flagging. Otherwise keep one: flag the same
channels in every pixel, use `stokes_i_weighting="global"` and one reference
lambda^2. In a batch, running oddly flagged spectra on their own changes no
result, since each spectrum still gets its own correct RMSF, and saves the rest
the cost.

## A fit per pixel

These cost one fit, or more, for every pixel, and can take far longer than the
NUFFT.

- `do_fit_rmsf` with a per-pixel RMSF fits each pixel's main lobe. With one
  shared RMSF it is a single fit. The analytic width, 3.8 / (lambda^2 range),
  depends only on the band edges. Weighting and flagging reshape the main lobe,
  and the width sets the RM error and the CLEAN restoring function. Fit it when
  those matter per pixel and the coverage is uneven.
- Fitting Stokes I. A robust `stokes_i_robust_loss` costs more than `"linear"`.
  It keeps a few bad channels from dragging the model, where plain least squares
  is the better estimator if the errors really are Gaussian. A negative
  `fit_order` fits every order up to it and picks one by AIC. Too low an order
  leaves Stokes I curvature in the fractional Q/U; too high fits noise. A fixed
  order is cheaper when the spectra are known to be simple.
- `stokes_i_snr_cut` (3D) skips the fit for faint pixels. Their FDF is NaN, so a
  higher cut saves time and loses those pixels.
- `model_error`. `"linear"` adds one Jacobian per pixel. `"monte_carlo"`
  evaluates the model `n_error_samples` times per pixel, and is the most
  expensive option here. Both give errors on the Stokes I model and spectral
  index, which then enter the Q/U noise. Linear errors are close to Monte Carlo
  at high SNR; use Monte Carlo when the fit is poorly constrained.

## RM-CLEAN

- The cost follows the pixels with emission above the mask, and the iterations
  each needs. Pixels below the mask are skipped. A lower `auto_mask` or
  `auto_threshold` cleans more pixels for longer, and finds fainter components
  at the risk of cleaning noise.
- Multiscale cleans one pixel at a time and convolves at each scale, so it is
  slower than single-scale, which cleans many pixels per call. Its scale kernels
  are built once per chunk when the pixels share an RMSF and width, and once per
  pixel otherwise. On Faraday-thick sources it gives a model that follows the
  envelope, where single-scale builds a comb of deltas. On Faraday-thin sources
  it should match single-scale. It is still experimental.

## Memory

A per-pixel RMSF and the debiased FDF raise a task's peak memory, and model
errors add cubes to hold or write. The debiased FDF makes off-source amplitudes
zero-mean, but needs a spatial filter and keeps only the main component of each
sightline; `mom0_debias_map` is the cheaper correction. See "Sizing chunks for a
worker's memory" in the [parallel 3D notebook](examples/parallel_3d_dask.ipynb).
