# Performance

Which options cost the most in 3D (`rmsynth_3d`, `run_rmclean`) and in the batch
path (`run_rmsynth_batch`, `run_rmclean_from_synth_batch`), and when the cost is
worth paying. The batch path runs through the 3D code, so the same notes apply
to both.

A plain run does one NUFFT per chunk for the FDF and works out everything the
pixels share, the RMSF, its width and the reference lambda^2, once. The options
below add work per pixel, or stop the pixels sharing something.

## One RMSF, or one per pixel

By default every pixel shares one RMSF. A per-pixel RMSF needs a second NUFFT
per pixel over twice the Faraday depth range. Kept as `rmsf_cube`, it is
`2 * n_phi_double / n_phi` times the size of the FDF cube. In 3D, RM-CLEAN
builds each pixel's RMSF again inside its own task.

Any of these turns it on:

- `per_pixel_rmsf=True`.
- `lam_sq_0_m2="per_pixel"`.
- `stokes_i_weighting="per_pixel"`.
- Weights whose spectrum differs in shape from pixel to pixel. A scaled copy is
  still shared.
- In a batch, one spectrum with different channels flagged from the rest, or
  errors that differ in shape. One such spectrum gives every spectrum in the
  batch its own RMSF.

`rmsynth_3d` logs the reason at INFO level when it switches.

Pay for it when the pixels really have different channels or weights, as at the
edges of a mosaic or with per-pixel flagging. A shared RMSF is then wrong for
some pixels, and RM-CLEAN with it leaves residuals. Otherwise keep one: flag the
same channels in every pixel, use `stokes_i_weighting="global"` and one
reference lambda^2. In a batch, run oddly flagged spectra on their own.

## A fit per pixel

These cost one fit, or more, for every pixel, and can take far longer than the
NUFFT:

- `do_fit_rmsf` with a per-pixel RMSF fits each pixel's main lobe. With one
  shared RMSF it is a single fit.
- Fitting Stokes I. A negative `fit_order` fits every order up to it and picks
  one. A robust `stokes_i_robust_loss` costs more than `"linear"`. In 3D,
  `stokes_i_snr_cut` skips the fit for faint pixels.
- `model_error`. `"linear"` adds one Jacobian per pixel. `"monte_carlo"`
  evaluates the model `n_error_samples` times per pixel, and is the most
  expensive option here.

The analytic RMSF width is enough unless weighting or flagging reshapes the main
lobe and the width per pixel matters, for the RM error or for the CLEAN
restoring function. Keep the robust loss when some channels may be bad. A fixed
`fit_order` is cheaper when the spectra are known to be simple. `"linear"` model
errors are close to Monte Carlo at high SNR; use Monte Carlo when the fit is
poorly constrained.

## RM-CLEAN

- The cost follows the pixels with emission above the mask, and the iterations
  each needs. Pixels below the mask are skipped. A lower `auto_mask` or
  `auto_threshold` cleans more pixels for longer.
- Multiscale cleans one pixel at a time and convolves at each scale, so it is
  slower than single-scale, which cleans many pixels per call. Its scale kernels
  are built once per chunk when the pixels share an RMSF and width, and once per
  pixel otherwise.

## Memory

A per-pixel RMSF and the debiased FDF raise a task's peak memory, and model
errors add cubes to hold or write. See "Sizing chunks for a worker's memory" in
the [parallel 3D notebook](examples/parallel_3d_dask.ipynb).
