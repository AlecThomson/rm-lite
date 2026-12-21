# Performance

The default settings are the fast case. The options below can make a run much
slower or much larger in memory, so turn them on when you need what they give.

They apply to cubes (`rmsynth_3d`, `run_rmclean_from_synth` in
`rm_lite.tools_3d`) and to batches of spectra (`run_rmsynth_batch`,
`run_rmclean_from_synth_batch` in `rm_lite.tools_1d`). Cost is a rough guide,
compared with RM-synthesis at the defaults: low adds a fraction of that time,
medium a few times it, and high ten times or more.

| Option                                   | Default                         | What it does                                                                                           | Cost                                                                                          | Use it when                                                                                                                       |
| ---------------------------------------- | ------------------------------- | ------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| `per_pixel_rmsf=True` (cubes)            | `False`                         | Computes an RMSF for every pixel, where the default computes one for the whole cube                    | Medium, mostly memory: the RMSF cube is several times the FDF cube                            | Pixels have different channels flagged or different weights, as at the edges of a mosaic. A shared RMSF is wrong for those pixels |
| `lam_sq_0_m2="per_pixel"`                | `"auto"`, batches `"per_pixel"` | Gives each pixel its own reference $\lambda^2$, from its own weights                                   | Medium, mostly memory: each pixel then needs its own RMSF                                     | Coverage varies across the field. Angles are then at a different $\lambda^2$ in each pixel, so not directly comparable            |
| `stokes_i_weighting="per_pixel"`         | `"global"`                      | Weights each pixel's channels by its own Stokes I model                                                | Medium, mostly memory: each pixel then needs its own RMSF                                     | You want the best signal-to-noise in each pixel, and can accept an RMSF that changes with spectral index                          |
| `stokes_i_weight_alpha="per_pixel"`      | `"auto"`, batches `"per_pixel"` | Fits each pixel's own power-law index for the weights, where the default fits one to the field         | Medium: a fit per pixel in Python, about 0.25 ms each, and each pixel then needs its own RMSF | Spectral index varies across the field and each pixel's weights should follow its own                                             |
| `do_fit_rmsf=True`                       | `False`                         | Measures the RMSF width with a fit, where the default uses $3.8 / (\lambda^2_{max} - \lambda^2_{min})$ | Low when the pixels share one RMSF. High when each has its own, as every one is fitted        | Uneven weighting or flagging changes the RMSF's shape, and you need accurate RM errors                                            |
| `fit_order` below 0                      | `2`                             | Fits each Stokes I order up to `abs(fit_order)` and keeps the best                                     | Medium: one fit per order                                                                     | Spectral curvature varies across the field                                                                                        |
| `model_error="linear"`                   | `None`                          | Gives errors on the Stokes I model and spectral index, and adds them to the Q/U noise                  | Medium: an error calculation for each pixel's fit                                             | You need those errors and the sources are bright                                                                                  |
| `model_error="monte_carlo"`              | `None`                          | The same errors, from `n_error_samples` random models per pixel                                        | High, and grows with `n_error_samples`                                                        | The Stokes I fit is poorly constrained, for faint sources or high orders                                                          |
| `auto_mask`, `auto_threshold` (RM-CLEAN) | `7`, `1`                        | Signal-to-noise above which CLEAN looks for components, and at which it stops                          | Lower values clean more pixels for longer                                                     | Faint emission matters. Set them too low and CLEAN models noise                                                                   |
| `multiscale=True` (RM-CLEAN)             | `False`                         | Cleans with components of several widths in Faraday depth                                              | High: cleans one pixel at a time, at each width                                               | Sources are extended in Faraday depth. Still experimental                                                                         |

## Other times each pixel gets its own RMSF

`rmsynth_3d` also builds one RMSF per pixel, with the extra memory that takes,
when the weights differ in shape between pixels. Weights that are scaled copies
of each other still share one RMSF.

## Batches

A batch takes the same options as a cube, with each spectrum in place of a
pixel. Only the defaults differ: `lam_sq_0_m2` and `stokes_i_weight_alpha` are
`"per_pixel"`, so each spectrum gives what `run_rmsynth` gives it, and has its
own RMSF. Spectra with the same flagging, and noise that differs only by a
constant factor, share one RMSF once `stokes_i_weight_alpha` is pinned or
`"auto"`. Without Stokes I there is no spectral index to fit, so they share one
by default.

Synthesis and RM-CLEAN of 1024 spectra of 288 channels with Stokes I, on one
thread:

| Run                                                     | Time  |
| ------------------------------------------------------- | ----- |
| Batch, defaults (`"per_pixel"`)                         | 2.8 s |
| Batch, `stokes_i_weight_alpha` and `lam_sq_0_m2` pinned | 1.8 s |
| `run_rmsynth` and `run_rmclean_from_synth` in a loop    | 6.9 s |

The fits of the spectral index take about a quarter of the extra second; the
rest is the RMSF and reference for each spectrum. `test_rmsynth_batch_speed`
checks both ratios.

A batch also builds one RMSF per spectrum if even one spectrum has different
channels flagged from the others, and with `do_fit_rmsf=True` it fits every one.
With the spectral index pinned, put spectra with unusual flagging in a batch of
their own. The results are the same, and the rest of the batch stays fast.

`rm-lite` logs when and why this happens, at INFO level.

## Threads and processes

Cubes and batches run on dask, which uses threads by default. Most of the work
gets faster with more threads: RM-synthesis, the Stokes I fits, model errors and
RM-CLEAN all run compiled code that lets threads work at the same time.

Fitting each pixel's RMSF width (`do_fit_rmsf=True` when each pixel has its own
RMSF) is the exception. It runs in Python, where only one thread works at a
time, so more threads can make it slower than one. Use worker processes for it,
with `dask.config.set(scheduler="processes")` or a `distributed` cluster.
Starting processes takes a few seconds, so this pays off on large cubes.

Leave `nufft_nthreads` at its default of 1. Dask then gives each chunk one
thread, and finufft does not compete with it for cores.

## Memory

Cubes are processed in pieces, and each piece needs a few times its own size in
memory. The [parallel 3D notebook](examples/parallel_3d_dask.ipynb) covers
memory, threads and processes in more detail.
