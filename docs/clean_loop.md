# The CLEAN loop and its adaptive mask

RM-CLEAN runs a Hogbom loop: it finds the peak of the residual inside a mask,
takes a fraction (the gain) of it as a component, and subtracts that component
times the RMSF from the residual.

With `fdf_noise` set, the mask is adaptive. It starts at the brightest channel
and grows into touching channels above the mask threshold. While the RMSF
sidelobes of a bright source are still in the residual, the residual outside the
mask is noisier than the FDF noise, and the threshold is raised by that ratio,
so the mask does not grow onto the sidelobes. The noise outside the mask is
measured from its median absolute deviation. When the masked region is cleaned
down, the loop starts a new region at the next brightest channel.

## Options for speed

Each time the mask regrows, the loop measures the noise outside it, which takes
two medians over every channel outside the mask. This is most of the loop's
time. Three options make the loop faster. Their defaults leave results
unchanged.

| Option          | Default | What it does                                                                                                                                                                                                                                                     |
| --------------- | ------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `cycle_factor`  | 0.8     | The mask regrows when the peak falls to this fraction of its value at the last regrowth. Lower regrows less often.                                                                                                                                               |
| `noise_samples` | None    | The noise outside the mask is measured on at most this many channels, taken evenly. None uses them all.                                                                                                                                                          |
| `clark`         | False   | Clark minor cycles: between regrowths components are subtracted within the mask only, and from the rest of the spectrum at the next regrowth. The components are those of the Hogbom loop, but divergence is checked at each regrowth instead of each iteration. |

They are keyword arguments of `rm_lite.tools_1d.rmclean.run_rmclean_from_synth`
and of `run_rmclean` and `run_rmclean_from_synth` in `rm_lite.tools_3d.rmclean`,
and fields of `RMCleanOptions`, `MinorLoopOptions` and `MinorLoopBatchOptions`.
`clark` only applies with the adaptive mask, to spectra with no NaN.

```python
from rm_lite.tools_3d.rmclean import run_rmclean_from_synth

clean = run_rmclean_from_synth(synth, cycle_factor=0.1, noise_samples=256, clark=True)
```

Or on the minor loop directly:

```python
from rm_lite.utils.clean import MinorLoopBatchOptions

options = MinorLoopBatchOptions(
    max_iter=100_000,
    gain=0.1,
    mask_threshold=5 * fdf_noise,
    stopping_threshold=fdf_noise,
    noise=fdf_noise,
    cycle_factor=0.1,
    noise_samples=256,
    clark=True,
)
```

## Speed

We cleaned 2000 simulated FDFs (288 channels from 800 to 1088 MHz; thin, pair,
thick and noise-only sources from 10 to 300 times the FDF noise; gain 0.1, mask
at 5 and stopping at 1 times the noise) on 4 threads, for three Faraday depth
ranges:

| Options                                 | ±40 FWHM (801 samples) | ±200 FWHM (4001 samples) | ±400 FWHM (8001 samples) |
| --------------------------------------- | ---------------------- | ------------------------ | ------------------------ |
| defaults                                | 0.73 s                 | 3.1 s                    | 5.6 s                    |
| `clark`                                 | 0.55 s                 | 2.3 s                    | 3.9 s                    |
| `cycle_factor=0.1`                      | 0.20 s                 | 0.96 s                   | 2.0 s                    |
| `cycle_factor=0.1`, `noise_samples=256` | 0.16 s                 | 0.75 s                   | 1.5 s                    |
| all three                               | 0.05 s                 | 0.19 s                   | 0.37 s                   |

With all three options the loop is about 15 times faster at every Faraday depth
range. For a cube of a million pixels at ±40 FWHM that is about 25 s instead of
6 minutes. The residuals differ from those with the defaults by 0.05 to 0.1
times the noise (median), and at most 1.6 times the noise.

`clark` on its own gives the same residuals as the defaults and gains a third,
because the noise measurement dominates. Once the mask regrows less often and
its noise is cheap to measure, the subtraction over the whole spectrum is what
is left, and `clark` cuts it.

## Accuracy on FDFs

On 300 simulated FDFs of 288 channels (one Faraday-thin source, a pair with the
fainter one behind an RMSF null, a Faraday-thick source, or noise only; gain
0.1, mask at 5 and stopping at 1 times the noise), the error in the recovered
flux of the main component, as a median and a maximum over the FDFs, in units of
the noise:

| Options                                          | Thin source | Pair       | Noise only (flux cleaned) |
| ------------------------------------------------ | ----------- | ---------- | ------------------------- |
| defaults                                         | 0.82, 1.06  | 1.58, 28.8 | 0                         |
| `cycle_factor=0.5`                               | 0.82, 1.06  | 5.26, 40.4 | 0                         |
| `cycle_factor=0.3`, `noise_samples=256`, `clark` | 0.82, 1.06  | 0.84, 12.3 | 0                         |
| `cycle_factor=0.1`, `noise_samples=256`, `clark` | 0.82, 1.06  | 0.73, 4.0  | 0                         |

Thin sources and noise are unchanged. The fainter source of a pair is recovered
better with `cycle_factor` at 0.3 or below, and worse at 0.5.
