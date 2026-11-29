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

## The simulated FDFs

The numbers below come from FDFs simulated with
`rm_lite.utils.simulate.simulate_fdf`: 288 channels from 800 to 1088 MHz, with
noise added in each channel. The RMSF FWHM is 59 rad/m^2. Each FDF holds one of
four kinds of source:

- Thin: one Faraday-thin component.
- Pair: two thin components 2.5 RMSF FWHM apart, the second at 0.6 of the
  first's amplitude. The RMSF of the brighter one passes through a null between
  them, so the adaptive mask cannot grow from one to the other. The loop finds
  the fainter one only when it starts a new region, which is where how often the
  mask regrows matters.
- Thick: nine thin components of equal amplitude, spread evenly over 2 RMSF
  FWHM.
- Noise only: no source.

The sources are 57 to 1700 times the FDF noise. CLEAN uses gain 0.1, with the
mask at 5 and the stopping threshold at 1 times the FDF noise.

## Speed

We cleaned 2000 of these FDFs, equal numbers of each kind, on 4 threads, for
three Faraday depth ranges:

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

## Accuracy

We cleaned 400 of these FDFs, 100 of each kind, and measured the flux of each
thin component (within half an RMSF FWHM of it) against its true amplitude. The
table gives the error, as a median and a maximum over the FDFs, in units of the
FDF noise. For noise-only FDFs it gives the total flux cleaned.

| Options                                          | Thin source | Pair, brighter | Pair, fainter | Noise only |
| ------------------------------------------------ | ----------- | -------------- | ------------- | ---------- |
| defaults                                         | 1.5, 13     | 30, 143        | 8.8, 79       | 0          |
| `cycle_factor=0.5`, `noise_samples=256`, `clark` | 1.6, 19     | 43, 209        | 4.0, 34       | 0          |
| `cycle_factor=0.3`, `noise_samples=256`, `clark` | 1.5, 7.1    | 5.1, 20        | 2.8, 42       | 0          |
| `cycle_factor=0.1`, `noise_samples=256`, `clark` | 1.5, 11     | 2.6, 29        | 3.0, 39       | 0          |

For single thin sources the median error is the same with every setting, and no
setting cleans any flux from noise. Both sources of a pair are recovered more
accurately with `cycle_factor` at 0.3 or below. At 0.5 the brighter one is
recovered less accurately. The flux of thick sources is the same with every
setting, to within 1%.
