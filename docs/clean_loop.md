# The CLEAN loop and its adaptive mask

RM-CLEAN runs a Hogbom loop: it finds the peak of the residual inside a mask,
takes a fraction (the gain) of it as a component, and subtracts that component
times the RMSF from the residual.

With `fdf_noise` set, the mask is adaptive. It starts at the brightest channel
and grows into touching channels above the mask threshold. While the RMSF
sidelobes of a bright source are still in the residual, the residual outside
the mask is noisier than the FDF noise, and the threshold is raised by that
ratio, so the mask does not grow onto the sidelobes. The noise outside the mask
is measured from its median absolute deviation. When the masked region is
cleaned down, the loop starts a new region at the next brightest channel.

## Options for long spectra

Each time the mask regrows, the loop measures the noise outside it, which takes
two medians over every channel outside the mask. On short FDFs this costs
little. On spectra of thousands of channels it is most of the loop's time.
Three options make the loop faster. Their defaults leave results unchanged.

| Option | Default | What it does |
|---|---|---|
| `cycle_factor` | 0.8 | The mask regrows when the peak falls to this fraction of its value at the last regrowth. Lower regrows less often. |
| `noise_samples` | None | The noise outside the mask is measured on at most this many channels, taken evenly. None uses them all. |
| `clark` | False | Clark minor cycles: between regrowths components are subtracted within the mask only, and from the rest of the spectrum at the next regrowth. The components are those of the Hogbom loop, but divergence is checked at each regrowth instead of each iteration. |

They are set on `RMCleanOptions`, `MinorLoopOptions` or `MinorLoopBatchOptions`.
`clark` only applies with the adaptive mask, to spectra with no NaN.

```python
from rm_lite.utils.clean import MinorLoopBatchOptions

options = MinorLoopBatchOptions(
    max_iter=100_000,
    gain=0.3,
    mask_threshold=5 * noise,
    stopping_threshold=3 * noise,
    noise=noise,
    cycle_factor=0.1,
    noise_samples=256,
    clark=True,
)
```

## Speed

On 1096 delay spectra of 2844 channels (from radio interferometric data, cleaned
in delay with gain 0.3), on 4 threads:

| Options | Time | Residual against the defaults (median, max) |
|---|---|---|
| defaults | 4.6 s | identical |
| `clark` | 4.5 s | identical to rounding |
| `cycle_factor=0.1` | 2.6 s | 0.42, 0.74 times the noise |
| `cycle_factor=0.1`, `noise_samples=256` | 1.6 s | 0.42, 0.72 times the noise |
| all three | 0.84 s | 0.42, 0.72 times the noise |

`clark` on its own gains little, because the noise measurement dominates. Once
the mask regrows less often and its noise is cheap to measure, the subtraction
over the whole spectrum is what is left, and `clark` cuts it.

## Accuracy on FDFs

On 300 simulated FDFs of 288 channels (one Faraday-thin source, a pair with the
fainter one behind an RMSF null, a Faraday-thick source, or noise only; gain
0.1, mask at 5 and stopping at 1 times the noise), the error in the recovered
flux of the main component, as a median and a maximum over the FDFs, in units
of the noise:

| Options | Thin source | Pair | Noise only (flux cleaned) |
|---|---|---|---|
| defaults | 0.82, 1.06 | 1.58, 28.8 | 0 |
| `cycle_factor=0.5` | 0.82, 1.06 | 5.26, 40.4 | 0 |
| `cycle_factor=0.3`, `noise_samples=256`, `clark` | 0.82, 1.06 | 0.84, 12.3 | 0 |
| `cycle_factor=0.1`, `noise_samples=256`, `clark` | 0.82, 1.06 | 0.73, 4.0 | 0 |

Thin sources and noise are unchanged. The fainter source of a pair is
recovered better with `cycle_factor` at 0.3 or below, and worse at 0.5. FDFs
are short, so the loop is quick with the defaults.
