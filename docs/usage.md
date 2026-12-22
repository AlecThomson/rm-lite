# Usage and examples

The following notebooks should serve as a guide to using `rm-lite`. These
notebooks are run during the automated testing, so if you can read this the
examples should work as written.

`rm-lite` logs only errors. To see progress and notes, such as why `rmsynth_3d`
builds a per-pixel RMSF, lower its logger:

```python
import logging

from rm_lite.utils.logging import logger

logger.setLevel(logging.INFO)
```

```{toctree}
:maxdepth: 1
:caption: Example notebooks:
examples/rmsynth_1d.ipynb
examples/rmclean_1d.ipynb
examples/rmclean_multiscale_1d.ipynb
examples/weighting_1d.ipynb
examples/reference_lambda_sq.ipynb
examples/batch_1d.ipynb
examples/rmsynth_2d.ipynb
examples/rmsynth_3d.ipynb
examples/rmsynth_3d_stokes_i.ipynb
examples/rmclean_3d.ipynb
examples/parallel_3d_dask.ipynb
```

```{toctree}
:maxdepth: 1
:caption: Notes:
clean_loop
performance
versioning
```
