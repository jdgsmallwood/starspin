# HDF5 viewers

Install the optional viewer dependencies in a Python virtual environment:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-viewer.txt
.venv/bin/marimo run scripts/visibilities_explorer.py
# Or inspect complex-voltage beam output:
.venv/bin/marimo run scripts/beams_explorer.py
```

The visibility explorer displays the HDF5 schema, capture metadata, receiver
mapping, packet loss, and selected visibility amplitudes and phases for `.h5`
and `.hdf5` files (including replay output named `visibilities.hdf5`).

The beam explorer reads a selected block, polarization, beam, and sample window
from `beam_data`, decoding `uint16` half-precision bit patterns to plot native
power against channel and sample index. Detected bandpass and pulsar-fold
products use different schemas.

Run the viewer cell-graph regression tests with
`python3 -m pytest tests/test_viewer_apps.py` after installing both
`requirements-test.txt` and `requirements-viewer.txt`.

For a remote host, forward marimo's port (default 2718), for example
`ssh -L 2718:localhost:2718 your-host`, and open the local URL.

Reproducible fixtures and numerical checks are in
[`tests/tools/`](../tests/tools/README.md). See
[docs/deployment.md](../docs/deployment.md) for external site configuration.
