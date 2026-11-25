# HDF5 viewers

Install the optional viewer dependencies in a Python virtual environment:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-viewer.txt
.venv/bin/marimo run scripts/visibilities_explorer.py
# Or inspect complex-voltage beam output:
.venv/bin/marimo run scripts/beams_explorer.py
```

The visibility explorer shows the HDF5 schema, capture metadata, receiver mapping,
packet loss, and selected visibility amplitudes and phases. It accepts `.h5` and
`.hdf5` files, including reviewer replay output named `visibilities.hdf5`.

The beam explorer reads one selected block, polarization, beam, and sample window
of `beam_data`, then plots power against channel and sample index. It decodes the
native writer's uint16 half-precision bit patterns. These plots use native power
units; they do not supply flux calibration or a physical frequency/time axis.
Detected bandpass and pulsar-fold products have different schemas.

Run the viewer cell-graph regression tests with `python -m pytest tests/test_viewer_apps.py`
after installing the viewer and test requirements. CI installs both sets.

For a remote host, forward marimo's displayed port (normally 2718), for example
`ssh -L 2718:localhost:2718 your-host`, and open the local URL.

Reproducible fixtures, numerical checks, and benchmark runners live in
[`tests/tools/`](../tests/tools/README.md), rather than this user-facing directory.
One-off capture, launch, analysis, and legacy notebook scripts have been removed.
Site launchers belong with external [deployment configuration](../docs/deployment.md).
