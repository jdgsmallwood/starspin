import marimo

__generated_with = "0.25.2"
app = marimo.App(width="full")


@app.cell
def _():
    from pathlib import Path
    import sys
    import h5py
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from beam_data import read_beam_power

    return h5py, mo, np, plt, read_beam_power


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        """
    # Starspin Beam Explorer

    Inspect complex-voltage `beam_data` HDF5 output. Power is in native units,
    without flux calibration. Select one block, polarization and beam; only the
    requested sample window is read. Channel and sample axes use stored indices.
    """
    )
    path = mo.ui.text(label="HDF5 file", full_width=True)
    path
    return (path,)


@app.cell
def _(h5py, mo, path):
    mo.stop(not path.value, mo.md("Enter a beam HDF5 file path."))
    try:
        with h5py.File(path.value, "r") as _file:
            shape = _file["beam_data"].shape
        if len(shape) != 6 or shape[-1] != 2 or min(shape) == 0:
            raise ValueError(
                "Expected nonempty [block, channel, pol, beam, sample, real/imag] data"
            )
    except (OSError, KeyError, ValueError) as _error:
        mo.stop(True, mo.callout(str(_error), kind="danger"))
    block = mo.ui.number(start=0, stop=shape[0] - 1, step=1, value=0, label="Block")
    polarization = mo.ui.number(
        start=0, stop=shape[2] - 1, step=1, value=0, label="Polarization"
    )
    beam = mo.ui.number(start=0, stop=shape[3] - 1, step=1, value=0, label="Beam")
    start = mo.ui.number(
        start=0, stop=shape[4] - 1, step=1, value=0, label="First sample"
    )
    count = mo.ui.number(
        start=1, stop=shape[4], step=1, value=min(4096, shape[4]), label="Samples"
    )
    mo.hstack([block, polarization, beam, start, count], wrap=True)
    return beam, block, count, polarization, start


@app.cell
def _(
    beam,
    block,
    count,
    mo,
    np,
    path,
    plt,
    polarization,
    read_beam_power,
    start,
):
    try:
        power = read_beam_power(
            path.value,
            int(block.value),
            int(polarization.value),
            int(beam.value),
            int(start.value),
            int(count.value),
        )
    except (OSError, KeyError, ValueError) as _error:
        mo.stop(True, mo.callout(str(_error), kind="danger"))
    _figure, _axes = plt.subplots(1, 3, figsize=(16, 4), constrained_layout=True)
    _image = _axes[0].imshow(
        10 * np.log10(np.maximum(power, np.finfo(np.float32).tiny)),
        origin="lower",
        aspect="auto",
        extent=(
            start.value - 0.5,
            start.value + power.shape[1] - 0.5,
            -0.5,
            power.shape[0] - 0.5,
        ),
    )
    _axes[0].set(xlabel="Sample", ylabel="Channel", title="Power waterfall")
    _figure.colorbar(_image, ax=_axes[0], label="dB (native units)")
    _axes[1].plot(power.mean(axis=1))
    _axes[1].set(xlabel="Channel", ylabel="Mean power")
    _axes[2].plot(start.value + np.arange(power.shape[1]), power.mean(axis=0))
    _axes[2].set(xlabel="Sample", ylabel="Mean power")
    plt.close(_figure)
    _figure
    return


if __name__ == "__main__":
    app.run()
