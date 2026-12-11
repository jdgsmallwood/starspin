"""Read a bounded selection of Starspin complex-voltage beam output."""

import h5py
import numpy as np


def read_beam_power(path, block, polarization, beam, start, count):
    """Return channel × sample power without loading the rest of the capture."""
    if count <= 0 or start < 0:
        raise ValueError("Sample start must be nonnegative and count positive")
    with h5py.File(path, "r") as capture:
        data = capture["beam_data"]
        if data.ndim != 6 or data.shape[-1] != 2:
            raise ValueError(
                "Expected beam_data[block, channel, pol, beam, sample, real/imag]"
            )
        for value, size in zip(
            (block, polarization, beam), (data.shape[0], data.shape[2], data.shape[3])
        ):
            if not 0 <= value < size:
                raise ValueError("Block, polarization or beam index out of range")
        if start >= data.shape[4]:
            raise ValueError("Sample start is outside this block")
        values = data[block, :, polarization, beam, start : start + count, :]
    if values.dtype.kind == "u" and values.dtype.itemsize == 2:
        # The native writer stores IEEE half-precision bit patterns as uint16.
        values = values.view(np.dtype(values.dtype.byteorder + "f2"))
    elif values.dtype.kind != "f":
        raise ValueError(
            "Expected uint16 half-precision bits or floating-point components"
        )
    values = values.astype(np.float32)
    return values[..., 0] ** 2 + values[..., 1] ** 2
