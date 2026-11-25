from pathlib import Path
import sys

import h5py
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from beam_data import read_beam_power


@pytest.mark.parametrize("storage", ["uint16", "float32"])
def test_selected_beam_power_decodes_components_and_bounds_window(tmp_path, storage):
    path = tmp_path / "beam.h5"
    values = np.zeros((2, 3, 2, 2, 8, 2), dtype=np.float16)
    values[1, :, 1, 0, 5:, :] = (3, 4)
    with h5py.File(path, "w") as output:
        output["beam_data"] = (
            values.view(np.uint16) if storage == "uint16" else values.astype(np.float32)
        )
    np.testing.assert_array_equal(
        read_beam_power(path, 1, 1, 0, 5, 99), np.full((3, 3), 25)
    )
    np.testing.assert_array_equal(
        read_beam_power(path, 0, 1, 0, 5, 2), np.zeros((3, 2))
    )
    with pytest.raises(ValueError, match="outside"):
        read_beam_power(path, 0, 0, 0, 8, 1)
    with pytest.raises(ValueError, match="out of range"):
        read_beam_power(path, -1, 0, 0, 0, 1)
    with pytest.raises(ValueError, match="positive"):
        read_beam_power(path, 0, 0, 0, 0, 0)


def test_rejects_non_voltage_output(tmp_path):
    path = tmp_path / "detected.h5"
    with h5py.File(path, "w") as output:
        output["beam_data"] = np.zeros((1, 2, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="Expected beam_data"):
        read_beam_power(path, 0, 0, 0, 0, 1)
