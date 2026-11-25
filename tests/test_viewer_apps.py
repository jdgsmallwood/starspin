"""Execute the real marimo cell graphs against small synthetic HDF5 files."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest


def load_app(name):
    pytest.importorskip("marimo")
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.app


@pytest.mark.parametrize("storage", ["uint16", "float32"])
def test_beam_viewer_cell_graph(tmp_path, storage, monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    path = tmp_path / "beam.h5"
    voltage = np.full((2, 3, 2, 2, 8, 2), (3, 4), dtype=np.float16)
    with h5py.File(path, "w") as output:
        output["beam_data"] = (
            voltage.view(np.uint16)
            if storage == "uint16"
            else voltage.astype(np.float32)
        )
    outputs, definitions = load_app("beams_explorer").run(
        defs={"path": SimpleNamespace(value=str(path))}
    )
    assert outputs
    assert definitions["start"].value == 0
    assert definitions["count"].value == 8
    # The final plotting cell has no exported definitions; its execution must succeed.


def test_visibility_viewer_cell_graph(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    path = tmp_path / "visibility.h5"
    values = np.zeros((2, 3, 3, 2, 2, 2), dtype=np.float32)
    values[..., 0] = 3
    values[..., 1] = 4
    with h5py.File(path, "w") as output:
        output["visibilities"] = values
        output["antenna_ids"] = [10, 11]
        output["baseline_receiver_indices"] = [[0, 0], [0, 1], [1, 1]]
        output["baseline_antenna_ids"] = [[10, 10], [10, 11], [11, 11]]
        output["vis_missing_nums"] = [[0, 100, 0], [1, 100, 1]]
        output["vis_seq_nums"] = [[0, 10], [10, 20]]
    outputs, definitions = load_app("visibilities_explorer").run(
        defs={"file_picker": SimpleNamespace(value=path)}
    )
    assert outputs
    np.testing.assert_allclose(definitions["selected_amplitude"], 5)
    np.testing.assert_allclose(definitions["selected_phase"], np.arctan2(4, 3))
    assert definitions["corr_matrix"].shape == (2, 2, 2, 2)
