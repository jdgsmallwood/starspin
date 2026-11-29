"""Known-signal check for CASA fine-beam voltage calibration export."""

import importlib.util
from pathlib import Path
import sys

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "tests/tools"


def load_script(name):
    sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_casa_export_cancels_native_voltage_phases():
    convert = load_script("export_casa_fine_beam_gains").casa_to_voltage_gains
    gains = np.array([0.8 * np.exp(0.7j), 1.3 * np.exp(-1.8j), 0.5 * np.exp(2.3j)])
    native = gains[:, None] * gains[None, :].conj()
    ms_data = native.conj()
    casa = gains.conj()
    np.testing.assert_allclose(casa[:, None] * casa[None, :].conj(), ms_data)
    exported = convert(casa)
    beam_weights = exported.conj() / abs(exported) ** 2
    np.testing.assert_allclose(beam_weights * gains, np.ones(3), atol=1e-12)
