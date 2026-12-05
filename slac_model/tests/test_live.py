"""Tests for `slac_model.live.get_model_pvs` against real slac_db devices."""

from types import SimpleNamespace

import pytest
import slac_db.device as device

from slac_model import live
from slac_model.live import get_model_pvs


class TestQuad:
    def test_bdes_pv(self):
        cs_name = device.get_attribute("QM01", "cs_name")
        assert get_model_pvs(["QM01"], beampath="CU_HXR") == [f"{cs_name}:BDES"]


class TestCavity:
    def test_amplitude_phase_beamcode_pvs(self):
        # K21_3 has no `amplitude_des_beamcode1` / `phase_desired_beamcode1`
        # accessors, so the resolver falls back to `amplitude` / `phase_desired`.
        assert get_model_pvs(["K21_3"], beampath="CU_HXR") == [
            "KLYS:LI21:31:ENLD",
            "KLYS:LI21:31:PDES",
            "KLYS:LI21:31:BEAMCODE1_STAT",
        ]


class TestBPM:
    def test_x_y_tmit_pvs(self):
        accessors = device.get_all_accessors("BPM10")
        assert get_model_pvs(["BPM10"]) == [
            accessors["x"],
            accessors["y"],
            accessors["tmit"],
        ]


class TestProf:
    def test_measurement_pvs(self):
        accessors = device.get_all_accessors("YAG01")
        assert get_model_pvs(["YAG01"]) == [
            accessors["image"],
            accessors["n_bits"],
            accessors["n_col"],
            accessors["n_row"],
            accessors["orient_x"],
            accessors["orient_y"],
            accessors["resolution"],
        ]


class TestSkipped:
    @pytest.fixture(autouse=True)
    def fake_devices(self, monkeypatch):
        built = {
            "QM01": SimpleNamespace(
                cs_name="QUAD:IN20:121", device_type="QUAD", accessor={}
            ),
            "WS01": SimpleNamespace(
                cs_name="WIRE:IN20:531", device_type="WIRE", accessor={}
            ),
            "K21_3": SimpleNamespace(
                cs_name="KLYS:LI21:31", device_type="KLYS", accessor={}
            ),
        }
        monkeypatch.setattr(
            live.device,
            "build_device",
            lambda names: {n: built[n] for n in names},
            raising=False,
        )

    def test_unsupported_device_type_warns_and_skips(self):
        with pytest.warns(UserWarning, match="Skipping device 'WS01'"):
            pvs = get_model_pvs(["WS01", "QM01"])
        assert pvs == ["QUAD:IN20:121:BDES"]

    def test_cavity_without_beampath_warns_and_skips(self):
        with pytest.warns(UserWarning, match="Skipping cavity-shaped device 'K21_3'"):
            pvs = get_model_pvs(["K21_3", "QM01"])
        assert pvs == ["QUAD:IN20:121:BDES"]
