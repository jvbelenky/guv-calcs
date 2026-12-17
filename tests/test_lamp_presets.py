"""Built-in lamp presets: every config loads, and the catalog's promises hold."""

import warnings

import numpy as np
import pytest

from guv_calcs import Lamp, Room
from guv_calcs.lamp import LAMP_CONFIGS, get_valid_keys, is_legacy, resolve_keyword


@pytest.mark.parametrize("key", get_valid_keys())
def test_every_preset_loads_with_its_wavelength(key):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lamp = Lamp.from_keyword(key)
    cfg = LAMP_CONFIGS[key]
    assert lamp.get_total_power() > 0
    assert round(lamp.wavelength) == cfg["peak_wavelength"]
    assert (lamp.spectrum is not None) == ("spectrum_file" in cfg)


def test_non_254_presets_carry_a_spectrum():
    for key, cfg in LAMP_CONFIGS.items():
        if cfg["peak_wavelength"] != 254:
            assert "spectrum_file" in cfg, key


def test_254nm_presets_are_low_pressure_mercury():
    lamp = Lamp.from_keyword("airia_aa_c_350")
    assert lamp.guv_type.value == "lphg"
    assert lamp.wavelength == 254


def test_legacy_presets():
    assert is_legacy("beacon")
    assert is_legacy("nukit_torch_v1")
    assert not is_legacy("aerolamp")


def test_renamed_torch_key_still_resolves():
    assert resolve_keyword("nukit_torch")[0] == "nukit_torch_v1"
    assert resolve_keyword("NuKit Torch")[0] == "nukit_torch_v1"


def test_ies_model_numbers_resolve():
    assert resolve_keyword("AI-C-1400")[0] == "airia_aa_c_1400"
    assert resolve_keyword("Krypton-36")[0] == "faruv_krypton_36"


def test_wall_fixture_housing_sits_flat_on_the_wall():
    """AiriA Cirrus beams horizontally: depth along the beam, long side along the wall."""
    room = Room(x=6, y=4, z=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        room.place_lamp("airia_aa_c_350")
    lamp = next(iter(room.lamps.values()))
    corners = lamp.geometry.get_bounding_box_corners()
    extents = corners.max(axis=0) - corners.min(axis=0)
    beam = np.abs(lamp.aim_point - lamp.position)
    assert beam[2] < 1e-6  # aimed level
    assert extents[0] == pytest.approx(0.189, abs=0.01)  # depth off the x wall
    assert extents[1] == pytest.approx(0.886, abs=0.01)  # along the wall
    assert extents[2] == pytest.approx(0.117, abs=0.01)  # vertical


def test_save_with_renamed_preset_key_loads_under_the_new_key():
    lamp = Lamp.from_keyword("nukit_torch_v1")
    data = lamp.to_dict()
    data["preset_id"] = "nukit_torch"  # as saved before the rename
    assert Lamp.from_dict(data).preset_id == "nukit_torch_v1"
    data["preset_id"] = "custom"
    assert Lamp.from_dict(data).preset_id == "custom"
