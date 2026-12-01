"""Per-lamp and per-wavelength values count reflected light."""

import numpy as np
import pytest

from guv_calcs import Room, Lamp, EYE_LIMITS, SKIN_LIMITS, WHOLE_ROOM_FLUENCE
from guv_calcs.ashrae241 import Ashrae241Inputs, space_types
from guv_calcs.safety import PhotStandard, effective_tlvs


def _room(*wavelengths, reflectance=0.3):
    room = Room(x=6, y=4, z=2.7, units="meters")
    for i, wl in enumerate(wavelengths):
        x = 1 + 4 * i
        lamp = Lamp.from_keyword("aerolamp", lamp_id=f"l{i}").move(x, 2, 2.6).aim(x, 2, 0)
        lamp.set_wavelength(wl)
        room.add_lamp(lamp)
    room.add_standard_zones()
    room.set_reflectance(reflectance)
    room.calculate()
    return room


@pytest.fixture(scope="module")
def one_kind():
    return _room(222)


@pytest.fixture(scope="module")
def mixed():
    return _room(222, 254)


def test_fluence_by_wavelength_is_the_whole_fluence(one_kind):
    zone = one_kind.calc_zones[WHOLE_ROOM_FLUENCE]
    assert zone.reflected_values.mean() > 0.1 * zone.base_values.mean()
    by_wv = zone.calculator.cache.by_wavelength(one_kind.lamps, reduce=np.mean)
    assert by_wv[222] == pytest.approx(zone.values.mean(), rel=1e-5)


def test_wavelengths_share_the_reflected_light(mixed):
    zone = mixed.calc_zones[WHOLE_ROOM_FLUENCE]
    by_wv = zone.calculator.cache.by_wavelength(mixed.lamps)
    assert by_wv[222] + by_wv[254] == pytest.approx(zone.values, rel=1e-4)
    for i, wv in enumerate((222, 254)):
        direct = zone.lamp_cache[f"l{i}"].values
        assert (by_wv[wv] >= direct - 1e-9).all() and by_wv[wv].sum() > direct.sum()


def test_no_reflectance_leaves_the_direct_values(one_kind):
    room = _room(222, reflectance=0)
    zone = room.calc_zones[WHOLE_ROOM_FLUENCE]
    by_lamp = zone.calculator.cache.values_by_lamp()
    assert by_lamp["l0"] == pytest.approx(zone.lamp_cache["l0"].values)


def test_efficacy_and_ozone_use_the_whole_fluence(one_kind):
    mean = float(one_kind.calc_zones[WHOLE_ROOM_FLUENCE].values.mean())
    assert one_kind.get_efficacy_data().fluence[222] == pytest.approx(mean, rel=1e-5)
    rate = one_kind.air_changes + one_kind.ozone_decay_constant
    assert one_kind.estimate_ozone_increase() == pytest.approx(mean * 10 / rate, rel=1e-5)


def test_ashrae241_counts_reflected_light(one_kind):
    name = next(n for n, s in space_types().items() if s.rp_cfm is not None)
    lit = one_kind.copy()
    lit.ashrae241 = Ashrae241Inputs(name)
    dark = _room(222, reflectance=0)
    dark.ashrae241 = Ashrae241Inputs(name)
    zone = lit.calc_zones[WHOLE_ROOM_FLUENCE]
    ratio = zone.values.mean() / zone.base_values.mean()
    assert lit.check_ashrae241().v_uv == pytest.approx(dark.check_ashrae241().v_uv * ratio, rel=1e-3)


def test_safety_check_counts_reflected_light(one_kind):
    result = one_kind.check_lamps()
    lamp = result.lamp_results["l0"]
    assert lamp.eye_dose_max == pytest.approx(one_kind.calc_zones[EYE_LIMITS].get_values().max(), rel=1e-5)
    assert lamp.skin_dose_max == pytest.approx(one_kind.calc_zones[SKIN_LIMITS].get_values().max(), rel=1e-5)


def test_effective_tlvs_default_to_the_rooms_standard():
    room = _room(222, reflectance=0)
    room.standard = PhotStandard.ICNIRP
    lamp = room.lamps["l0"]
    tlvs = effective_tlvs(room, room.calc_zones[EYE_LIMITS])
    assert tlvs[np.isfinite(tlvs)] == pytest.approx(lamp.get_tlvs(PhotStandard.ICNIRP)[1])
    assert lamp.get_tlvs(PhotStandard.ICNIRP)[1] != lamp.get_tlvs(PhotStandard.ACGIH)[1]
