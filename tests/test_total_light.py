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


def test_each_wavelength_gets_exactly_its_own_reflected_light(mixed):
    """Light is carried through the bounces per kind: a wavelength's share in
    a mixed room is what its lamp gives alone."""
    for zone_id in (WHOLE_ROOM_FLUENCE, EYE_LIMITS, SKIN_LIMITS):
        zone = mixed.calc_zones[zone_id]
        by_wv = zone.calculator.cache.by_wavelength(mixed.lamps)
        if zone_id == WHOLE_ROOM_FLUENCE:  # (an eye plane takes the worst view, not the sum)
            assert by_wv[222] + by_wv[254] == pytest.approx(zone.values, rel=1e-4, abs=1e-6)
        for i, wv in enumerate((222, 254)):
            alone = mixed.copy()
            alone.lamps.pop(f"l{1 - i}")
            alone.calculate()
            assert by_wv[wv] == pytest.approx(alone.calc_zones[zone_id].values, rel=1e-3, abs=1e-6)


def test_surfaces_carry_each_kind_of_light(mixed):
    for surface in mixed.surfaces.values():
        incident = surface.incident_by_kind()
        assert len(incident) == 2
        total = sum(incident.values())
        assert total == pytest.approx(np.asarray(surface.plane.values, float).reshape(-1), rel=1e-4)


def test_lamps_of_one_kind_share_its_reflected_light():
    room = _room(222, 222)
    zone = room.calc_zones[WHOLE_ROOM_FLUENCE]
    by_lamp = zone.calculator.cache.values_by_lamp()
    assert by_lamp["l0"] + by_lamp["l1"] == pytest.approx(zone.values, rel=1e-4)
    for lamp_id, values in by_lamp.items():
        assert values.sum() > 1.1 * zone.lamp_cache[lamp_id].values.sum()
    assert len(next(iter(room.surfaces.values())).incident_by_kind()) == 1


def test_a_lamp_that_changes_wavelength_takes_its_reflected_light_along(mixed):
    room = mixed.copy()
    room.calculate()
    zone = room.calc_zones[WHOLE_ROOM_FLUENCE]
    before = zone.calculator.cache.by_wavelength(room.lamps, reduce=np.mean)
    room.lamps["l1"].set_wavelength(265)
    room.calculate()
    after = zone.calculator.cache.by_wavelength(room.lamps, reduce=np.mean)
    assert set(after) == {222, 265}
    assert after[265] == pytest.approx(before[254], rel=1e-5)
    assert after[222] == pytest.approx(before[222], rel=1e-5)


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
