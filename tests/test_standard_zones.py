"""Tests for create_standard_zones from standard_zones.py."""

import pytest
from guv_calcs import CalcPlane, CalcVol, PhotStandard, Polygon2D
from guv_calcs.geometry import RoomDimensions
from guv_calcs.units import LengthUnits
from guv_calcs.standard_zones import create_standard_zones, DEFAULT_PLANE_NUM_POINTS


class TestCreateStandardZones:

    @pytest.fixture
    def dims_m(self):
        return RoomDimensions(polygon=Polygon2D.rectangle(6, 4), z=2.7)

    @pytest.fixture
    def dims_ft(self):
        return RoomDimensions(
            polygon=Polygon2D.rectangle(20, 13), z=9, units=LengthUnits.FEET,
        )

    def test_zone_ids(self, dims_m):
        zones = create_standard_zones(PhotStandard.ACGIH, dims_m)
        ids = [z.zone_id for z in zones]
        assert "WholeRoomFluence" in ids
        assert "EyeLimits" in ids
        assert "SkinLimits" in ids

    def test_zone_types(self, dims_m):
        zones = create_standard_zones(PhotStandard.ACGIH, dims_m)
        zone_map = {z.zone_id: z for z in zones}
        assert isinstance(zone_map["WholeRoomFluence"], CalcVol)
        assert isinstance(zone_map["EyeLimits"], CalcPlane)
        assert isinstance(zone_map["SkinLimits"], CalcPlane)

    def test_default_height_meters(self, dims_m):
        zones = create_standard_zones(PhotStandard.ACGIH, dims_m)
        zone_map = {z.zone_id: z for z in zones}
        assert zone_map["EyeLimits"].height == pytest.approx(1.8)
        assert zone_map["SkinLimits"].height == pytest.approx(1.8)

    def test_default_height_feet(self, dims_ft):
        # heights are defined in meters; other units get the exact conversion
        zones = create_standard_zones(PhotStandard.ACGIH, dims_ft)
        zone_map = {z.zone_id: z for z in zones}
        assert zone_map["EyeLimits"].height == pytest.approx(1.8 / 0.3048)

    @pytest.mark.parametrize("units, height", [
        ("inches", 1.8 / 0.0254), ("centimeters", 180.0), ("millimeters", 1800.0),
    ])
    def test_default_height_other_units(self, units, height):
        dims = RoomDimensions(polygon=Polygon2D.rectangle(600, 400), z=270, units=units)
        zones = create_standard_zones(PhotStandard.ACGIH, dims)
        zone_map = {z.zone_id: z for z in zones}
        assert zone_map["EyeLimits"].height == pytest.approx(height)

    def test_ul8802_height(self, dims_m):
        zones = create_standard_zones(PhotStandard.UL8802, dims_m)
        zone_map = {z.zone_id: z for z in zones}
        assert zone_map["EyeLimits"].height == pytest.approx(1.9)

    def test_ul8802_eye_calc_mode(self, dims_m):
        """UL8802 uses fluence_rate base with fov_horiz=180 override -> custom."""
        zones = create_standard_zones(PhotStandard.UL8802, dims_m)
        zone_map = {z.zone_id: z for z in zones}
        eye = zone_map["EyeLimits"]
        # fluence_rate base flags but fov_horiz overridden to 180
        assert eye.use_normal is False
        assert eye.fov_horiz == 180
        assert eye.fov_vert == 180

    def test_default_eye_calc_mode(self, dims_m):
        zones = create_standard_zones(PhotStandard.ACGIH, dims_m)
        zone_map = {z.zone_id: z for z in zones}
        assert zone_map["EyeLimits"].calc_mode == "eye_worst_case"

    def test_dose_mode_enabled(self, dims_m):
        zones = create_standard_zones(PhotStandard.ACGIH, dims_m)
        zone_map = {z.zone_id: z for z in zones}
        assert zone_map["EyeLimits"].dose is True
        assert zone_map["EyeLimits"].hours == 8.0
        assert zone_map["SkinLimits"].dose is True
        assert zone_map["SkinLimits"].hours == 8.0

    def test_wrf_grid_25_cubed(self, dims_m):
        zones = create_standard_zones(PhotStandard.ACGIH, dims_m)
        zone_map = {z.zone_id: z for z in zones}
        assert tuple(zone_map["WholeRoomFluence"].num_points) == (25, 25, 25)

    def test_plane_uses_num_points(self, dims_m):
        """Standard planes should use num_points_init, not spacing_init."""
        zones = create_standard_zones(PhotStandard.ACGIH, dims_m)
        zone_map = {z.zone_id: z for z in zones}
        for zid in ("EyeLimits", "SkinLimits"):
            z = zone_map[zid]
            assert z.geometry.num_points_init is not None
            assert z.geometry.spacing_init is None
            assert z.num_x == DEFAULT_PLANE_NUM_POINTS

    def test_large_room_grid_stays_bounded(self):
        """Very large room should not produce huge grids for standard zones."""
        dims = RoomDimensions(polygon=Polygon2D.rectangle(1000, 1000), z=100)
        zones = create_standard_zones(PhotStandard.ACGIH, dims)
        for zone in zones:
            for n in zone.num_points:
                assert n <= DEFAULT_PLANE_NUM_POINTS


class TestStandardZoneLock:
    """A room locks the standard zones it keeps fitted; nothing else is locked."""

    @pytest.fixture
    def room(self):
        from guv_calcs import Room
        return Room(x=6, y=4, z=2.7).add_standard_zones()

    def test_a_zone_outside_a_room_is_free_whatever_its_id(self):
        plane = CalcPlane.from_polygon([(0, 0), (1, 0), (1, 1), (0, 1)], height=1, zone_id="EyeLimits")
        assert not plane.is_standard
        plane.set_height(1.5)
        plane.set_calc_mode("planar_normal")
        assert plane.height == 1.5

    def test_extents_and_height_are_locked_however_they_are_set(self, room):
        eye = room.calc_zones["EyeLimits"]
        assert eye.is_standard
        for change in (
            lambda: eye.set_height(1.2),
            lambda: eye.set_dimensions(x2=3),
            lambda: setattr(eye, "geometry", eye.geometry.update_legacy(height=1.2)),
        ):
            with pytest.raises(ValueError, match="follows the room"):
                change()
        assert eye.height == pytest.approx(1.8)

    def test_calc_mode_is_locked(self, room):
        eye = room.calc_zones["EyeLimits"]
        mode = eye.calc_mode
        with pytest.raises(ValueError, match="calculation mode"):
            eye.set_calc_mode("planar_normal")
        with pytest.raises(ValueError, match="calculation mode"):
            eye.fov_vert = 10
        assert eye.calc_mode == mode
        eye.set_calc_mode(mode)  # no change, no complaint

    def test_resolution_and_dose_settings_stay_editable(self, room):
        eye = room.calc_zones["EyeLimits"]
        eye.set_num_points(20, 30)
        eye.set_spacing(0.5, 0.5)
        eye.set_offset(False)
        eye.set_dose_time(hours=4)
        assert tuple(eye.geometry.spacing_init) == (0.5, 0.5)

    def test_the_room_still_refits_a_locked_zone(self, room):
        room.set_dimensions(x=8)
        room.set_standard(PhotStandard.UL8802)
        eye = room.calc_zones["EyeLimits"]
        assert eye.geometry.x2 == pytest.approx(8)
        assert eye.height == pytest.approx(1.9)
        assert eye.is_standard

    def test_a_removed_zone_is_free_again(self, room):
        eye = room.calc_zones.pop("EyeLimits")
        assert not eye.is_standard
        eye.set_height(1.2)
        skin = room.calc_zones["SkinLimits"]
        room.remove_calc_zone("SkinLimits")
        assert not skin.is_standard

    def test_a_copy_keeps_its_own_lock(self, room):
        copy = room.copy()
        with pytest.raises(ValueError):
            copy.calc_zones["EyeLimits"].set_height(1.2)
        copy.set_dimensions(x=8)
        assert copy.calc_zones["EyeLimits"].geometry.x2 == pytest.approx(8)
        assert room.calc_zones["EyeLimits"].geometry.x2 == pytest.approx(6)

    def test_load_renames_another_kind_of_zone_under_a_reserved_id(self, room):
        from guv_calcs import Room
        data = room.to_dict()
        volume = dict(data["calc_zones"]["WholeRoomFluence"], zone_id="SkinLimits")
        data["calc_zones"]["SkinLimits"] = volume
        with pytest.warns(UserWarning, match="reserved"):
            loaded = Room.from_dict(data)
        kept = [z for k, z in loaded.calc_zones.items() if k.startswith("SkinLimits")]
        assert len(kept) == 1 and isinstance(kept[0], CalcVol) and not kept[0].is_standard
        assert kept[0].zone_id != "SkinLimits"


class TestLoadSaysWhatItRefits:

    @pytest.fixture
    def room(self):
        from guv_calcs import Room
        return Room(x=6, y=4, z=2.7).add_standard_zones()

    def _load(self, data):
        import warnings
        from guv_calcs import Room
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loaded = Room.from_dict(data)
        return loaded, [str(w.message) for w in caught if "now follows the room" in str(w.message)]

    def test_a_file_that_matches_its_room_loads_quietly(self, room):
        assert self._load(room.to_dict())[1] == []

    def test_a_customised_height_is_reported(self, room):
        eye = room.calc_zones["EyeLimits"]
        eye._geometry = eye.geometry.update_legacy(height=1.2)  # as 0.10.0 allowed
        loaded, messages = self._load(room.to_dict())
        assert loaded.calc_zones["EyeLimits"].height == pytest.approx(1.8)
        assert len(messages) == 1 and "EyeLimits" in messages[0] and "extents or height" in messages[0]

    def test_a_customised_calc_mode_is_reported(self, room):
        data = room.to_dict()
        data["calc_zones"]["SkinLimits"].update(calc_mode="fluence_rate", horiz=False, vert=False, use_normal=False)
        loaded, messages = self._load(data)
        assert len(messages) == 1 and "SkinLimits" in messages[0] and "calculation mode" in messages[0]

    def test_the_old_rounded_feet_height_is_not_worth_a_warning(self):
        from guv_calcs import Room
        room = Room(x=20, y=13, z=9, units="feet").add_standard_zones()
        for zone_id in ("EyeLimits", "SkinLimits"):
            zone = room.calc_zones[zone_id]
            zone._geometry = zone.geometry.update_legacy(height=5.9)  # 0.10.0's 1.8 m
        loaded, messages = self._load(room.to_dict())
        assert messages == []
        assert loaded.calc_zones["EyeLimits"].height == pytest.approx(1.8 / 0.3048)
