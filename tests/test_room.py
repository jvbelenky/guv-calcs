"""Tests for the Room class."""

import pytest
import numpy as np
from guv_calcs import Room, Lamp, CalcPlane, CalcVol, Polygon2D
from guv_calcs.lamp.lamp_type import LampUnitType
from guv_calcs.standard_zones import STANDARD_ZONE_IDS
from guv_calcs.units import convert_length


class TestRoomInitialization:
    """Tests for Room initialization and default values."""

    def test_default_dimensions_meters(self):
        """Room should have default dimensions of 6x4x2.7 meters."""
        room = Room()
        assert room.x == 6
        assert room.y == 4
        assert room.z == 2.7
        assert room.units == "meters"

    def test_default_dimensions_feet(self):
        """Room should have default dimensions of 20x13x9 feet when units='feet'."""
        room = Room(units="feet")
        assert room.x == 20
        assert room.y == 13
        assert room.z == 9
        assert room.units == "feet"

    def test_custom_dimensions(self):
        """Room should accept custom dimensions."""
        room = Room(x=10, y=8, z=3.0, units="meters")
        assert room.x == 10
        assert room.y == 8
        assert room.z == 3.0

    def test_volume_calculation(self):
        """Room volume should be calculated correctly."""
        room = Room(x=6, y=4, z=2.7, units="meters")
        expected_volume = 6 * 4 * 2.7
        assert np.isclose(room.volume, expected_volume)

    def test_dimensions_property(self):
        """Room dimensions property should return tuple of (x, y, z)."""
        room = Room(x=6, y=4, z=2.7)
        assert room.dimensions == (6, 4, 2.7)

    def test_reflectance_enabled_by_default(self):
        """Reflectance should be enabled by default."""
        room = Room()
        assert room.ref_manager.enabled is True

    def test_reflectance_disabled(self):
        """Reflectance can be disabled at initialization."""
        room = Room(enable_reflectance=False)
        assert room.ref_manager.enabled is False


class TestRoomUnits:
    """Tests for unit handling in Room."""

    def test_set_units_changes_unit_label(self, basic_room):
        """set_units should change the units label."""
        basic_room.set_units("feet")
        assert basic_room.units == "feet"

    def test_initial_units_meters(self, basic_room):
        """Room initialized with meters should have meters as units."""
        assert basic_room.units == "meters"

    def test_initial_units_feet(self, room_feet):
        """Room initialized with feet should have feet as units."""
        assert room_feet.units == "feet"

    def test_set_dimensions(self, basic_room):
        """Room dimensions can be changed after initialization."""
        basic_room.set_dimensions(x=10, y=8, z=3.5)
        assert basic_room.x == 10
        assert basic_room.y == 8
        assert basic_room.z == 3.5

    def test_set_units_preserves_calculated_values(self, calculated_room):
        """Changing room units should not invalidate zone values."""
        values = {}
        for zid, zone in calculated_room.calc_zones.items():
            if zone.values is not None:
                values[zid] = zone.values.copy()
        calculated_room.set_units("feet")
        for zid, before in values.items():
            after = calculated_room.calc_zones[zid].values
            assert after is not None, f"{zid} values were cleared"
            assert np.allclose(before, after), f"{zid} values changed"

    def test_set_units_roundtrip_preserves_values(self, calculated_room):
        """meters -> feet -> meters should preserve values."""
        values_orig = {}
        for zid, zone in calculated_room.calc_zones.items():
            if zone.values is not None:
                values_orig[zid] = zone.values.copy()
        calculated_room.set_units("feet")
        calculated_room.set_units("meters")
        for zid, orig in values_orig.items():
            after = calculated_room.calc_zones[zid].values
            assert after is not None
            assert np.allclose(orig, after)

    def test_set_units_converts_lamp_positions(self):
        """Lamp positions should convert when units change."""
        room = Room(x=6, y=4, z=2.7, units="meters")
        lamp = Lamp.from_keyword("aerolamp").move(3, 2, 2.7).aim(3, 2, 0)
        room.add_lamp(lamp)
        room.set_units("feet")
        lamp = list(room.lamps.values())[0]
        assert lamp.x == pytest.approx(3 / 0.3048, rel=1e-3)

    def test_set_units_converts_zone_geometry(self):
        """Zone geometry should scale when units change, preserving num_points."""
        room = Room(x=6, y=4, z=2.7, units="meters")
        room.add_standard_zones()
        zone = room.calc_zones["SkinLimits"]
        num_x_before = zone.num_x
        room.set_units("feet")
        # num_points preserved (unit-independent)
        assert zone.num_x == num_x_before
        # Effective spacing scales approximately (rounding from _set_spacing)
        assert zone.x_spacing == pytest.approx(room.x / zone.num_x, rel=0.02)


@pytest.mark.filterwarnings("ignore:aerolamp exceeds room boundaries")
class TestRoomLampManagement:
    """Tests for lamp management in Room."""

    def test_add_lamp(self, basic_room, positioned_lamp):
        """Lamp should be added to room.lamps dict."""
        basic_room.add_lamp(positioned_lamp)
        assert len(basic_room.lamps) == 1
        assert positioned_lamp.lamp_id in basic_room.lamps

    def test_add_multiple_lamps(self, basic_room):
        """Multiple lamps can be added to a room."""
        lamp1 = Lamp.from_keyword("aerolamp").move(2, 2, 2.5)
        lamp2 = Lamp.from_keyword("ushio_b1").move(4, 2, 2.5)
        basic_room.add_lamp(lamp1).add_lamp(lamp2)
        assert len(basic_room.lamps) == 2

    def test_place_lamp_by_keyword(self, basic_room):
        """place_lamp should work with a keyword string."""
        basic_room.place_lamp("aerolamp")
        assert len(basic_room.lamps) == 1

    def test_remove_lamp(self, room_with_lamp):
        """Lamp should be removed from room."""
        lamp_id = list(room_with_lamp.lamps.keys())[0]
        room_with_lamp.remove_lamp(lamp_id)
        assert len(room_with_lamp.lamps) == 0


@pytest.mark.filterwarnings("ignore:aerolamp exceeds room boundaries")
class TestLampPlacementModes:
    """Tests for lamp placement modes (downlight, corner, edge, horizontal)."""

    def test_place_lamp_downlight_mode(self, basic_room):
        """Downlight mode places lamp in center pointing down."""
        basic_room.place_lamp("aerolamp", mode="downlight")
        lamp = list(basic_room.lamps.values())[0]
        # Should be roughly centered
        assert 2.5 < lamp.position[0] < 3.5
        assert 1.5 < lamp.position[1] < 2.5
        # Aiming straight down (aim x,y equals position x,y)
        assert lamp.aimx == pytest.approx(lamp.position[0], abs=0.01)
        assert lamp.aimy == pytest.approx(lamp.position[1], abs=0.01)

    def test_place_lamp_corner_mode(self, basic_room):
        """Corner mode places lamp at corners."""
        basic_room.place_lamp("aerolamp", mode="corner")
        lamp = list(basic_room.lamps.values())[0]
        x, y = lamp.position[:2]
        # Should be near a corner
        near_corner = (x < 0.5 or x > 5.5) and (y < 0.5 or y > 3.5)
        assert near_corner

    def test_place_lamp_edge_mode(self, basic_room):
        """Edge mode places lamp at edge centers."""
        basic_room.place_lamp("aerolamp", mode="edge")
        lamp = list(basic_room.lamps.values())[0]
        x, y = lamp.position[:2]
        # Should be near an edge center (mid x or mid y, but on edge)
        near_x_mid = 2.5 < x < 3.5
        near_y_mid = 1.5 < y < 2.5
        on_edge = (y < 0.5 or y > 3.5) or (x < 0.5 or x > 5.5)
        assert (near_x_mid or near_y_mid) and on_edge

    def test_place_lamp_corner_mode_fills_all_corners(self, basic_room):
        """Corner mode fills all 4 corners before switching to edges."""
        for _ in range(4):
            basic_room.place_lamp("aerolamp", mode="corner")
        positions = [(l.position[0], l.position[1]) for l in basic_room.lamps.values()]
        # All 4 should be at different corners
        corners_hit = set()
        for x, y in positions:
            if x < 0.5 and y < 0.5:
                corners_hit.add("bl")
            elif x > 5.5 and y < 0.5:
                corners_hit.add("br")
            elif x < 0.5 and y > 3.5:
                corners_hit.add("tl")
            elif x > 5.5 and y > 3.5:
                corners_hit.add("tr")
        assert len(corners_hit) == 4

    def test_place_lamp_with_tilt(self, basic_room):
        """Tilt parameter forces exact tilt angle."""
        basic_room.place_lamp("aerolamp", mode="corner", tilt=30.0)
        lamp = list(basic_room.lamps.values())[0]
        # Calculate actual tilt
        from guv_calcs.lamp.lamp_placement import calculate_tilt
        actual_tilt = calculate_tilt(
            lamp.position[2],
            (lamp.position[0], lamp.position[1]),
            (lamp.aimx, lamp.aimy)
        )
        assert actual_tilt == pytest.approx(30.0, abs=2.0)

    def test_place_lamp_with_max_tilt(self, basic_room):
        """Max_tilt parameter limits tilt angle."""
        basic_room.place_lamp("aerolamp", mode="corner", max_tilt=20.0)
        lamp = list(basic_room.lamps.values())[0]
        from guv_calcs.lamp.lamp_placement import calculate_tilt
        actual_tilt = calculate_tilt(
            lamp.position[2],
            (lamp.position[0], lamp.position[1]),
            (lamp.aimx, lamp.aimy)
        )
        assert actual_tilt <= 20.5  # Small tolerance

    def test_place_lamp_invalid_mode(self, basic_room):
        """Invalid mode raises ValueError."""
        with pytest.raises(ValueError, match="invalid lamp placement mode"):
            basic_room.place_lamp("aerolamp", mode="invalid")

    def test_place_lamp_horizontal_mode(self, basic_room):
        """Horizontal mode places lamp at edge aimed straight horizontally."""
        basic_room.place_lamp("aerolamp", mode="horizontal")
        lamp = list(basic_room.lamps.values())[0]
        # Lamp Z should equal aim Z (horizontal)
        assert lamp.position[2] == pytest.approx(lamp.aimz, abs=0.001)


@pytest.mark.filterwarnings("ignore:aerolamp exceeds room boundaries")
class TestPolygonRoomPlacement:
    """Tests for lamp placement in polygon rooms."""

    def test_polygon_room_corner_mode(self):
        """Corner mode works with polygon rooms."""
        room = Room(polygon=Polygon2D.rectangle(6.0, 4.0), z=2.7)
        room.place_lamp("aerolamp", mode="corner")
        lamp = list(room.lamps.values())[0]
        x, y = lamp.position[:2]
        # Should be near a corner
        near_corner = (x < 0.5 or x > 5.5) and (y < 0.5 or y > 3.5)
        assert near_corner

    def test_polygon_room_edge_mode(self):
        """Edge mode works with polygon rooms."""
        room = Room(polygon=Polygon2D.rectangle(6.0, 4.0), z=2.7)
        room.place_lamp("aerolamp", mode="edge")
        lamp = list(room.lamps.values())[0]
        # Should be inside room
        assert room.dim.polygon.contains_point(lamp.position[0], lamp.position[1])

    def test_l_shaped_room_corner_mode(self):
        """Corner mode works with L-shaped polygon rooms."""
        l_shape = Polygon2D(vertices=(
            (0.0, 0.0), (6.0, 0.0), (6.0, 2.0),
            (3.0, 2.0), (3.0, 4.0), (0.0, 4.0)
        ))
        room = Room(polygon=l_shape, z=2.7)
        # L-shape has 6 vertices but only 5 convex corners (excludes reflex vertex at (3,2))
        for _ in range(5):
            room.place_lamp("aerolamp", mode="corner")
        assert len(room.lamps) == 5
        # All lamps should be inside room
        for lamp in room.lamps.values():
            x, y = lamp.position[:2]
            inside = l_shape.contains_point(x, y)
            # Or very close to boundary (offset)
            from guv_calcs.lamp.lamp_placement import _distance_to_polygon_boundary
            import numpy as np
            near_boundary = _distance_to_polygon_boundary(np.array([x, y]), l_shape) < 0.2
            assert inside or near_boundary


class TestStandardZoneResize:
    """Tests for standard zone grid safety when room is resized."""

    @pytest.mark.filterwarnings("ignore:.*exceeds room boundaries")
    def test_small_to_large_resize(self):
        """Resizing from tiny to large room should not crash or produce huge grids."""
        room = Room(x=0.1, y=0.1, z=0.1, units="meters")
        room.add_standard_zones()
        room.set_dimensions(x=100, y=100, z=10)
        for zone_id, zone in room.calc_zones.items():
            for n in zone.geometry.num_points:
                assert n <= 50, f"{zone_id} has {n} points in a dimension (max 50)"

    def test_large_to_small_resize(self):
        """Resizing from large to tiny room should not crash."""
        room = Room(x=50, y=50, z=10, units="meters")
        room.add_standard_zones()
        room.set_dimensions(x=0.1, y=0.1, z=0.1)

    def test_whole_room_fluence_stays_25_cubed(self):
        """WholeRoomFluence should stay at 25x25x25 after resize."""
        room = Room(x=6, y=4, z=2.7, units="meters")
        room.add_standard_zones()
        room.set_dimensions(x=20, y=15, z=5)
        wrf = room.calc_zones["WholeRoomFluence"]
        assert tuple(wrf.geometry.num_points) == (25, 25, 25)

    def test_unit_change_then_resize(self):
        """Changing units then resizing should not crash."""
        room = Room(x=6, y=4, z=2.7, units="meters")
        room.add_standard_zones()
        room.set_units("feet")
        room.set_dimensions(x=100, y=80, z=12)
        for zone_id, zone in room.calc_zones.items():
            for n in zone.geometry.num_points:
                assert n <= 50, f"{zone_id} has {n} points in a dimension (max 50)"


class TestRoomZoneManagement:
    """Tests for calc zone management in Room."""

    def test_add_standard_zones(self, room_with_lamp):
        """add_standard_zones should create SkinLimits, EyeLimits, WholeRoomFluence."""
        room_with_lamp.add_standard_zones()
        assert "SkinLimits" in room_with_lamp.calc_zones
        assert "EyeLimits" in room_with_lamp.calc_zones
        assert "WholeRoomFluence" in room_with_lamp.calc_zones

    def test_add_calc_zone(self, basic_room, calc_plane):
        """Custom calc zone can be added to room."""
        basic_room.add_calc_zone(calc_plane)
        assert "TestPlane" in basic_room.calc_zones

    def test_remove_calc_zone(self, room_with_zones):
        """Calc zone can be removed from room."""
        room_with_zones.remove_calc_zone("SkinLimits")
        assert "SkinLimits" not in room_with_zones.calc_zones


class TestRegistryAssignment:
    """Direct `registry[key] = obj` must uphold the same invariants as add()."""

    def test_setitem_assigns_id(self, basic_room, basic_lamp):
        basic_room.lamps["custom"] = basic_lamp
        assert basic_lamp.lamp_id == "custom"
        assert basic_room.lamps["custom"].id == "custom"

    def test_setitem_converts_units(self, room_feet, basic_lamp):
        """LampRegistry._validate converts units; setitem must not skip it."""
        assert basic_lamp.surface.units != room_feet.dim.units
        room_feet.lamps["a"] = basic_lamp
        assert basic_lamp.surface.units == room_feet.dim.units

    def test_setitem_type_checks(self, basic_room, calc_plane):
        with pytest.raises(TypeError):
            basic_room.lamps["a"] = calc_plane

    def test_setitem_overwrites_without_incrementing(self, basic_room, basic_lamp):
        """Unlike add(), setitem targets an exact key regardless of collision."""
        basic_room.add_lamp(basic_lamp)
        key = basic_lamp.lamp_id
        replacement = Lamp.from_keyword("aerolamp")
        basic_room.lamps[key] = replacement
        assert len(basic_room.lamps) == 1
        assert basic_room.lamps[key] is replacement


class TestRoomCalculation:
    """Tests for Room.calculate() functionality."""

    def test_calculate_populates_values(self, room_with_zones):
        """calculate() should populate zone values."""
        room_with_zones.calculate()
        zone = room_with_zones.calc_zones["WholeRoomFluence"]
        assert zone.values is not None
        assert zone.values.size > 0

    def test_calculate_values_positive(self, calculated_room):
        """Calculated fluence values should be positive."""
        zone = calculated_room.calc_zones["WholeRoomFluence"]
        assert np.all(zone.values >= 0)

    def test_calculate_returns_self(self, room_with_zones):
        """calculate() should return self for method chaining."""
        result = room_with_zones.calculate()
        assert result is room_with_zones


class TestRoomCalcState:
    """Tests for Room.get_calc_state() staleness tracking."""

    def test_lamp_without_photometry_does_not_change_calc_state(self, room_with_lamp):
        """A bare lamp is skipped by calculate(), so it must not mark the room stale."""
        before = room_with_lamp.get_calc_state()["lamps"]
        bare = Lamp(x=1, y=1, z=2.7, wavelength=222, guv_type="KRCL")
        room_with_lamp.add_lamp(bare)
        assert room_with_lamp.get_calc_state()["lamps"] == before
        bare.move(2, 2, 2.7)
        assert room_with_lamp.get_calc_state()["lamps"] == before

    def test_lamp_gaining_photometry_changes_calc_state(self, basic_room):
        """Once a lamp has photometry it joins the calculation and the state must change."""
        bare = Lamp(x=1, y=1, z=2.7, wavelength=222, guv_type="KRCL")
        basic_room.add_lamp(bare)
        before = basic_room.get_calc_state()["lamps"]
        basic_room.add_lamp(Lamp.from_keyword("aerolamp").move(3, 2, 2.7))
        assert basic_room.get_calc_state()["lamps"] != before

    def test_disabled_lamp_does_not_change_calc_state(self, room_with_lamp):
        before = room_with_lamp.get_calc_state()["lamps"]
        extra = Lamp.from_keyword("aerolamp").move(1, 1, 2.7)
        extra.enabled = False
        room_with_lamp.add_lamp(extra)
        assert room_with_lamp.get_calc_state()["lamps"] == before

    def test_lamp_without_photometry_does_not_change_update_state(self, room_with_lamp):
        """A bare lamp contributes no values, so its wavelength can't affect an update either."""
        before = room_with_lamp.get_update_state()["lamps"]
        bare = Lamp(x=1, y=1, z=2.7, wavelength=222, guv_type="KRCL")
        room_with_lamp.add_lamp(bare)
        assert room_with_lamp.get_update_state()["lamps"] == before

    def test_valid_lamp_wavelength_changes_update_state(self, basic_room):
        lamp = Lamp.from_keyword("aerolamp").move(3, 2, 2.7)
        basic_room.add_lamp(lamp)
        before = basic_room.get_update_state()["lamps"]
        lamp.intensity_units = (
            LampUnitType.UW_PER_CM2
            if lamp.intensity_units != LampUnitType.UW_PER_CM2
            else LampUnitType.MW_PER_SR
        )
        assert basic_room.get_update_state()["lamps"] != before


class TestRoomSerialization:
    """Tests for Room save/load functionality."""

    def test_to_dict(self, basic_room):
        """Room should serialize to dict."""
        data = basic_room.to_dict()
        assert data["x"] == 6
        assert data["y"] == 4
        assert data["z"] == 2.7
        assert data["units"] == "meters"

    def test_from_dict(self, basic_room):
        """Room should deserialize from dict."""
        data = basic_room.to_dict()
        new_room = Room.from_dict(data)
        assert new_room.x == basic_room.x
        assert new_room.y == basic_room.y
        assert new_room.z == basic_room.z

    def test_save_load_round_trip(self, room_with_zones, temp_file):
        """Room should survive save/load round trip."""
        room_with_zones.save(temp_file)
        loaded_room = Room.load(temp_file)
        assert loaded_room.x == room_with_zones.x
        assert loaded_room.y == room_with_zones.y
        assert loaded_room.z == room_with_zones.z
        assert "WholeRoomFluence" in loaded_room.calc_zones

    def test_copy(self, basic_room):
        """Room copy should be independent of original."""
        copy = basic_room.copy()
        copy.set_dimensions(x=10)
        assert basic_room.x == 6
        assert copy.x == 10


class TestRoomReflectance:
    """Tests for reflectance settings in Room."""

    def test_enable_reflectance(self, room_no_reflectance):
        """Reflectance can be enabled after initialization."""
        room_no_reflectance.enable_reflectance(True)
        assert room_no_reflectance.ref_manager.enabled is True

    def test_set_reflectance(self, basic_room):
        """Reflectance value can be set."""
        basic_room.set_reflectance(0.5)
        # Verify all surfaces have the reflectance set
        for surface in basic_room.surfaces.values():
            assert surface.R == 0.5

    def test_set_max_num_passes(self, basic_room):
        """Max number of reflectance passes can be set."""
        basic_room.set_max_num_passes(50)
        assert basic_room.ref_manager.max_num_passes == 50


class TestPolygonRoom:
    """Tests for polygon-based room shapes."""

    def test_origin_places_rectangle(self):
        room = Room(x=4, y=6, z=3, origin=(2, 12))
        assert room.dim.polygon.bounding_box == (2.0, 12.0, 6.0, 18.0)
        assert (room.x, room.y, room.z) == (4.0, 6.0, 3.0)
        assert room.is_polygon is False
        # standard zones and surfaces follow the room
        room.add_standard_zones()
        zone = room.calc_zones["SkinLimits"]
        assert (zone.x1, zone.x2, zone.y1, zone.y2) == (2.0, 6.0, 12.0, 18.0)
        assert room.surfaces["floor"].plane.geometry.x1 == 2.0
        # and the position survives a save/load round trip
        again = Room.from_dict(room.to_dict())
        assert again.dim.polygon.bounding_box == (2.0, 12.0, 6.0, 18.0)

    def test_origin_shifts_explicit_ranges(self):
        room = Room(x=(1, 5), y=(0, 6), origin=(2, 12))
        assert room.dim.polygon.bounding_box == (3.0, 12.0, 7.0, 18.0)

    def test_polygon_room_creation_from_list(self):
        """Polygon room can be created from list of vertices."""
        vertices = [(0, 0), (4, 0), (4, 2), (2, 2), (2, 4), (0, 4)]
        room = Room(polygon=vertices, z=2.7)
        assert room.is_polygon is True
        assert room.polygon is not None
        assert room.polygon.n_vertices == 6

    def test_polygon_room_creation_from_polygon2d(self):
        """Polygon room can be created from Polygon2D object."""
        poly = Polygon2D(vertices=[(0, 0), (6, 0), (6, 4), (0, 4)])
        room = Room(polygon=poly, z=2.7)
        assert room.is_polygon is True
        assert room.polygon.n_vertices == 4

    def test_polygon_room_bounding_box_dimensions(self):
        """Polygon room x/y properties return bounding box dimensions."""
        vertices = [(0, 0), (4, 0), (4, 2), (2, 2), (2, 4), (0, 4)]
        room = Room(polygon=vertices, z=2.7)
        assert room.x == 4.0
        assert room.y == 4.0
        assert room.z == 2.7

    def test_polygon_room_volume(self):
        """Polygon room volume is based on polygon area times height."""
        # L-shaped room with area = 4*2 + 2*2 = 12 sq units
        vertices = [(0, 0), (4, 0), (4, 2), (2, 2), (2, 4), (0, 4)]
        room = Room(polygon=vertices, z=2.7)
        expected_volume = 12.0 * 2.7
        assert np.isclose(room.volume, expected_volume)

    def test_polygon_room_surfaces(self):
        """Polygon room has numbered wall surfaces."""
        vertices = [(0, 0), (4, 0), (4, 2), (2, 2), (2, 4), (0, 4)]
        room = Room(polygon=vertices, z=2.7)
        assert "floor" in room.surfaces
        assert "ceiling" in room.surfaces
        assert "wall_0" in room.surfaces
        assert "wall_5" in room.surfaces
        assert len(room.surfaces) == 8  # floor + ceiling + 6 walls

    def test_polygon_room_set_wall_reflectance(self):
        """Wall reflectance can be set by wall ID for polygon rooms."""
        vertices = [(0, 0), (4, 0), (4, 2), (2, 2), (2, 4), (0, 4)]
        room = Room(polygon=vertices, z=2.7)
        room.set_reflectance(0.5, wall_id="wall_0")
        assert room.surfaces["wall_0"].R == 0.5
        assert room.surfaces["wall_1"].R == 0.0  # Other walls unchanged

    def test_polygon_room_serialization(self):
        """Polygon room survives to_dict/from_dict round trip."""
        vertices = [(0, 0), (4, 0), (4, 2), (2, 2), (2, 4), (0, 4)]
        room = Room(polygon=vertices, z=2.7, units="meters")
        data = room.to_dict()
        loaded_room = Room.from_dict(data)
        assert loaded_room.is_polygon is True
        assert loaded_room.polygon.n_vertices == 6
        assert loaded_room.z == 2.7
        assert np.isclose(loaded_room.volume, room.volume)

    def test_rectangular_room_is_not_polygon(self):
        """Rectangular room created with x/y/z is not polygon."""
        room = Room(x=6, y=4, z=2.7)
        assert room.is_polygon is False
        assert room.polygon is None

    def test_polygon_room_repr(self):
        """Polygon room has informative repr."""
        vertices = [(0, 0), (4, 0), (4, 2), (2, 2), (2, 4), (0, 4)]
        room = Room(polygon=vertices, z=2.7)
        repr_str = repr(room)
        assert "polygon=" in repr_str
        assert "6 vertices" in repr_str

    def test_polygon_room_standard_zones_no_boundary_warnings(self):
        """Polygon rooms should not produce false boundary warnings."""
        import warnings
        l_shape = Polygon2D(vertices=[
            (0, 0), (4, 0), (4, 2), (2, 2), (2, 4), (0, 4)
        ])
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            room = Room(polygon=l_shape, z=2.7)
            room.add_standard_zones()


class TestEstimateCalculationTime:
    """Tests for Room.estimate_calculation_time()."""

    def test_no_lamps_returns_zero(self, basic_room):
        """Room with no lamps should estimate zero time."""
        basic_room.add_standard_zones()
        assert basic_room.estimate_calculation_time() == 0.0

    def test_with_lamps_and_zones_returns_positive(self, room_with_zones):
        """Room with lamps and zones should return a positive estimate."""
        estimate = room_with_zones.estimate_calculation_time()
        assert isinstance(estimate, float)
        assert estimate > 0.0

    def test_reflectance_disabled_smaller_estimate(self):
        """Disabling reflectance should produce a smaller estimate."""
        lamp = Lamp.from_keyword("aerolamp").move(3, 2, 2.7).aim(3, 2, 0)

        room_refl = Room(x=6, y=4, z=2.7, units="meters")
        room_refl.add_lamp(lamp)
        room_refl.set_reflectance(0.1)
        room_refl.add_standard_zones()

        room_no_refl = Room(x=6, y=4, z=2.7, units="meters", enable_reflectance=False)
        room_no_refl.add_lamp(lamp)
        room_no_refl.add_standard_zones()

        assert room_no_refl.estimate_calculation_time() < room_refl.estimate_calculation_time()

    def test_after_calculate_estimate_drops(self, room_with_zones):
        """After calculate(), incidence is cached so estimate should drop."""
        room_with_zones.set_reflectance(0.1)
        estimate_before = room_with_zones.estimate_calculation_time()
        room_with_zones.calculate()
        estimate_after = room_with_zones.estimate_calculation_time()
        assert estimate_after < estimate_before

    def test_scales_with_lamp_count(self):
        """Estimate should increase with more lamps."""
        lamp1 = Lamp.from_keyword("aerolamp").move(2, 2, 2.7).aim(2, 2, 0)
        lamp2 = Lamp.from_keyword("aerolamp").move(4, 2, 2.7).aim(4, 2, 0)

        room_one = Room(x=6, y=4, z=2.7, units="meters")
        room_one.add_lamp(lamp1)
        room_one.add_standard_zones()

        room_two = Room(x=6, y=4, z=2.7, units="meters")
        room_two.add_lamp(lamp1)
        room_two.add_lamp(lamp2)
        room_two.add_standard_zones()

        est_one = room_one.estimate_calculation_time()
        est_two = room_two.estimate_calculation_time()
        assert est_two > est_one


class TestPolygonRoomMutation:
    """Changing a room's floor plan after creation."""

    L_SHAPE = [(0, 0), (6, 0), (6, 2), (3, 2), (3, 4), (0, 4)]
    PENTAGON = [(0, 0), (6, 0), (6, 3), (3, 5), (0, 3)]

    def test_rectangle_to_polygon(self):
        room = Room(x=6, y=4, z=2.7)
        room.set_dimensions(polygon=self.L_SHAPE)
        assert room.is_polygon is True
        assert room.polygon.n_vertices == 6
        assert np.isclose(room.volume, (6 * 2 + 3 * 2) * 2.7)
        assert list(room.surfaces.keys()) == [
            "floor", "ceiling", "wall_0", "wall_1", "wall_2", "wall_3", "wall_4", "wall_5"
        ]

    def test_set_polygon_alias_with_height(self):
        room = Room(x=6, y=4, z=2.7)
        room.set_polygon(self.PENTAGON, z=3.5)
        assert room.polygon.n_vertices == 5
        assert room.z == 3.5

    def test_polygon_to_rectangle_via_xy(self):
        room = Room(polygon=self.L_SHAPE, z=2.7)
        room.set_dimensions(x=8)
        assert room.is_polygon is False
        assert room.polygon is None
        assert (room.x, room.y) == (8.0, 4.0)  # y keeps the bounding-box extent
        assert list(room.surfaces.keys()) == ["floor", "ceiling", "south", "east", "north", "west"]

    def test_polygon_and_xy_together_rejected(self):
        room = Room(x=6, y=4, z=2.7)
        with pytest.raises(ValueError):
            room.set_dimensions(x=3, polygon=self.L_SHAPE)

    def test_reflectance_carried_over_by_edge_index(self):
        room = Room(x=6, y=4, z=2.7)
        room.set_reflectance(0.3, wall_id="south")
        room.set_reflectance(0.5, wall_id="east")
        room.set_reflectance(0.1, wall_id="floor")
        room.set_dimensions(polygon=self.L_SHAPE)
        assert room.surfaces["wall_0"].R == 0.3
        assert room.surfaces["wall_1"].R == 0.5
        assert room.surfaces["floor"].R == 0.1
        room.set_dimensions(x=6, y=4)
        assert room.surfaces["south"].R == 0.3
        assert room.surfaces["east"].R == 0.5

    def test_stale_wall_surfaces_removed(self):
        room = Room(polygon=self.L_SHAPE, z=2.7)
        room.set_dimensions(polygon=self.PENTAGON)
        assert "wall_5" not in room.surfaces
        assert len(room.surfaces) == 7
        room.set_dimensions(x=6, y=5)
        assert not any(k.startswith("wall_") for k in room.surfaces)

    def test_standard_zones_follow_polygon(self):
        room = Room(x=6, y=4, z=2.7).add_standard_zones()
        rect_points = room.calc_zones["EyeLimits"].num_points
        room.set_dimensions(polygon=self.L_SHAPE)
        eye = room.calc_zones["EyeLimits"]
        wrf = room.calc_zones["WholeRoomFluence"]
        assert eye.geometry.polygon.n_vertices == 6
        assert wrf.geometry.polygon.n_vertices == 6
        # Masked grid has fewer points than the full bounding-box grid
        assert eye.num_points[0] < rect_points[0] * rect_points[1]
        assert np.isclose(eye.geometry.origin[2], 1.8)
        assert np.isclose(wrf.geometry.depth, 2.7)
        # Every point lies inside the polygon
        xy = eye.coords[:, :2]
        assert room.dim.polygon.contains_points(xy).all()

    def test_standard_zones_follow_polygon_height(self):
        room = Room(polygon=self.L_SHAPE, z=2.7).add_standard_zones()
        room.set_dimensions(z=3.5)
        assert np.isclose(room.calc_zones["WholeRoomFluence"].geometry.depth, 3.5)

    def test_units_conversion_scales_vertices(self):
        room = Room(polygon=self.L_SHAPE, z=2.7)
        room.set_units("feet")
        x_max = max(v[0] for v in room.polygon.vertices)
        assert np.isclose(x_max, 6 / 0.3048)

    def test_polygon_roundtrip_after_mutation(self):
        room = Room(x=6, y=4, z=2.7)
        room.set_dimensions(polygon=self.L_SHAPE)
        loaded = Room.from_dict(room.to_dict())
        assert loaded.is_polygon is True
        assert loaded.polygon.vertices == room.polygon.vertices


class TestStandardZonesFollowRoom:
    """Standard zones always span the floor plan, at the standard's height."""

    L_SHAPE = [(0, 0), (6, 0), (6, 2), (3, 2), (3, 4), (0, 4)]

    def assert_fitted(self, room, height_m=1.8):
        eye = room.calc_zones["EyeLimits"]
        wrf = room.calc_zones["WholeRoomFluence"]
        n = room.dim.polygon.n_vertices
        assert eye.geometry.polygon.n_vertices == n
        assert wrf.geometry.polygon.n_vertices == n
        poly = room.dim.polygon
        assert poly.contains_points(eye.coords[:, :2], include_boundary=True).all()
        assert poly.contains_points(wrf.coords[:, :2], include_boundary=True).all()
        assert eye.height == pytest.approx(convert_length("meters", room.units, height_m))
        assert wrf.geometry.depth == pytest.approx(room.z)

    @pytest.mark.parametrize("units", ["meters", "feet"])
    def test_load_refits_stale_zones(self, units):
        # a file whose standard zones span the bounding box rather than the
        # outline, at a hand-rounded height
        room = Room(polygon=self.L_SHAPE, z=2.7).add_standard_zones()
        stale = Room(x=6, y=4, z=2.7).add_standard_zones()
        room.set_units(units)
        stale.set_units(units)
        # (as an older version saved it: the zone is locked now)
        stale.calc_zones["EyeLimits"]._geometry = (
            stale.calc_zones["EyeLimits"].geometry.update_legacy(height=1.75)
        )
        stale.calc_zones["EyeLimits"].set_num_points(20, 30)
        data = room.to_dict()
        for zone_id in STANDARD_ZONE_IDS:
            data["calc_zones"][zone_id] = stale.calc_zones[zone_id].to_dict()

        loaded = Room.from_dict(data)
        self.assert_fitted(loaded)
        # the file's resolution is kept
        assert tuple(loaded.calc_zones["EyeLimits"].geometry.num_points_init) == (20, 30)

    def test_registry_add_refits(self):
        room = Room(polygon=self.L_SHAPE, z=2.7)
        stale = Room(x=6, y=4, z=2.7).add_standard_zones()
        for zone in stale.calc_zones.values():
            room.calc_zones.add(zone.copy())
        assert set(room.calc_zones) == set(STANDARD_ZONE_IDS)
        self.assert_fitted(room)

    def test_units_round_trip(self):
        room = Room(polygon=self.L_SHAPE, z=2.7).add_standard_zones()
        for units in ("feet", "inches", "centimeters", "meters"):
            room.set_units(units)
            self.assert_fitted(room)
        assert room.calc_zones["EyeLimits"].height == pytest.approx(1.8)

    def test_units_change_keeps_results(self):
        room = Room(x=6, y=4, z=2.7).add_standard_zones()
        room.place_lamp("ushio_b1")
        room.calculate()
        before = room.calc_zones["WholeRoomFluence"].get_values().copy()
        room.set_units("feet")
        # the zones still match the room, so their results stand
        np.testing.assert_array_equal(room.calc_zones["WholeRoomFluence"].get_values(), before)

    def test_standard_change_keeps_resolution(self):
        room = Room(polygon=self.L_SHAPE, z=2.7).add_standard_zones()
        room.calc_zones["EyeLimits"].set_num_points(20, 30)
        room.calc_zones["EyeLimits"].set_dose_time(hours=4)
        room.set_standard("ul8802")
        eye = room.calc_zones["EyeLimits"]
        assert tuple(eye.geometry.num_points_init) == (20, 30)
        assert eye.hours == pytest.approx(4)
        self.assert_fitted(room, height_m=1.9)

    def test_dimension_change_refits(self):
        room = Room(x=6, y=4, z=2.7).add_standard_zones()
        room.set_dimensions(polygon=self.L_SHAPE, z=3.0)
        self.assert_fitted(room)

    def test_extents_and_height_are_fixed(self):
        room = Room(x=6, y=4, z=2.7).add_standard_zones()
        with pytest.raises(ValueError):
            room.calc_zones["EyeLimits"].set_dimensions(x1=1, x2=2)
        with pytest.raises(ValueError):
            room.calc_zones["EyeLimits"].set_height(1.0)
        with pytest.raises(ValueError):
            room.calc_zones["WholeRoomFluence"].set_dimensions(z2=1.0)
        # resolution is still the user's
        room.calc_zones["EyeLimits"].set_num_points(10, 10)
        assert tuple(room.calc_zones["EyeLimits"].num_points) == (10, 10)

    def test_copy_is_a_custom_zone(self):
        room = Room(x=6, y=4, z=2.7).add_standard_zones()
        key = room.calc_zones.add(room.calc_zones["EyeLimits"].copy())
        assert key != "EyeLimits"
        room.calc_zones[key].set_height(1.0)
        room.set_dimensions(x=8)
        assert room.calc_zones[key].height == pytest.approx(1.0)
        assert room.calc_zones[key].geometry.x2 == pytest.approx(6)


class TestFloorPlanValidation:
    def test_coincident_consecutive_vertices_rejected(self):
        with pytest.raises(ValueError, match="coincide"):
            Room(polygon=[(0, 0), (1, 0), (1, 0), (0, 1)])

    def test_collinear_zero_area_rejected(self):
        with pytest.raises(ValueError, match="non-zero area"):
            Room(polygon=[(0, 0), (1, 1), (2, 2)])

    def test_set_polygon_rejects_degenerate(self):
        room = Room(x=6, y=4, z=2.7)
        with pytest.raises(ValueError, match="coincide"):
            room.set_polygon([(0, 0), (1, 0), (1, 0), (0, 1)])

    def test_self_intersection_rejected(self):
        with pytest.raises(ValueError, match="self-intersect"):
            Polygon2D(vertices=[(0, 0), (2, 2), (2, 0), (0, 2)])

    def test_zero_span_grid_polygons_still_allowed(self):
        # Point-like calc grids rely on zero-area rectangles
        assert Polygon2D.rectangle(0.0, 0.0).area == 0

    def test_non_finite_rejected(self):
        with pytest.raises(ValueError, match="finite"):
            Polygon2D(vertices=[(0, 0), (float("nan"), 0), (1, 1)])

    def test_wrong_arity_rejected(self):
        with pytest.raises(ValueError, match="pairs"):
            Polygon2D(vertices=[(0, 0, 0), (1, 0, 0), (1, 1, 0)])
