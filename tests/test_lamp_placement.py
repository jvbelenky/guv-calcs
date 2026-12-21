"""Tests for lamp placement algorithms in lamp_helpers.py"""

import pytest
import numpy as np
from guv_calcs import Lamp, Room
from guv_calcs.geometry import Polygon2D
from guv_calcs.lamp.lamp_placement import (
    # Geometry utilities
    _point_to_segment_distance,
    _ray_polygon_intersection,
    _distance_to_polygon_boundary,
    _visible_centroid,
    # Corner placement
    get_corners,
    _rank_corners_by_visibility,
    new_lamp_position_corner,
    # Edge placement
    get_edge_centers,
    new_lamp_position_edge,
    _calculate_edge_perpendicular_aim,
    # Visibility/aiming
    farthest_visible_point,
    _calculate_cone_coverage,
    # Tilt utilities
    calculate_tilt,
    clamp_aim_to_max_tilt,
    apply_tilt,
    # Existing downlight functions
    new_lamp_position,
    new_lamp_position_downlight,
    # Batch / mass operations
    LampPlacer,
    AimResult,
    set_height,
    _MODE_ORDER,
)


class TestGeometryUtilities:
    def test_point_to_segment_distance_on_segment(self):
        """Point on segment should have distance 0"""
        dist = _point_to_segment_distance(0.5, 0.0, 0.0, 0.0, 1.0, 0.0)
        assert dist == pytest.approx(0.0, abs=1e-10)

    def test_point_to_segment_distance_perpendicular(self):
        """Point perpendicular to segment midpoint"""
        dist = _point_to_segment_distance(0.5, 1.0, 0.0, 0.0, 1.0, 0.0)
        assert dist == pytest.approx(1.0)

    def test_point_to_segment_distance_past_endpoint(self):
        """Point past segment endpoint"""
        dist = _point_to_segment_distance(2.0, 0.0, 0.0, 0.0, 1.0, 0.0)
        assert dist == pytest.approx(1.0)

    def test_ray_polygon_intersection_simple(self):
        """Ray from center to edge"""
        rect = Polygon2D.rectangle(4.0, 4.0)
        # Ray from center pointing right
        intersection = _ray_polygon_intersection((2.0, 2.0), (1.0, 0.0), rect)
        assert intersection is not None
        assert intersection[0] == pytest.approx(4.0)
        assert intersection[1] == pytest.approx(2.0)

    def test_ray_polygon_intersection_diagonal(self):
        """Ray at 45 degrees"""
        rect = Polygon2D.rectangle(4.0, 4.0)
        intersection = _ray_polygon_intersection((2.0, 2.0), (1.0, 1.0), rect)
        assert intersection is not None
        # Should hit corner or near it
        assert intersection[0] == pytest.approx(4.0)
        assert intersection[1] == pytest.approx(4.0)

    def test_distance_to_polygon_boundary(self):
        """Point inside rectangle"""
        rect = Polygon2D.rectangle(4.0, 4.0)
        dist = _distance_to_polygon_boundary(np.array([2.0, 2.0]), rect)
        assert dist == pytest.approx(2.0)  # Equidistant from all sides


class TestCornerPlacement:
    def test_get_corners_rectangle(self):
        """Rectangle has 4 corners"""
        rect = Polygon2D.rectangle(4.0, 3.0)
        corners = get_corners(rect)
        assert len(corners) == 4
        assert (0.0, 0.0) in corners
        assert (4.0, 0.0) in corners
        assert (4.0, 3.0) in corners
        assert (0.0, 3.0) in corners

    def test_get_corners_triangle(self):
        """Triangle has 3 corners"""
        tri = Polygon2D(vertices=((0.0, 0.0), (4.0, 0.0), (2.0, 3.0)))
        corners = get_corners(tri)
        assert len(corners) == 3

    def test_get_corners_l_shape(self):
        """L-shaped polygon has 5 convex corners (excludes 1 reflex vertex)"""
        l_shape = Polygon2D(vertices=(
            (0.0, 0.0), (4.0, 0.0), (4.0, 2.0),
            (2.0, 2.0), (2.0, 4.0), (0.0, 4.0)
        ))
        corners = get_corners(l_shape)
        # L-shape has 6 vertices but 1 is reflex at (2,2) - the inner corner
        assert len(corners) == 5
        # Reflex vertex at (2,2) should be excluded
        assert (2.0, 2.0) not in corners

    def test_rank_corners_by_visibility_returns_all(self):
        """Should return ranking for all corners"""
        rect = Polygon2D.rectangle(4.0, 4.0)
        ranked = _rank_corners_by_visibility(rect)
        assert len(ranked) == 4
        assert set(ranked) == {0, 1, 2, 3}

    def test_new_lamp_position_corner_fills_corners_first(self):
        """Subsequent lamps should fill other corners"""
        rect = Polygon2D.rectangle(4.0, 4.0)
        positions = []

        for i in range(4):
            pos, aim = new_lamp_position_corner(i + 1, rect, positions)
            positions.append(pos)

        # All 4 lamps should be at different corners (roughly)
        # Compare each pair only once
        for i in range(len(positions)):
            for j in range(i + 1, len(positions)):
                p1, p2 = positions[i], positions[j]
                dist = np.hypot(p1[0] - p2[0], p1[1] - p2[1])
                assert dist > 1.0  # Corners are at least 3.0 apart, minus offset

    def test_new_lamp_position_corner_delegates_to_edge(self):
        """After all corners occupied, delegates to edge placement"""
        rect = Polygon2D.rectangle(4.0, 4.0)
        positions = []

        # Fill all 4 corners
        for i in range(4):
            pos, aim = new_lamp_position_corner(i + 1, rect, positions)
            positions.append(pos)

        # 5th lamp should be on edge (around midpoint)
        pos5, aim5 = new_lamp_position_corner(5, rect, positions)
        x, y = pos5
        # Should be near an edge center, not a corner
        # Edge centers for a 4x4 rect are at (2, 0), (4, 2), (2, 4), (0, 2)
        # With offset, position should be slightly inside
        is_near_bottom_edge = (1.5 < x < 2.5) and (y < 0.5)
        is_near_top_edge = (1.5 < x < 2.5) and (y > 3.5)
        is_near_left_edge = (x < 0.5) and (1.5 < y < 2.5)
        is_near_right_edge = (x > 3.5) and (1.5 < y < 2.5)
        assert is_near_bottom_edge or is_near_top_edge or is_near_left_edge or is_near_right_edge


class TestEdgePlacement:
    def test_get_edge_centers_rectangle(self):
        """Rectangle has 4 edge centers"""
        rect = Polygon2D.rectangle(4.0, 4.0)
        centers = get_edge_centers(rect)
        assert len(centers) == 4
        # Each center should have (x, y, edge_index)
        for x, y, idx in centers:
            assert 0 <= idx < 4

    def test_get_edge_centers_positions(self):
        """Edge centers are at midpoints"""
        rect = Polygon2D.rectangle(4.0, 4.0)
        centers = get_edge_centers(rect)
        xs = [c[0] for c in centers]
        ys = [c[1] for c in centers]
        # Should include midpoints
        assert any(abs(x - 2.0) < 0.01 for x in xs)  # Top or bottom edge
        assert any(abs(y - 2.0) < 0.01 for y in ys)  # Left or right edge

    def test_new_lamp_position_edge_first_lamp(self):
        """First lamp goes to edge center farthest from corners"""
        rect = Polygon2D.rectangle(4.0, 4.0)
        pos, aim = new_lamp_position_edge(1, rect)
        x, y = pos
        # Should be near an edge midpoint
        near_x_mid = 1.8 < x < 2.2
        near_y_mid = 1.8 < y < 2.2
        # Either x or y should be near midpoint
        assert near_x_mid or near_y_mid

    def test_new_lamp_position_edge_perpendicular_aim(self):
        """Edge lamps aim perpendicular to wall"""
        rect = Polygon2D.rectangle(4.0, 4.0)
        pos, aim = new_lamp_position_edge(1, rect)
        x, y = pos

        # If near bottom edge (y near 0), aim should be in y direction
        if y < 0.5:
            assert aim[1] > y  # Aiming up
        # If near top edge (y near 4), aim should be in -y direction
        elif y > 3.5:
            assert aim[1] < y  # Aiming down
        # If near left edge (x near 0), aim should be in x direction
        elif x < 0.5:
            assert aim[0] > x  # Aiming right
        # If near right edge (x near 4), aim should be in -x direction
        elif x > 3.5:
            assert aim[0] < x  # Aiming left

    def test_calculate_edge_perpendicular_aim(self):
        """Perpendicular aim hits opposite wall"""
        rect = Polygon2D.rectangle(4.0, 4.0)
        # Lamp at bottom edge center
        lamp_pos = (2.0, 0.1)
        aim = _calculate_edge_perpendicular_aim(lamp_pos, 0, rect)
        # Should aim toward top edge
        assert aim[1] > 2.0
        # x should stay roughly the same (perpendicular)
        assert abs(aim[0] - 2.0) < 0.5

    def test_edge_placement_prioritizes_long_sightlines(self):
        """Edge mode places lamps on edges with longest sightlines first"""
        # 6x4 room: short edges (left/right) have 6m sightlines, long edges have 4m
        rect = Polygon2D.rectangle(6.0, 4.0)
        positions = []

        # First two lamps should go on short edges (left/right) with 6m sightlines
        pos1, _ = new_lamp_position_edge(1, rect, positions)
        positions.append(pos1)
        pos2, _ = new_lamp_position_edge(2, rect, positions)
        positions.append(pos2)

        # Both should be on left or right edge (x near 0 or 6)
        for pos in [pos1, pos2]:
            on_short_edge = (pos[0] < 0.5 or pos[0] > 5.5)
            assert on_short_edge, f"Expected lamp on short edge, got pos={pos}"

    def test_u_shape_edge_outer_walls_face_each_other(self):
        """After top wing walls, lamps 3-4 should go on outer walls facing each other.

        Outer walls have midpoint sightline=1m (same as other remaining edges),
        but best-position sightline=4m, so they should win the tiebreak.
        """
        u_shape = Polygon2D(vertices=[
            (0, 0), (4, 0), (4, 3), (3, 3), (3, 1), (1, 1), (1, 3), (0, 3)
        ])
        positions = []
        # Lamps 1-2: top wing walls
        for _ in range(2):
            pos, _ = new_lamp_position_edge(len(positions) + 1, u_shape, positions)
            positions.append(pos)

        # Lamps 3-4 should land on the outer walls (x near 0 or 4) with long sightlines
        pos3, aim3 = new_lamp_position_edge(3, u_shape, positions)
        positions.append(pos3)
        pos4, aim4 = new_lamp_position_edge(4, u_shape, positions)

        for pos, aim in [(pos3, aim3), (pos4, aim4)]:
            on_outer_wall = pos[0] < 0.2 or pos[0] > 3.8
            assert on_outer_wall, f"Expected lamp on outer wall, got pos={pos}"
            sightline = np.hypot(aim[0] - pos[0], aim[1] - pos[1])
            assert sightline > 3.5, f"Expected sightline > 3.5m, got {sightline:.2f}m"

        # They should be on opposite walls
        assert (pos3[0] < 0.2) != (pos4[0] < 0.2), "Lamps 3-4 should be on opposite walls"


class TestVisibilityAndAiming:
    def test_farthest_visible_point_rectangle(self):
        """Farthest visible from corner is opposite corner"""
        rect = Polygon2D.rectangle(4.0, 4.0)
        # From near origin
        farthest = farthest_visible_point((0.1, 0.1), rect)
        # Should be toward opposite corner
        assert farthest[0] > 2.0
        assert farthest[1] > 2.0

    def test_farthest_visible_point_l_shape(self):
        """L-shape has limited visibility from inside corner"""
        l_shape = Polygon2D(vertices=(
            (0.0, 0.0), (4.0, 0.0), (4.0, 2.0),
            (2.0, 2.0), (2.0, 4.0), (0.0, 4.0)
        ))
        # From near the inner corner, can't see far
        farthest = farthest_visible_point((1.9, 2.1), l_shape)
        # Point should be inside polygon or on boundary
        assert l_shape.contains_point(*farthest) or _is_near_boundary(farthest, l_shape)

    def test_calculate_cone_coverage_unobstructed(self):
        """Full coverage when aiming at open space"""
        rect = Polygon2D.rectangle(10.0, 10.0)
        coverage = _calculate_cone_coverage((5.0, 0.5), (5.0, 5.0), rect, 15.0)
        assert coverage > 0.8  # Most of cone should be unobstructed

    def test_calculate_cone_coverage_near_wall(self):
        """Reduced coverage when aiming near wall"""
        rect = Polygon2D.rectangle(4.0, 4.0)
        # From center aiming at wall corner
        coverage = _calculate_cone_coverage((2.0, 2.0), (0.0, 0.0), rect, 30.0)
        # Some rays will hit walls before reaching corner
        assert 0.0 < coverage < 1.0


class TestTiltUtilities:
    def test_calculate_tilt_straight_down(self):
        """Zero tilt when aiming directly below"""
        tilt = calculate_tilt(3.0, (2.0, 2.0), (2.0, 2.0))
        assert tilt == pytest.approx(0.0)

    def test_calculate_tilt_45_degrees(self):
        """45 degree tilt when h_dist == lamp_z"""
        tilt = calculate_tilt(3.0, (0.0, 0.0), (3.0, 0.0))
        assert tilt == pytest.approx(45.0)

    def test_calculate_tilt_horizontal(self):
        """90 degrees when lamp_z is 0"""
        tilt = calculate_tilt(0.0, (0.0, 0.0), (1.0, 0.0))
        assert tilt == pytest.approx(90.0)

    def test_clamp_aim_to_max_tilt_no_change(self):
        """No change when within max_tilt"""
        rect = Polygon2D.rectangle(4.0, 4.0)
        lamp_pos = (2.0, 0.5, 3.0)
        aim = (2.0, 2.0)  # About 27 degree tilt
        result = clamp_aim_to_max_tilt(lamp_pos, aim, 45.0, rect)
        assert result[0] == pytest.approx(aim[0])
        assert result[1] == pytest.approx(aim[1])

    def test_clamp_aim_to_max_tilt_clamped(self):
        """Aim is adjusted when exceeding max_tilt"""
        rect = Polygon2D.rectangle(10.0, 10.0)
        lamp_pos = (5.0, 0.5, 3.0)
        aim = (5.0, 9.0)  # Large tilt
        result = clamp_aim_to_max_tilt(lamp_pos, aim, 30.0, rect)
        # New aim should be closer
        new_dist = np.hypot(result[0] - 5.0, result[1] - 0.5)
        old_dist = np.hypot(aim[0] - 5.0, aim[1] - 0.5)
        assert new_dist < old_dist

    def test_apply_tilt_forces_angle(self):
        """apply_tilt forces exact tilt angle"""
        rect = Polygon2D.rectangle(10.0, 10.0)
        lamp_pos = (5.0, 0.5, 3.0)
        aim = (5.0, 5.0)  # Some initial aim

        result = apply_tilt(lamp_pos, aim, rect, 45.0)
        actual_tilt = calculate_tilt(3.0, (5.0, 0.5), result)
        assert actual_tilt == pytest.approx(45.0, abs=1.0)

    def test_apply_tilt_maintains_direction(self):
        """apply_tilt keeps same direction"""
        rect = Polygon2D.rectangle(10.0, 10.0)
        lamp_pos = (5.0, 0.5, 3.0)
        aim = (7.0, 3.0)  # Diagonal aim

        result = apply_tilt(lamp_pos, aim, rect, 30.0)
        # Direction should be same
        orig_angle = np.arctan2(aim[1] - 0.5, aim[0] - 5.0)
        new_angle = np.arctan2(result[1] - 0.5, result[0] - 5.0)
        assert orig_angle == pytest.approx(new_angle, abs=0.1)


class TestConcavePolygons:
    def test_u_shape_corner_placement_inside(self):
        """Corner placement in U-shape keeps lamps inside polygon"""
        u_shape = Polygon2D(vertices=[
            (0, 0), (4, 0), (4, 3), (3, 3), (3, 1), (1, 1), (1, 3), (0, 3)
        ])
        corners = get_corners(u_shape)
        positions = []

        for i in range(len(corners)):
            pos, aim = new_lamp_position_corner(i + 1, u_shape, positions)
            positions.append(pos)
            # All positions must be inside the polygon
            assert u_shape.contains_point(*pos), f"Lamp {i+1} at {pos} is outside polygon"

    def test_u_shape_excludes_reflex_vertices(self):
        """U-shape should exclude reflex vertices from corners"""
        u_shape = Polygon2D(vertices=[
            (0, 0), (4, 0), (4, 3), (3, 3), (3, 1), (1, 1), (1, 3), (0, 3)
        ])
        corners = get_corners(u_shape)
        # U-shape has 8 vertices but 2 are reflex (at bottom of interior)
        assert len(corners) == 6


class TestDownlightPlacement:
    def test_new_lamp_position_first_in_center(self):
        """First lamp should be in center"""
        x, y = new_lamp_position(1, 4.0, 4.0)
        assert x == pytest.approx(2.0, abs=0.1)
        assert y == pytest.approx(2.0, abs=0.1)

    def test_downlight_first_in_center(self):
        """First downlight in polygon should be near centroid"""
        rect = Polygon2D.rectangle(4.0, 4.0)
        x, y = new_lamp_position_downlight(rect)
        cx, cy = rect.centroid
        assert x == pytest.approx(cx, abs=0.5)
        assert y == pytest.approx(cy, abs=0.5)

    def test_downlight_avoids_existing(self):
        """New downlight should be placed far from existing lamps"""
        rect = Polygon2D.rectangle(4.0, 4.0)
        existing = [(1.0, 1.0)]
        x, y = new_lamp_position_downlight(rect, existing)
        # Should be far from (1, 1) — in the opposite region
        dist = ((x - 1.0) ** 2 + (y - 1.0) ** 2) ** 0.5
        assert dist > 1.5

    def test_downlight_l_shape(self):
        """L-shape placement covers different areas"""
        l_shape = Polygon2D(vertices=(
            (0.0, 0.0), (4.0, 0.0), (4.0, 2.0),
            (2.0, 2.0), (2.0, 4.0), (0.0, 4.0)
        ))
        positions = []
        for _ in range(3):
            pos = new_lamp_position_downlight(l_shape, positions)
            positions.append(pos)
        xs = [p[0] for p in positions]
        ys = [p[1] for p in positions]
        assert max(xs) - min(xs) > 1.0 or max(ys) - min(ys) > 1.0


class TestIntegration:
    def test_corner_then_edge_coverage(self):
        """Corner + edge modes together cover room well"""
        rect = Polygon2D.rectangle(6.0, 6.0)

        # Place 4 corner lamps
        corner_positions = []
        for i in range(4):
            pos, _ = new_lamp_position_corner(i + 1, rect, corner_positions)
            corner_positions.append(pos)

        # Place 4 edge lamps
        edge_positions = []
        for i in range(4):
            pos, _ = new_lamp_position_edge(i + 1, rect, edge_positions)
            edge_positions.append(pos)

        # All positions should be inside or near boundary
        for pos in corner_positions + edge_positions:
            assert rect.contains_point(*pos) or _is_near_boundary(pos, rect, tolerance=0.2)

    def test_mixed_room_shapes(self):
        """Algorithms work on different polygon shapes"""
        shapes = [
            Polygon2D.rectangle(4.0, 4.0),  # Rectangle
            Polygon2D(vertices=((0.0, 0.0), (4.0, 0.0), (2.0, 3.0))),  # Triangle
            Polygon2D(vertices=(  # L-shape
                (0.0, 0.0), (4.0, 0.0), (4.0, 2.0),
                (2.0, 2.0), (2.0, 4.0), (0.0, 4.0)
            )),
            Polygon2D(vertices=(  # Pentagon
                (2.0, 0.0), (4.0, 1.5), (3.2, 4.0), (0.8, 4.0), (0.0, 1.5)
            )),
        ]

        for shape in shapes:
            # Should not raise
            pos, aim = new_lamp_position_corner(1, shape)
            assert shape.contains_point(*pos) or _is_near_boundary(pos, shape)

            pos, aim = new_lamp_position_edge(1, shape)
            assert shape.contains_point(*pos) or _is_near_boundary(pos, shape)


def _is_near_boundary(point, polygon, tolerance=0.1):
    """Check if point is near polygon boundary."""
    from guv_calcs.lamp.lamp_placement import _distance_to_polygon_boundary
    dist = _distance_to_polygon_boundary(np.array(point), polygon)
    return dist < tolerance


class TestLampPlacerAPI:
    """Tests for the new LampPlacer factory methods and place_lamp functionality."""

    def test_for_room_with_xy(self):
        """for_room creates placer from x/y dimensions."""
        from guv_calcs.lamp.lamp_placement import LampPlacer
        placer = LampPlacer.for_room(x=4, y=3, z=2.5)
        assert placer.polygon is not None
        assert placer.z == 2.5
        assert placer.polygon.x == 4
        assert placer.polygon.y == 3

    def test_for_room_with_polygon(self):
        """for_room creates placer from polygon."""
        from guv_calcs.lamp.lamp_placement import LampPlacer
        poly = Polygon2D.rectangle(5, 4)
        placer = LampPlacer.for_room(polygon=poly, z=3.0)
        assert placer.polygon is poly
        assert placer.z == 3.0

    def test_for_room_requires_dimensions(self):
        """for_room raises error without x/y or polygon."""
        from guv_calcs.lamp.lamp_placement import LampPlacer
        with pytest.raises(ValueError, match="Must provide either"):
            LampPlacer.for_room(z=3.0)

    def test_for_dims_rectangular(self):
        """for_dims works with rectangular RoomDimensions."""
        from guv_calcs.lamp.lamp_placement import LampPlacer
        from guv_calcs.geometry import RoomDimensions
        dims = RoomDimensions(polygon=Polygon2D.rectangle(6, 4), z=2.7)
        placer = LampPlacer.for_dims(dims)
        assert placer.polygon.x == 6
        assert placer.polygon.y == 4
        assert placer.z == 2.7

    def test_for_dims_polygon(self):
        """for_dims works with polygon RoomDimensions."""
        from guv_calcs.lamp.lamp_placement import LampPlacer
        from guv_calcs.geometry import RoomDimensions
        poly = Polygon2D.rectangle(5, 5)
        dims = RoomDimensions(polygon=poly, z=3.0)
        placer = LampPlacer.for_dims(dims)
        assert placer.polygon is poly
        assert placer.z == 3.0

    def test_for_dims_with_existing(self):
        """for_dims tracks existing positions."""
        from guv_calcs.lamp.lamp_placement import LampPlacer
        from guv_calcs.geometry import RoomDimensions
        dims = RoomDimensions(polygon=Polygon2D.rectangle(6, 4), z=2.7)
        existing = [(1.0, 1.0), (5.0, 3.0)]
        placer = LampPlacer.for_dims(dims, existing=existing)
        assert len(placer._existing) == 2

    def test_place_handlers_return_result(self):
        """Placement handlers return PlacementResult with position and aim."""
        from guv_calcs.lamp.lamp_placement import LampPlacer
        placer = LampPlacer.for_room(x=4, y=4, z=3)
        result = placer._place_corner(1)
        assert hasattr(result, "position")
        assert hasattr(result, "aim")
        assert len(result.position) == 2
        assert len(result.aim) == 2

    def test_place_handlers_all_modes(self):
        """All placement handlers work correctly."""
        from guv_calcs.lamp.lamp_placement import LampPlacer
        placer = LampPlacer.for_room(x=4, y=4, z=3)
        handlers = [
            placer._place_downlight,
            placer._place_corner,
            placer._place_edge,
            placer._place_edge,  # horizontal uses edge handler
        ]
        for handler in handlers:
            result = handler(1)
            assert result.position is not None
            assert result.aim is not None


class TestFixtureAwarePlacement:
    """Tests for fixture-aware lamp placement offsets."""

    def test_ceiling_offset_from_housing_height(self):
        """Lamp with housing_height should be placed at least that far below ceiling."""
        from guv_calcs import Lamp
        from guv_calcs.lamp.lamp_placement import LampPlacer

        # Create lamp with known housing dimensions
        lamp = Lamp.from_keyword(
            "aerolamp",
            housing_width=0.2,
            housing_length=0.2,
            housing_height=0.1,
        )
        placer = LampPlacer.for_room(x=5, y=5, z=3)
        placer.place_lamp(lamp, mode="downlight")

        # Lamp z should be ceiling - (housing_height + margin)
        # With housing_height=0.1, offset = 0.1 + 0.02 = 0.12
        expected_max_z = 3 - 0.12
        assert lamp.z <= expected_max_z + 0.001

    def test_wall_clearance_from_fixture_width(self):
        """Lamp with fixture dimensions should have bbox inside room after placement."""
        from guv_calcs import Lamp
        from guv_calcs.lamp.lamp_placement import LampPlacer

        lamp = Lamp.from_keyword(
            "aerolamp",
            housing_width=0.3,
            housing_length=0.2,
            housing_height=0.1,
        )
        placer = LampPlacer.for_room(x=5, y=5, z=3)
        placer.place_lamp(lamp, mode="corner")

        # All bounding box corners must be inside the room polygon
        bbox_corners = lamp.geometry.get_bounding_box_corners()
        for corner in bbox_corners:
            assert placer.polygon.contains_point_inclusive(corner[0], corner[1]), (
                f"bbox corner ({corner[0]:.4f}, {corner[1]:.4f}) outside polygon"
            )

    def test_default_clearance_no_fixture(self):
        """Lamp without fixture dimensions uses default clearances."""
        from guv_calcs import Lamp
        from guv_calcs.lamp.lamp_placement import LampPlacer

        # Create lamp directly (not from keyword) without housing dimensions
        lamp = Lamp(lamp_id="test", filedata=None)
        # Ensure no housing dimensions
        assert lamp.fixture.housing_height == 0.0 or not lamp.fixture.has_dimensions

        placer = LampPlacer.for_room(x=5, y=5, z=3)
        placer.place_lamp(lamp, mode="downlight")

        # Default offset is 0.1 when no fixture dimensions
        expected_z = 3 - 0.1
        assert lamp.z == pytest.approx(expected_z, abs=0.01)

    def test_explicit_offset_overrides_fixture(self):
        """Explicit offset parameter should override fixture-derived value."""
        from guv_calcs import Lamp
        from guv_calcs.lamp.lamp_placement import LampPlacer

        lamp = Lamp.from_keyword(
            "aerolamp",
            housing_height=0.1,  # Would give offset=0.12
        )
        placer = LampPlacer.for_room(x=5, y=5, z=3)
        placer.place_lamp(lamp, mode="downlight", offset=0.2)

        # Explicit offset=0.2 should be used
        expected_z = 3 - 0.2
        assert lamp.z == pytest.approx(expected_z, abs=0.001)

    def test_explicit_wall_clearance_overrides(self):
        """Explicit wall_clearance parameter should override fixture-derived value."""
        from guv_calcs import Lamp
        from guv_calcs.lamp.lamp_placement import LampPlacer

        lamp = Lamp.from_keyword(
            "aerolamp",
            housing_width=0.3,
            housing_length=0.2,
        )
        placer = LampPlacer.for_room(x=5, y=5, z=3)
        placer.place_lamp(lamp, mode="corner", wall_clearance=0.4)

        # With explicit wall_clearance=0.4, position should be at least 0.4 from corner
        x, y = lamp.x, lamp.y
        corners = [(0, 0), (5, 0), (5, 5), (0, 5)]
        min_dist = min(np.hypot(x - cx, y - cy) for cx, cy in corners)
        assert min_dist >= 0.39

    def test_downlight_ceiling_offset(self):
        """Downlight mode should also use fixture housing_height for ceiling offset."""
        from guv_calcs import Lamp
        from guv_calcs.lamp.lamp_placement import LampPlacer

        lamp = Lamp.from_keyword(
            "aerolamp",
            housing_height=0.15,
        )
        placer = LampPlacer.for_room(x=5, y=5, z=3)
        placer.place_lamp(lamp, mode="downlight")

        # With housing_height=0.15, offset = 0.15 + 0.02 = 0.17
        expected_max_z = 3 - 0.17
        assert lamp.z <= expected_max_z + 0.001

    def test_edge_wall_clearance(self):
        """Edge placement should have bbox inside room after placement."""
        from guv_calcs import Lamp
        from guv_calcs.lamp.lamp_placement import LampPlacer

        lamp = Lamp.from_keyword(
            "aerolamp",
            housing_width=0.2,
            housing_length=0.2,
            housing_height=0.1,
        )
        placer = LampPlacer.for_room(x=5, y=5, z=3)
        placer.place_lamp(lamp, mode="edge")

        # All bounding box corners must be inside the room polygon
        bbox_corners = lamp.geometry.get_bounding_box_corners()
        for corner in bbox_corners:
            assert placer.polygon.contains_point_inclusive(corner[0], corner[1]), (
                f"bbox corner ({corner[0]:.4f}, {corner[1]:.4f}) outside polygon"
            )

    def test_asymmetric_fixture(self):
        """Asymmetric fixture should have bbox inside room after placement."""
        from guv_calcs import Lamp
        from guv_calcs.lamp.lamp_placement import LampPlacer

        lamp = Lamp.from_keyword(
            "aerolamp",
            housing_width=0.4,
            housing_length=0.2,
            housing_height=0.1,
        )
        placer = LampPlacer.for_room(x=5, y=5, z=3)
        placer.place_lamp(lamp, mode="corner")

        # All bounding box corners must be inside the room polygon
        bbox_corners = lamp.geometry.get_bounding_box_corners()
        for corner in bbox_corners:
            assert placer.polygon.contains_point_inclusive(corner[0], corner[1]), (
                f"bbox corner ({corner[0]:.4f}, {corner[1]:.4f}) outside polygon"
            )


def _assert_bbox_inside(lamp, placer):
    """Assert all bbox corners are inside polygon and z bounds."""
    corners = lamp.geometry.get_bounding_box_corners()
    for c in corners:
        assert placer.polygon.contains_point_inclusive(c[0], c[1]), (
            f"bbox corner ({c[0]:.4f}, {c[1]:.4f}) outside polygon"
        )
        assert c[2] <= placer.z + 1e-3, f"bbox corner z={c[2]:.4f} above ceiling z={placer.z}"
        assert c[2] >= -1e-3, f"bbox corner z={c[2]:.4f} below floor"


class TestFixtureAngle:
    """Tests for explicit fixture angle in lamp placement."""

    def test_config_angle_0_applied_nukit(self):
        """Lamp with config angle=0 keeps angle=0 after placement."""
        from guv_calcs import Lamp
        from guv_calcs.lamp.lamp_placement import LampPlacer

        lamp = Lamp.from_keyword("nukit_torch")  # config angle=0
        placer = LampPlacer.for_room(x=5, y=5, z=3)
        placer.place_lamp(lamp)
        assert lamp.angle == 0

    def test_config_angle_90_applied_aerolamp(self):
        """Lamp with config angle=90 gets rotated after placement."""
        from guv_calcs import Lamp
        from guv_calcs.lamp.lamp_placement import LampPlacer

        lamp = Lamp.from_keyword("aerolamp")  # config angle=90
        placer = LampPlacer.for_room(x=5, y=5, z=3)
        placer.place_lamp(lamp)
        assert lamp.angle == 90

    def test_explicit_angle_overrides_config(self):
        """Explicit angle parameter overrides config value."""
        from guv_calcs import Lamp
        from guv_calcs.lamp.lamp_placement import LampPlacer

        lamp = Lamp.from_keyword("nukit_torch")  # config angle=90
        placer = LampPlacer.for_room(x=5, y=5, z=3)
        placer.place_lamp(lamp, angle=45)
        assert lamp.angle == 45

    def test_unknown_lamp_defaults_to_zero(self):
        """Lamp without a config defaults to angle=0."""
        from guv_calcs import Lamp
        from guv_calcs.lamp.lamp_placement import LampPlacer

        lamp = Lamp(lamp_id="unknown_fixture", filedata=None)
        placer = LampPlacer.for_room(x=5, y=5, z=3)
        placer.place_lamp(lamp, mode="downlight")
        assert lamp.angle == 0


class TestBoundingBoxNudge:
    """Tests that post-placement nudge keeps fixture bbox within room bounds."""

    def test_corner_bbox_inside(self):
        """Fixture at corner has all bbox corners inside polygon and z-bounds."""
        from guv_calcs import Lamp
        from guv_calcs.lamp.lamp_placement import LampPlacer

        lamp = Lamp.from_keyword(
            "aerolamp",
            housing_width=0.3,
            housing_length=0.2,
            housing_height=0.1,
        )
        placer = LampPlacer.for_room(x=6, y=4, z=2.7)
        placer.place_lamp(lamp, mode="corner")
        _assert_bbox_inside(lamp, placer)

    def test_edge_bbox_inside(self):
        """Fixture at edge has all bbox corners inside polygon and z-bounds."""
        from guv_calcs import Lamp
        from guv_calcs.lamp.lamp_placement import LampPlacer

        lamp = Lamp.from_keyword(
            "aerolamp",
            housing_width=0.3,
            housing_length=0.2,
            housing_height=0.1,
        )
        placer = LampPlacer.for_room(x=6, y=4, z=2.7)
        placer.place_lamp(lamp, mode="edge")
        _assert_bbox_inside(lamp, placer)

    def test_offset_room_bbox_inside(self):
        """Fixture in offset-origin room stays inside polygon."""
        from guv_calcs import Lamp
        from guv_calcs.lamp.lamp_placement import LampPlacer

        lamp = Lamp.from_keyword(
            "aerolamp",
            housing_width=0.3,
            housing_length=0.2,
            housing_height=0.1,
        )
        poly = Polygon2D(vertices=((2, 1), (10, 1), (10, 8), (2, 8)))
        placer = LampPlacer(poly, z=3.0)
        placer.place_lamp(lamp, mode="corner")
        _assert_bbox_inside(lamp, placer)

    def test_polygon_room_bbox_inside(self):
        """Fixture in L-shaped room stays inside polygon."""
        from guv_calcs import Lamp
        from guv_calcs.lamp.lamp_placement import LampPlacer

        lamp = Lamp.from_keyword(
            "aerolamp",
            housing_width=0.3,
            housing_length=0.2,
            housing_height=0.1,
        )
        l_shape = Polygon2D(vertices=(
            (0, 0), (6, 0), (6, 3), (3, 3), (3, 5), (0, 5)
        ))
        placer = LampPlacer(l_shape, z=2.7)
        placer.place_lamp(lamp, mode="corner")
        _assert_bbox_inside(lamp, placer)


class TestMassPlacement:
    """Tests for get_layout() and place_lamps() batch operations."""

    def test_get_layout_basic(self):
        """get_layout returns results for all lamps."""
        from guv_calcs import Lamp

        lamps = [Lamp(lamp_id=f"lamp_{i}", filedata=None) for i in range(4)]
        placer = LampPlacer.for_room(x=6, y=6, z=3)
        results = placer.get_layout({
            "corner": lamps[:2],
            "downlight": lamps[2:],
        })
        assert len(results) == 4
        for lid in ["lamp_0", "lamp_1", "lamp_2", "lamp_3"]:
            assert lid in results
            r = results[lid]
            assert r.x >= 0 and r.y >= 0

    def test_get_layout_mode_order(self):
        """Corners are placed before downlights."""
        from guv_calcs import Lamp

        placer = LampPlacer.for_room(x=6, y=6, z=3)
        corner_lamp = Lamp(lamp_id="c1", filedata=None)
        down_lamp = Lamp(lamp_id="d1", filedata=None)

        results = placer.get_layout({
            "downlight": [down_lamp],
            "corner": [corner_lamp],
        })
        # Corner lamp should be at a corner position, downlight more central
        c_result = results["c1"]
        d_result = results["d1"]
        # Corner should be near room boundary
        assert c_result.x < 1.0 or c_result.x > 5.0 or c_result.y < 1.0 or c_result.y > 5.0

    def test_get_layout_duplicate_lamp_raises(self):
        """Lamp appearing in multiple modes raises ValueError."""
        from guv_calcs import Lamp

        lamp = Lamp(lamp_id="dup", filedata=None)
        placer = LampPlacer.for_room(x=6, y=6, z=3)
        with pytest.raises(ValueError, match="appears in multiple"):
            placer.get_layout({
                "corner": [lamp],
                "downlight": [lamp],
            })

    def test_get_layout_invalid_mode_raises(self):
        """Unknown mode raises ValueError."""
        from guv_calcs import Lamp

        lamp = Lamp(lamp_id="x", filedata=None)
        placer = LampPlacer.for_room(x=6, y=6, z=3)
        with pytest.raises(ValueError, match="Unknown placement mode"):
            placer.get_layout({"ceiling": [lamp]})

    def test_place_lamps_mutates(self):
        """place_lamps() moves lamps to computed positions."""
        from guv_calcs import Lamp

        lamps = [Lamp(lamp_id=f"lamp_{i}", filedata=None) for i in range(3)]
        placer = LampPlacer.for_room(x=6, y=4, z=3)
        placer.place_lamps({
            "corner": [lamps[0]],
            "edge": [lamps[1]],
            "downlight": [lamps[2]],
        })
        # All lamps should have been moved
        for lamp in lamps:
            assert lamp.z != 0  # z was set from ceiling offset

    def test_place_lamps_spacing(self):
        """Lamps placed by place_lamps respect spacing."""
        from guv_calcs import Lamp

        lamps = [Lamp(lamp_id=f"lamp_{i}", filedata=None) for i in range(4)]
        placer = LampPlacer.for_room(x=6, y=6, z=3)
        placer.place_lamps({"downlight": lamps})
        # All lamps should be at different positions
        positions = [(l.x, l.y) for l in lamps]
        for i in range(len(positions)):
            for j in range(i + 1, len(positions)):
                dist = np.hypot(
                    positions[i][0] - positions[j][0],
                    positions[i][1] - positions[j][1],
                )
                assert dist > 0.5, f"Lamps {i} and {j} too close: {dist:.2f}"

    def test_get_layout_records_positions(self):
        """get_layout records positions so existing list grows."""
        from guv_calcs import Lamp

        placer = LampPlacer.for_room(x=6, y=6, z=3)
        assert len(placer._existing) == 0

        lamps = [Lamp(lamp_id=f"l{i}", filedata=None) for i in range(3)]
        placer.get_layout({"downlight": lamps})
        assert len(placer._existing) == 3


class TestMassAiming:
    """Tests for get_aim(), get_aims(), and aim_lamps()."""

    def test_aim_down(self):
        """'down' mode aims straight below lamp."""
        from guv_calcs import Lamp

        lamp = Lamp(lamp_id="t", filedata=None)
        lamp.move(2.0, 3.0, 2.5)
        placer = LampPlacer.for_room(x=6, y=6, z=3)
        result = placer.get_aim(lamp, "down")
        assert result.aimx == pytest.approx(2.0)
        assert result.aimy == pytest.approx(3.0)
        assert result.aimz == pytest.approx(0.0)

    def test_aim_point(self):
        """'point' mode aims at target coordinates."""
        from guv_calcs import Lamp

        lamp = Lamp(lamp_id="t", filedata=None)
        lamp.move(1.0, 1.0, 2.5)
        placer = LampPlacer.for_room(x=6, y=6, z=3)
        result = placer.get_aim(lamp, "point", target=(3.0, 4.0, 0.5))
        assert result.aimx == pytest.approx(3.0)
        assert result.aimy == pytest.approx(4.0)
        assert result.aimz == pytest.approx(0.5)

    def test_aim_point_requires_target(self):
        """'point' mode without target raises ValueError."""
        from guv_calcs import Lamp

        lamp = Lamp(lamp_id="t", filedata=None)
        placer = LampPlacer.for_room(x=6, y=6, z=3)
        with pytest.raises(ValueError, match="requires 'target'"):
            placer.get_aim(lamp, "point")

    def test_aim_direction(self):
        """'direction' mode normalizes and offsets from position."""
        from guv_calcs import Lamp

        lamp = Lamp(lamp_id="t", filedata=None)
        lamp.move(2.0, 2.0, 2.5)
        placer = LampPlacer.for_room(x=6, y=6, z=3)
        result = placer.get_aim(lamp, "direction", direction=(1.0, 0.0, 0.0))
        assert result.aimx == pytest.approx(3.0)
        assert result.aimy == pytest.approx(2.0)
        assert result.aimz == pytest.approx(2.5)

    def test_aim_direction_requires_direction(self):
        """'direction' mode without direction raises ValueError."""
        from guv_calcs import Lamp

        lamp = Lamp(lamp_id="t", filedata=None)
        placer = LampPlacer.for_room(x=6, y=6, z=3)
        with pytest.raises(ValueError, match="requires 'direction'"):
            placer.get_aim(lamp, "direction")

    def test_aim_centroid_convex(self):
        """'centroid' mode on convex room returns polygon centroid."""
        from guv_calcs import Lamp

        lamp = Lamp(lamp_id="t", filedata=None)
        lamp.move(1.0, 1.0, 2.5)
        rect = Polygon2D.rectangle(6, 4)
        placer = LampPlacer(rect, z=3)
        result = placer.get_aim(lamp, "centroid")
        cx, cy = rect.centroid
        assert result.aimx == pytest.approx(cx)
        assert result.aimy == pytest.approx(cy)
        assert result.aimz == pytest.approx(0.0)

    def test_aim_centroid_concave(self):
        """'centroid' mode on L-shape returns visible centroid inside polygon."""
        from guv_calcs import Lamp

        l_shape = Polygon2D(vertices=(
            (0.0, 0.0), (4.0, 0.0), (4.0, 2.0),
            (2.0, 2.0), (2.0, 4.0), (0.0, 4.0)
        ))
        lamp = Lamp(lamp_id="t", filedata=None)
        lamp.move(1.0, 3.0, 2.5)
        placer = LampPlacer(l_shape, z=3)
        result = placer.get_aim(lamp, "centroid")
        # Result should be inside the L-shape
        assert l_shape.contains_point(result.aimx, result.aimy)

    def test_aim_furthest_edge(self):
        """'furthest_edge' mode picks edge center farthest from lamp."""
        from guv_calcs import Lamp

        lamp = Lamp(lamp_id="t", filedata=None)
        lamp.move(0.5, 0.5, 2.5)
        rect = Polygon2D.rectangle(6, 4)
        placer = LampPlacer(rect, z=3)
        result = placer.get_aim(lamp, "furthest_edge")
        # Farthest edge from (0.5, 0.5) should be near top-right area
        dist = np.hypot(result.aimx - 0.5, result.aimy - 0.5)
        assert dist > 2.0

    def test_aim_furthest_corner(self):
        """'furthest_corner' mode picks corner farthest from lamp."""
        from guv_calcs import Lamp

        lamp = Lamp(lamp_id="t", filedata=None)
        lamp.move(0.5, 0.5, 2.5)
        rect = Polygon2D.rectangle(6, 4)
        placer = LampPlacer(rect, z=3)
        result = placer.get_aim(lamp, "furthest_corner")
        # Should be near (6, 4)
        assert result.aimx == pytest.approx(6.0)
        assert result.aimy == pytest.approx(4.0)

    def test_aim_invalid_mode(self):
        """Unknown aim mode raises ValueError."""
        from guv_calcs import Lamp

        lamp = Lamp(lamp_id="t", filedata=None)
        placer = LampPlacer.for_room(x=6, y=6, z=3)
        with pytest.raises(ValueError, match="Unknown aim mode"):
            placer.get_aim(lamp, "towards_sun")

    def test_get_aims_batch(self):
        """get_aims returns dict keyed by lamp_id."""
        from guv_calcs import Lamp

        lamps = [Lamp(lamp_id=f"l{i}", filedata=None) for i in range(3)]
        for i, lamp in enumerate(lamps):
            lamp.move(float(i + 1), float(i + 1), 2.5)
        placer = LampPlacer.for_room(x=6, y=6, z=3)
        results = placer.get_aims(lamps, "down")
        assert len(results) == 3
        for i in range(3):
            assert f"l{i}" in results

    def test_aim_lamps_mutates(self):
        """aim_lamps() changes lamp aim points."""
        from guv_calcs import Lamp

        lamp = Lamp(lamp_id="t", filedata=None)
        lamp.move(2.0, 2.0, 2.5)
        lamp.aim(0.0, 0.0, 0.0)  # Set initial aim
        placer = LampPlacer.for_room(x=6, y=6, z=3)
        placer.aim_lamps([lamp], "down")
        assert lamp.aimx == pytest.approx(2.0)
        assert lamp.aimy == pytest.approx(2.0)
        assert lamp.aimz == pytest.approx(0.0)


class TestVisibleCentroid:
    """Tests for _visible_centroid helper."""

    def test_convex_returns_centroid(self):
        """Convex polygon fast-paths to centroid."""
        rect = Polygon2D.rectangle(6, 4)
        cx, cy = _visible_centroid((1.0, 1.0), rect)
        expected_cx, expected_cy = rect.centroid
        assert cx == pytest.approx(expected_cx)
        assert cy == pytest.approx(expected_cy)

    def test_concave_returns_inside(self):
        """L-shape visible centroid is inside polygon."""
        l_shape = Polygon2D(vertices=(
            (0.0, 0.0), (4.0, 0.0), (4.0, 2.0),
            (2.0, 2.0), (2.0, 4.0), (0.0, 4.0)
        ))
        cx, cy = _visible_centroid((1.0, 3.0), l_shape)
        assert l_shape.contains_point(cx, cy)


class TestSetHeight:
    """Tests for set_height() standalone function."""

    def test_set_absolute_z(self):
        """set_height with z moves all lamps."""
        from guv_calcs import Lamp

        lamps = [Lamp(lamp_id=f"l{i}", filedata=None) for i in range(3)]
        for lamp in lamps:
            lamp.move(1.0, 1.0, 1.0)
        set_height(lamps, z=2.5)
        for lamp in lamps:
            assert lamp.z == pytest.approx(2.5)

    def test_set_ceiling_offset(self):
        """set_height with ceiling_offset computes z correctly."""
        from guv_calcs import Lamp

        lamps = [Lamp(lamp_id="l0", filedata=None)]
        lamps[0].move(1.0, 1.0, 1.0)
        set_height(lamps, ceiling_offset=0.1, room_z=3.0)
        assert lamps[0].z == pytest.approx(2.9)

    def test_both_z_and_offset_raises(self):
        """Providing both z and ceiling_offset raises ValueError."""
        from guv_calcs import Lamp

        with pytest.raises(ValueError, match="not both"):
            set_height([Lamp(lamp_id="x", filedata=None)], z=2.0, ceiling_offset=0.1, room_z=3.0)

    def test_neither_z_nor_offset_raises(self):
        """Providing neither z nor ceiling_offset raises ValueError."""
        from guv_calcs import Lamp

        with pytest.raises(ValueError, match="Must provide"):
            set_height([Lamp(lamp_id="x", filedata=None)])

    def test_ceiling_offset_without_room_z_raises(self):
        """ceiling_offset without room_z raises ValueError."""
        from guv_calcs import Lamp

        with pytest.raises(ValueError, match="requires 'room_z'"):
            set_height([Lamp(lamp_id="x", filedata=None)], ceiling_offset=0.1)

    def test_mode_order_constant(self):
        """_MODE_ORDER has expected values."""
        assert _MODE_ORDER == ("corner", "edge", "horizontal", "downlight", "floor")


class TestPlacementWithLayout:
    def test_ceiling_offset_uses_box_behind_emitter(self):
        from guv_calcs import Lamp
        from guv_calcs.lamp.lamp_placement import LampPlacer, FIXTURE_MARGIN_M
        lamp = Lamp(lamp_id="t", housing_width=0.2, housing_length=0.2, housing_height=0.1,
                    emitter_offset=(0, 0, -0.06))  # 6 cm below the mount: 6 cm of box behind it
        assert LampPlacer.ceiling_offset(lamp) == pytest.approx(0.06 + FIXTURE_MARGIN_M)

    def test_ceiling_offset_default_unchanged(self):
        from guv_calcs import Lamp
        from guv_calcs.lamp.lamp_placement import LampPlacer, FIXTURE_MARGIN_M
        lamp = Lamp(lamp_id="t", housing_width=0.2, housing_length=0.2, housing_height=0.1)
        assert LampPlacer.ceiling_offset(lamp) == pytest.approx(0.1 + FIXTURE_MARGIN_M)

    def test_wall_clearance_default_unchanged(self):
        from guv_calcs import Lamp
        from guv_calcs.lamp.lamp_placement import LampPlacer
        lamp = Lamp(lamp_id="t", housing_width=0.3, housing_length=0.2, housing_height=0.1)
        assert LampPlacer.wall_clearance(lamp) == pytest.approx((0.3**2 + 0.2**2) ** 0.5 / 2 + 0.05)

    def test_wall_clearance_grows_with_offset(self):
        from guv_calcs import Lamp
        from guv_calcs.lamp.lamp_placement import LampPlacer
        centered = Lamp(lamp_id="a", housing_width=0.2, housing_length=0.2, housing_height=0.1)
        off = Lamp(lamp_id="b", housing_width=0.2, housing_length=0.2, housing_height=0.1,
                   emitter_offset=(0.08, 0, -0.1))
        assert LampPlacer.wall_clearance(off) > LampPlacer.wall_clearance(centered)

    def test_ceiling_offset_counts_a_3d_luminous_opening(self):
        from guv_calcs import Lamp
        from guv_calcs.lamp.lamp_placement import LampPlacer, FIXTURE_MARGIN_M
        # 12 cm luminous sides, centered in a 12 cm housing: 6 cm above the photometric center
        lamp = Lamp(lamp_id="t", width=0.58, length=0.58, height=0.12)
        assert LampPlacer.ceiling_offset(lamp) == pytest.approx(0.06 + FIXTURE_MARGIN_M)


def _aim_in_sight(polygon, pos, aim, samples=200):
    """Every point from the lamp to its aim point is inside the room."""
    for t in np.linspace(0.01, 0.99, samples):
        x, y = pos[0] + (aim[0] - pos[0]) * t, pos[1] + (aim[1] - pos[1]) * t
        if not polygon.contains_point_inclusive(x, y, tol=1e-6):
            return False
    return True


CONCAVE_ROOMS = {
    "L": [(0, 0), (6, 0), (6, 3), (3, 3), (3, 6), (0, 6)],
    "U": [(0, 0), (9, 0), (9, 6), (6, 6), (6, 2), (3, 2), (3, 6), (0, 6)],
    "T": [(0, 0), (9, 0), (9, 3), (6, 3), (6, 7), (3, 7), (3, 3), (0, 3)],
    "Z": [(0, 0), (4, 0), (4, 4), (8, 4), (8, 8), (3, 8), (3, 3), (0, 3)],
    "slanted": [(0, 0), (8, 0), (8, 2), (5, 5), (5, 9), (0, 9), (0, 6), (3, 4)],
}


class TestAimStaysInTheRoom:
    """Corner and edge lamps aim at something they can see, in any room shape."""

    @pytest.mark.parametrize("name", sorted(CONCAVE_ROOMS))
    @pytest.mark.parametrize("mode", ["corner", "edge"])
    def test_every_position_aims_in_sight(self, name, mode):
        polygon = Polygon2D(vertices=tuple(CONCAVE_ROOMS[name]))
        placer = LampPlacer(polygon, z=2.7)
        first = placer.get_placement(None, mode=mode, position_index=0, offset=0.1, wall_clearance=0.05, angle=0, max_tilt=90)
        assert first.count >= 4
        for i in range(first.count):
            r = placer.get_placement(None, mode=mode, position_index=i, offset=0.1, wall_clearance=0.05, angle=0, max_tilt=90)
            assert polygon.contains_point(r.x, r.y)
            assert _aim_in_sight(polygon, (r.x, r.y), (r.aimx, r.aimy)), f"{name} {mode} {i}: {(r.x, r.y)} -> {(r.aimx, r.aimy)}"

    def test_rectangle_corner_still_aims_at_the_opposite_corner(self):
        polygon = Polygon2D.rectangle(4, 6)
        pos, aim = new_lamp_position_corner(1, polygon, [])
        far = max(polygon.vertices, key=lambda v: (v[0] - pos[0]) ** 2 + (v[1] - pos[1]) ** 2)
        assert aim == pytest.approx(far)


class TestObstaclesAndCeiling:
    """Structures reaching the lamps, ceiling keep-out areas and the tile grid."""

    ROOM = Polygon2D.rectangle(6, 4)
    COLUMN = [(2.5, 1.5), (3.5, 1.5), (3.5, 2.5), (2.5, 2.5)]

    def test_downlight_keeps_out_of_a_column(self):
        x, y = LampPlacer(self.ROOM, z=2.7).get_placement(None, mode="downlight", offset=0.1, wall_clearance=0.05, angle=0, max_tilt=0).position
        assert (x, y) == pytest.approx((3, 2), abs=0.05)  # the centre, where the column stands
        placer = LampPlacer(self.ROOM, z=2.7, obstacles=[self.COLUMN])
        r = placer.get_placement(None, mode="downlight", offset=0.1, wall_clearance=0.05, angle=0, max_tilt=0)
        assert not (2.5 <= r.x <= 3.5 and 1.5 <= r.y <= 2.5)
        # ...and as far from it as from the walls
        gap = max(2.5 - r.x, r.x - 3.5, 1.5 - r.y, r.y - 2.5)
        assert gap > 0.5

    def test_downlight_keeps_out_of_a_keep_out_area(self):
        placer = LampPlacer(self.ROOM, z=2.7, keep_out=[[(0, 0), (6, 0), (6, 2.5), (0, 2.5)]])
        r = placer.get_placement(None, mode="downlight", offset=0.1, wall_clearance=0.05, angle=0, max_tilt=0)
        assert r.y > 2.5

    def test_downlight_goes_to_a_tile_centre(self):
        grid = (0.1, 0.0, 0.6, 0.6)
        placer = LampPlacer(self.ROOM, z=2.7, tile_grid=grid)
        seen = []
        for _ in range(4):
            r = placer.get_placement(None, mode="downlight", offset=0.1, wall_clearance=0.05, angle=0, max_tilt=0)
            assert ((r.x - 0.1) / 0.6) % 1 == pytest.approx(0.5)
            assert (r.y / 0.6) % 1 == pytest.approx(0.5)
            assert (r.x, r.y) not in seen
            seen.append((r.x, r.y))
            placer.record(r.x, r.y)

    def test_a_tile_grid_too_coarse_for_the_room_falls_back(self):
        placer = LampPlacer(Polygon2D.rectangle(0.5, 0.5), z=2.7, tile_grid=(0.0, 0.0, 5.0, 5.0))
        r = placer.get_placement(None, mode="downlight", offset=0.1, wall_clearance=0.05, angle=0, max_tilt=0)
        assert (r.x, r.y) == pytest.approx((0.25, 0.25), abs=0.01)

    def test_corner_aim_stops_at_a_column(self):
        column = [(2.0, 1.0), (4.0, 1.0), (4.0, 3.0), (2.0, 3.0)]
        placer = LampPlacer(self.ROOM, z=2.7, obstacles=[column])
        col = Polygon2D(vertices=tuple(column))
        for i in range(4):
            r = placer.get_placement(None, mode="corner", position_index=i, offset=0.1, wall_clearance=0.05, angle=0, max_tilt=90)
            for t in np.linspace(0.01, 0.99, 100):
                x, y = r.x + (r.aimx - r.x) * t, r.y + (r.aimy - r.y) * t
                assert not col.contains_point(x, y)

    def test_a_corner_in_a_keep_out_area_is_skipped(self):
        keep = [(0, 0), (1, 0), (1, 1), (0, 1)]
        placer = LampPlacer(self.ROOM, z=2.7, keep_out=[keep])
        first = placer.get_placement(None, mode="corner", position_index=0, offset=0.1, wall_clearance=0.05, angle=0, max_tilt=90)
        assert first.count == 3
        for i in range(3):
            r = placer.get_placement(None, mode="corner", position_index=i, offset=0.1, wall_clearance=0.05, angle=0, max_tilt=90)
            assert not (r.x < 1 and r.y < 1)
        # Auto placement skips it too, lamp after lamp
        for _ in range(3):
            r = placer.get_placement(None, mode="corner", offset=0.1, wall_clearance=0.05, angle=0, max_tilt=90)
            assert not (r.x < 1 and r.y < 1)
            placer.record(r.x, r.y)

    def test_an_edge_lamp_avoids_an_obstacle_against_its_wall(self):
        # A cabinet up to the ceiling against the middle of the south wall
        cabinet = [(2.0, 0.0), (4.0, 0.0), (4.0, 1.0), (2.0, 1.0)]
        placer = LampPlacer(self.ROOM, z=2.7, obstacles=[cabinet])
        first = placer.get_placement(None, mode="edge", position_index=0, offset=0.1, wall_clearance=0.05, angle=0, max_tilt=90)
        for i in range(first.count):
            r = placer.get_placement(None, mode="edge", position_index=i, offset=0.1, wall_clearance=0.05, angle=0, max_tilt=90)
            assert not (2.0 <= r.x <= 4.0 and r.y <= 1.0)

    def test_a_wall_wholly_behind_a_keep_out_area_is_skipped(self):
        keep = [(0, 0), (6, 0), (6, 0.5), (0, 0.5)]
        placer = LampPlacer(self.ROOM, z=2.7, keep_out=[keep])
        first = placer.get_placement(None, mode="edge", position_index=0, offset=0.1, wall_clearance=0.05, angle=0, max_tilt=90)
        assert first.count == 3

    def test_obstacle_footprints_takes_what_stands_at_the_lamp_height(self):
        from guv_calcs.object import Object
        from guv_calcs.lamp.lamp_placement import obstacle_footprints

        column = Object.box(1, 1, 2.7, position=(3, 2, 0))
        table = Object.box(1, 2, 0.8, position=(1, 1, 0))
        off = Object.box(1, 1, 2.7, position=(5, 3, 0), enabled=False)
        turned = Object.box(2, 1, 2.7, position=(1, 3, 0), yaw=90)
        found = obstacle_footprints([column, table, off, turned], z=2.6)
        assert len(found) == 2
        assert np.allclose(sorted(found[0]), sorted([(2.5, 1.5), (3.5, 1.5), (3.5, 2.5), (2.5, 2.5)]))
        xs = [p[0] for p in found[1]]
        ys = [p[1] for p in found[1]]
        assert (min(xs), max(xs), min(ys), max(ys)) == pytest.approx((0.5, 1.5, 2.0, 4.0))


class TestRoomPlacesAroundObjects:
    """Room.place_lamp treats the objects that reach the lamps as obstacles."""

    def _room(self, height):
        from guv_calcs import Room, Object
        room = Room(x=4, y=4, z=2.7)
        room.add_object(Object.box(1.5, 1.5, height, position=(2, 2, 0)))
        return room

    def test_downlight_keeps_out_of_a_full_height_object(self):
        room = self._room(2.7).place_lamp("aerolamp", mode="downlight")
        lamp = next(iter(room.lamps.values()))
        assert not (1.25 <= lamp.x <= 2.75 and 1.25 <= lamp.y <= 2.75)

    def test_a_low_object_is_no_obstacle(self):
        room = self._room(1.0).place_lamp("aerolamp", mode="downlight")
        lamp = next(iter(room.lamps.values()))
        assert (lamp.x, lamp.y) == pytest.approx((2, 2), abs=0.05)

    def test_place_lamps_keeps_out_too(self):
        from guv_calcs import Lamp
        lamps = [Lamp.from_keyword("aerolamp", lamp_id=f"l{i}") for i in range(2)]
        room = self._room(2.7).place_lamps({"downlight": lamps})
        assert len(room.lamps) == 2
        for lamp in room.lamps.values():
            assert not (1.25 <= lamp.x <= 2.75 and 1.25 <= lamp.y <= 2.75)


def test_cached_edge_spot_allows_for_the_wall_offset():
    """A wall whose mounting line (wall_offset in) is taken is no wall for a lamp."""
    strip = [(0, 0.2), (6, 0.2), (6, 0.6), (0, 0.6)]  # along the south wall, just off it
    placer = LampPlacer(Polygon2D.rectangle(6, 4), z=2.7, obstacles=[strip])
    for _ in range(4):
        r = placer._cached_place_edge(0.3)
        assert not (0.2 <= r.y <= 0.6)
        placer._existing.append((r.x, r.y))


class TestFloorPlacement:
    """A floor lamp stands on the floor, at its housing's height, aimed straight up."""

    def test_floor_is_a_mode(self):
        assert "floor" in _MODE_ORDER

    def test_torches_default_to_the_floor(self):
        for key in ("nukit_torch_go", "nukit_torch_v1"):
            room = Room(x=4, y=3, z=2.7)
            lamp = Lamp.from_keyword(key)
            room.place_lamp(lamp)
            x, y, z = lamp.position
            assert z == pytest.approx(LampPlacer.floor_offset(lamp))
            assert 0 < z < 0.2
            assert tuple(lamp.aim_point) == pytest.approx((x, y, 2.7))

    def test_floor_height_is_the_housing_behind_the_emitter(self):
        lamp = Lamp.from_keyword("nukit_torch_go")
        assert LampPlacer.floor_offset(lamp) == pytest.approx(0.1385, abs=1e-3)

    def test_lamp_without_housing_stands_10cm_up(self):
        lamp = Lamp(lamp_id="bare", filedata=None)
        result = LampPlacer.for_room(x=4, y=4, z=3).get_placement(lamp, mode="floor")
        assert result.z == pytest.approx(0.1)
        assert (result.aimx, result.aimy, result.aimz) == pytest.approx((result.x, result.y, 3))

    def test_floor_lamps_spread_out_in_a_batch(self):
        lamps = [Lamp(lamp_id=f"f{i}", filedata=None) for i in range(2)]
        results = LampPlacer.for_room(x=6, y=4, z=3).get_layout({"floor": lamps})
        a, b = results["f0"], results["f1"]
        assert (a.x, a.y) != pytest.approx((b.x, b.y))
        assert a.z == pytest.approx(0.1) and a.aimz == pytest.approx(3)
