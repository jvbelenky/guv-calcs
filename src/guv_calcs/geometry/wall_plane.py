"""Recover a vertical plane's placement on a room wall."""

from typing import NamedTuple
import numpy as np
from .polygon import Polygon2D
from .room_dims import WallFace


class WallFrame(NamedTuple):
    """A plane's placement on a wall: the inverse of SurfaceGrid.from_wall_region.

    ``polygon`` is in wall coordinates (along from the wall's first vertex,
    up from the floor); None is the whole wall, whatever its size.
    """
    wall_id: str
    normal_offset: float = 0.0
    flip: bool = False
    polygon: Polygon2D | None = None

    def to_dict(self) -> dict:
        return {
            "wall_id": self.wall_id,
            "normal_offset": float(self.normal_offset),
            "flip": bool(self.flip),
            "polygon": None if self.polygon is None else self.polygon.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "WallFrame":
        polygon = data.get("polygon")
        return cls(
            wall_id=data["wall_id"],
            normal_offset=data.get("normal_offset", 0.0),
            flip=data.get("flip", False),
            polygon=None if polygon is None else Polygon2D.from_dict(polygon),
        )

    def scaled(self, factor: float) -> "WallFrame":
        """The same placement with its lengths multiplied by `factor`."""
        polygon = self.polygon
        if polygon is not None:
            polygon = Polygon2D(
                vertices=tuple((a * factor, up * factor) for a, up in polygon.vertices)
            )
        return self._replace(normal_offset=self.normal_offset * factor, polygon=polygon)

    def fitted(self, length: float, height: float) -> "WallFrame":
        """The placement slid back onto a wall of this size, where its
        outline has come to stick out and still fits."""
        if self.polygon is None:
            return self
        a_min, up_min, a_max, up_max = self.polygon.bounding_box
        da = -a_min if a_min < 0 else min(0.0, length - a_max)
        dup = -up_min if up_min < 0 else min(0.0, height - up_max)
        if a_max - a_min > length:
            da = 0.0
        if up_max - up_min > height:
            dup = 0.0
        if da == 0 and dup == 0:
            return self
        return self._replace(polygon=self.polygon.translate(da, dup))


def wall_frame_of(grid, dims, tol: float = 1e-6) -> WallFrame | None:
    """Find the wall a vertical plane sits on and its place on that wall.

    A plane made on a wall (SurfaceGrid.from_wall_region with a wall_id)
    remembers it, and that is returned while the wall exists. Otherwise the
    wall is found from the geometry: None for a plane that is not vertical
    or is parallel to no wall. Among parallel walls the plane's centroid
    stands in front of (on the room side, within the wall's length), the
    nearest wins; with none, the nearest by absolute perpendicular distance.
    """
    region = getattr(grid, "wall_region", None)
    if region is not None and isinstance(dims.faces.get(region.wall_id), WallFace):
        if region.polygon is not None:
            return region
        face = dims.faces[region.wall_id]
        length = float(np.hypot(face.x2 - face.x1, face.y2 - face.y1))
        return region._replace(polygon=Polygon2D.rectangle(length, face.z_height))
    n = np.asarray(grid.normal, float)
    if abs(n[2]) > tol:
        return None
    pts = np.asarray(grid.boundary_vertices, float)
    centroid = pts.mean(axis=0)

    candidates = []
    for wall_id, face in dims.faces.items():
        if not isinstance(face, WallFace):
            continue
        p1 = np.array([face.x1, face.y1, 0.0])
        d = np.array([face.x2 - face.x1, face.y2 - face.y1, 0.0])
        length = float(np.linalg.norm(d))
        if length < 1e-12:
            continue
        u_hat = d / length
        n_room = np.array([-u_hat[1], u_hat[0], 0.0])
        alignment = float(np.dot(n, n_room))
        if abs(alignment) < 1 - tol:
            continue
        dist = float(np.dot(centroid - p1, n_room))
        along_c = float(np.dot(centroid - p1, u_hat))
        eps = tol * max(length, face.z_height)
        in_front = dist >= -eps and -eps <= along_c <= length + eps
        candidates.append((in_front, dist, wall_id, alignment < 0, p1, u_hat))

    if not candidates:
        return None
    in_front = [c for c in candidates if c[0]]
    if in_front:
        # the wall the plane stands in front of, nearest first
        best = min(in_front, key=lambda c: c[1])
    else:
        best = min(candidates, key=lambda c: abs(c[1]))
    _, dist, wall_id, flip, p1, u_hat = best
    along = (pts - p1) @ u_hat
    verts = tuple((float(a), float(z)) for a, z in zip(along, pts[:, 2]))
    return WallFrame(wall_id, dist, bool(flip), Polygon2D(vertices=verts))
