import numpy as np
import copy
import hashlib
from dataclasses import dataclass
from .calc_zone import CalcPlane
from .calc_manager import apply_plane_filters, view_angles, _chunk_rows
from .geometry import RoomDimensions
from ._serialization import init_from_dict


class ReflectanceManager:
    """
    Interreflection solver: computes incident irradiance on room surfaces
    and iterates surface-to-surface bounces until convergence.

    Zone-level reflected contributions are computed by LightingCalculator.
    """

    def __init__(
        self,
        max_num_passes: int = 100,
        threshold: float = 0.02,
        enabled: bool = True,
    ):

        self.max_num_passes = int(max_num_passes)
        self.threshold = float(threshold)
        self.enabled = bool(enabled)
        if self.threshold < 0 or self.threshold > 1:
            raise ValueError("threshold must be a float between 0 and 1")

    def __eq__(self, other):
        if not isinstance(other, ReflectanceManager):
            return NotImplemented
        return self.to_dict() == other.to_dict()

    def __repr__(self):
        return (
            f"ReflectanceManager("
            f"max_num_passes={self.max_num_passes}, "
            f"threshold={self.threshold}, "
            f"enabled={self.enabled})"
        )

    @classmethod
    def from_dict(cls, data):
        return init_from_dict(cls, data)

    def to_dict(self):
        """Normalized configuration-only dict for equality."""
        return {
            "max_num_passes": self.max_num_passes,
            "threshold": self.threshold,
            "enabled": self.enabled,
        }

    @property
    def calc_state(self):
        return (self.max_num_passes, self.threshold, self.enabled)

    def calculate_incidence(self, lamps, surfaces, hard=False, enable_occlusion=False):
        """Calculate incident irradiance on all surfaces, then run interreflection.

        With enable_occlusion, the direct lamp → surface pass is shadowed by
        the other surfaces (an object standing between a lamp and a wall), the
        same way zone values are. A surface never shadows itself: a ray to a
        point on a plane meets that plane only at its endpoint.
        """
        if self.enabled:
            # first pass: direct lamp → surface
            for wall, surface in surfaces.items():
                occluders = None
                if enable_occlusion:
                    occluders = {k: s for k, s in surfaces.items() if k != wall}
                surface.calculate_incidence(
                    lamps, surfaces=occluders, hard=hard, reflect=False
                )
            # subsequent passes: surface ↔ surface bounces
            self._interreflectance(lamps, surfaces, hard=hard)

    def _interreflectance(self, lamps, surfaces, hard=False):
        """Iterate surface-to-surface reflections until convergence."""
        managers = _create_managers(surfaces)

        i = 0  # increases to self.max_num_passes
        percent = 1  # falls to self.threshold
        while percent > self.threshold and i < self.max_num_passes:
            pc = []
            for wall, surface in surfaces.items():
                init = surface.plane.values.mean()
                surface.calculate_incidence(
                    lamps, surfaces=managers[wall], hard=hard
                )
                final = surface.plane.values.mean()
                if final > 0:
                    pc.append((abs(final - init) / final))
                else:
                    pc.append(0)
            percent = np.mean(pc)
            _update_managers(managers, surfaces)
            i = i + 1


def _create_managers(surfaces):
    """Create per-wall surface dicts (all surfaces minus that wall, deep-copied)."""
    managers = {}
    for wall in surfaces:
        manager_surfaces = {}
        for subwall, surface in surfaces.items():
            if subwall != wall:
                new_plane = copy.deepcopy(surface.plane)
                manager_surfaces[subwall] = Surface(
                    R=surface.R, T=surface.T, plane=new_plane,
                )
        managers[wall] = manager_surfaces
    return managers


def _update_managers(managers, surfaces):
    """Update all manager copies with newly calculated surface incidences."""
    for wall, manager_surfaces in managers.items():
        for subwall, sub_surface in manager_surfaces.items():
            # Copy current total values into the manager copy's base_values
            # so that the next pass sees updated irradiance for reflection,
            # with its split by kind of light
            np.copyto(sub_surface.plane.result.base_values,
                      surfaces[subwall].plane.values)
            sub_surface._incident = surfaces[subwall].incident_by_kind()


class Surface:
    """
    A surface defined by a calculation plane and optical properties
    R (reflectance) and T (transmittance). R + T <= 1; the remainder is absorbed.

    The surface provides two roles:
    - Reflector: contributes reflected light to calc zones (via R and incidence values)
    - Occluder: blocks direct/reflected light paths (via T and boundary geometry)
    """

    def __init__(self, R: float, plane: CalcPlane, T: float = 0.0):

        if not isinstance(R, (float, int)):
            raise TypeError("R must be a float in range [0, 1]")
        if R > 1 or R < 0:
            raise ValueError("R must be a float in range [0, 1]")

        if not isinstance(T, (float, int)):
            raise TypeError("T must be a float in range [0, 1]")
        if T > 1 or T < 0:
            raise ValueError("T must be a float in range [0, 1]")

        if R + T > 1:
            raise ValueError(
                "R + T must be <= 1 (cannot reflect and transmit more than 100%)"
            )

        if not isinstance(plane, CalcPlane):
            raise TypeError("plane must be a CalcPlane object")

        self.R = R
        self.T = T
        self.plane = plane
        # set on the copies the interreflection passes read from: the light
        # on the surface as of the previous pass
        self._incident = None

    def __getattr__(self, name):
        """passthrough to plane attributes"""
        plane = self.__dict__.get("plane", None)
        if plane is not None and hasattr(plane, name):
            return getattr(plane, name)
        raise AttributeError

    def __eq__(self, other):
        if not isinstance(other, Surface):
            return NotImplemented
        return (
            self.R == other.R
            and self.T == other.T
            and self.plane.to_dict() == other.plane.to_dict()
        )

    def __repr__(self):
        return (
            f"Surface(id={self.plane.zone_id}, "
            f"R={self.R:.3g}, T={self.T:.3g}, "
            f"geometry={self.plane.geometry.__repr__()})"
        )

    @property
    def id(self) -> str:
        return self.plane.zone_id

    def _assign_id(self, value: str) -> None:
        self.plane._assign_id(value)

    def to_dict(self):
        return {"R": self.R, "T": self.T, "plane": self.plane.to_dict()}

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        data["plane"] = CalcPlane.from_dict(data.get("plane", {}))
        data.setdefault("R", 0.0)
        data.setdefault("T", 0.0)
        return init_from_dict(cls, data)

    @property
    def calc_state(self):
        """check if the surface needs to be recalculated"""
        return self.plane.calc_state

    @property
    def update_state(self):
        """check if surface needs updating"""
        if self.plane.values is None:
            return self.plane.update_state + (None,)
        incident = tuple(
            (kind, hashlib.sha1(arr.tobytes()).digest())
            for kind, arr in self.incident_by_kind().items()
        )
        return self.plane.update_state + (incident,)

    def set_reflectance(self, R: float):
        if not (0 <= R <= 1):
            raise ValueError("R must be in [0, 1]")
        if R + self.T > 1:
            raise ValueError("R + T must be <= 1")
        self.R = float(R)

    def set_transmittance(self, T: float):
        if not (0 <= T <= 1):
            raise ValueError("T must be in [0, 1]")
        if self.R + T > 1:
            raise ValueError("R + T must be <= 1")
        self.T = float(T)

    def set_spacing(self, x_spacing=None, y_spacing=None):
        self.plane.set_spacing(x_spacing=x_spacing, y_spacing=y_spacing)

    def set_num_points(self, num_x=None, num_y=None):
        self.plane.set_num_points(num_x=num_x, num_y=num_y)

    def calculate_incidence(self, lamps, surfaces=None, hard=False, reflect=True):
        """calculate incoming radiation onto this surface.

        ``surfaces`` act as occluders and, unless ``reflect`` is False, as
        reflectors contributing bounced light.
        """
        return self.plane.calculate_values(
            lamps=lamps, surfaces=surfaces, hard=hard,
            enable_reflectance=reflect,
        )

    # -- stateless computation, called by LightingCalculator --

    def _grid_shape(self):
        """Shape the surface's points are summed over: (nx, ny) for a
        rectangular grid, or (N, 1) for a polygon-masked grid, whose points
        are a flat list of the cells inside the outline."""
        shape = tuple(self.plane.num_points)
        if len(shape) == 2:
            return shape
        return (int(np.prod(shape)), 1)

    def _surface_points(self):
        """(S, 3) surface point coordinates."""
        return self.plane.coords.reshape(-1, 3)

    def incident_by_kind(self):
        """{light kind: (S,) incident irradiance per surface point}, direct
        and bounced, float64. Non-finite entries (a point under a lamp that
        sits on this surface) are zeroed, the way a masked sum would drop
        them. The kinds add up to the plane's values."""
        if self._incident is not None:
            return self._incident
        cache = self.plane.calculator.cache
        incident = {
            kind: np.asarray(values, dtype="float64").reshape(-1)
            for kind, values in cache.direct_by_kind().items()
        }
        for kind, values in (cache.reflected_by_kind or {}).items():
            values = np.asarray(values, dtype="float64").reshape(-1)
            incident[kind] = incident[kind] + values if kind in incident else values
        return {
            kind: np.ma.filled(np.ma.masked_invalid(values), 0.0)
            for kind, values in incident.items()
        }

    def _calculate_values(self, form_factors, zv):
        """Reflected irradiance at each zone point, per kind of light: the
        incident irradiance on each surface point times its form factor to
        the zone point, summed over the surface, as {kind: (*zone grid)
        float32 array}.

        The form factors and the zone's angular weights are the same for
        every kind, so each kind costs one matrix product. A volume zone has
        no angular filters and never materialises an (S, Z) product; a plane
        or point zone weights each (surface point, zone point) pair by its
        arrival angle, in chunks of surface points (see _chunk_rows).
        """
        incident = self.incident_by_kind()
        if not incident:
            return {}
        I_r = np.stack(list(incident.values())).astype("float32")  # (kinds, S)
        ff = form_factors.reshape(I_r.shape[1], -1)

        if zv.is_volume():
            values = I_r @ ff
        else:
            values = np.zeros((I_r.shape[0], ff.shape[1]), dtype="float32")
            for rows in _chunk_rows(*ff.shape, bytes_per_entry=_VALUES_BYTES_PER_ENTRY):
                theta, elevation, azimuth = self._zone_angles(zv, rows)
                weighted = apply_plane_filters(ff[rows].copy(), theta, zv, elevation, azimuth)
                values += I_r[:, rows] @ weighted
        return {
            kind: values[i].reshape(*zv.num_points)
            for i, kind in enumerate(incident)
        }

    def _zone_differences(self, zv, rows=slice(None)):
        """(surface point - zone point) vectors for the given surface
        points, shape (rows, Z, 3)."""
        surface_points = self._surface_points()[rows]
        zone_points = zv.coords.reshape(-1, 3)
        return surface_points[:, np.newaxis, :] - zone_points[np.newaxis, :, :]

    def _zone_angles(self, zv, rows=slice(None)):
        """Angles of light arriving at each zone point from each of the given
        surface points, each (rows, Z) float32: (theta, elevation, azimuth)
        relative to the zone's view direction in view mode, else
        (theta, None, None) relative to the zone's normal."""
        differences = self._zone_differences(zv, rows)
        if zv.has_view_mode():
            forward = zv.compute_view_normals().reshape(-1, 3)
            theta, elevation, azimuth = view_angles(differences, forward)
            return (theta.astype("float32"), elevation.astype("float32"),
                    azimuth.astype("float32"))

        distances = np.linalg.norm(differences, axis=-1)
        zero_mask = distances == 0
        safe_distances = np.where(zero_mask, 1.0, distances)

        rel_zone = differences @ zv.basis
        cos_theta_zone = rel_zone[..., 2] / safe_distances
        cos_theta_zone[zero_mask] = 0
        theta = np.arccos(np.clip(cos_theta_zone, -1, 1)).astype("float32")
        return theta, None, None

    def _calculate_coordinates(self, zv):
        """Compute analytical patch-to-point form factors, shape
        (*surface grid, *zone grid), float32.

        Uses the closed-form integral of cos(theta)/(pi*d^2) over each
        rectangular surface element, eliminating grid-resolution artifacts
        that appear when zone points are close to coarse surface elements.

        The float64 intermediates are about thirty times the size of the
        result, so the surface points are processed in chunks sized to keep
        them under _CHUNK_BYTES (see _chunk_rows).
        """
        n_surface = self._surface_points().shape[0]
        n_zone = zv.coords.reshape(-1, 3).shape[0]
        form_factors = np.empty((n_surface, n_zone), dtype="float32")
        for rows in _chunk_rows(n_surface, n_zone, bytes_per_entry=_FORM_FACTOR_BYTES_PER_ENTRY):
            form_factors[rows] = self._form_factors_for(zv, rows)
        return form_factors.reshape(*self._grid_shape(), *zv.num_points)

    def _form_factors_for(self, zv, rows):
        """Form factors from the given surface points to every zone point,
        shape (rows, Z), float32."""
        differences = self._zone_differences(zv, rows)

        # project into surface local frame: [u, v, normal]
        rel_surface = differences @ self.plane.basis
        # h = perpendicular distance from zone point to surface (positive = correct side)
        h = -rel_surface[..., 2]
        # a point in the surface's own plane (an obstacle's base on the floor)
        # sees none of it; the cutoff is relative to distance so that tie goes
        # the same way in every unit instead of by float noise
        facing = h > 1e-9 * np.linalg.norm(rel_surface, axis=-1)
        safe_h = np.where(facing, h, 1.0)

        # analytical form factor: integrate cos(theta)/(pi*d^2) over each element
        # each element spans [-a/2, a/2] x [-b/2, b/2] centered at the element point
        a = self.plane.x_spacing
        b = self.plane.y_spacing

        form_factors = np.zeros(h.shape, dtype="float64")
        for du, dv, sign in [
            (+a / 2, +b / 2, +1),
            (-a / 2, +b / 2, -1),
            (+a / 2, -b / 2, -1),
            (-a / 2, -b / 2, +1),
        ]:
            xi = rel_surface[..., 0] + du
            eta = rel_surface[..., 1] + dv
            r = np.sqrt(xi ** 2 + eta ** 2 + h ** 2)
            form_factors += sign * np.arctan2(xi * eta, safe_h * r)

        form_factors /= np.pi
        form_factors[~facing] = 0
        return form_factors.astype("float32")


# Bytes of intermediates per (surface point, zone point) entry: the
# difference vectors and their projection (2 x 3 x 8), the distances, the
# facing mask and safe_h, and the running form factor with the per-corner
# xi, eta, r and arctan2 temporaries.
_FORM_FACTOR_BYTES_PER_ENTRY = 144
# The float32 weighted form factors, the float64 difference vectors and angle arrays.
_VALUES_BYTES_PER_ENTRY = 96


def init_room_surfaces(
    dims: "RoomDimensions",
    reflectances: dict = None,
    transmittances: dict = None,
    x_spacings: dict = None,
    y_spacings: dict = None,
    num_x: dict = None,
    num_y: dict = None,
):
    """Initialize room surfaces for reflectance calculations."""
    keys = dims.faces.keys()
    # build defaults
    default_reflectances = {surface: 0.0 for surface in keys}
    default_transmittances = {surface: 0.0 for surface in keys}
    default_spacings = {surface: None for surface in keys}
    default_nums = {surface: 10 for surface in keys}
    # build what gets used
    reflectances = {**default_reflectances, **(reflectances or {})}
    transmittances = {**default_transmittances, **(transmittances or {})}
    x_spacings = {**default_spacings, **(x_spacings or {})}
    y_spacings = {**default_spacings, **(y_spacings or {})}
    num_x = {**default_nums, **(num_x or {})}
    num_y = {**default_nums, **(num_y or {})}

    surfaces = {}

    for face_id, face in dims.faces.items():
        geometry = face.to_grid(
            spacing_init=(x_spacings[face_id], y_spacings[face_id]),
            num_points_init=(num_x[face_id], num_y[face_id]),
        )
        plane = CalcPlane(zone_id=face_id, geometry=geometry, horiz=True)
        surfaces[face_id] = Surface(
            R=reflectances[face_id], T=transmittances[face_id], plane=plane,
        )

    return surfaces
