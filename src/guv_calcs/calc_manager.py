import numpy as np
from dataclasses import replace, dataclass, field
import warnings
from .units import convert_units, LengthUnits
from .geometry.occlusion import compute_transmission

np.seterr(divide="ignore", invalid="ignore")


def light_kind(lamp):
    """What tells one kind of light from another: lamps that share it emit
    the same spectrum, so their light can be tracked together through
    reflections."""
    return (lamp.wavelength, lamp.spectrum)


@dataclass(frozen=True)
class LampCacheEntry:
    base_values: np.ndarray | None
    values: np.ndarray | None
    calc_state: tuple | None
    update_state: tuple | None


@dataclass(frozen=True)
class SurfaceCacheEntry:
    form_factors: np.ndarray | None
    values: np.ndarray | None
    surface_calc_state: tuple | None
    surface_update_state: tuple | None
    zone_calc_state: tuple | None
    zone_update_state: tuple | None
    scene_geometry_state: tuple | None


@dataclass(frozen=True)
class ZoneCache:
    lamp_cache: dict = field(default_factory=dict)
    surface_cache: dict = field(default_factory=dict)
    calc_state: tuple | None = None
    update_state: tuple | None = None
    scene_geometry_state: tuple | None = None
    # each cached lamp's light_kind
    lamp_kinds: dict = field(default_factory=dict)
    # reflected values at the zone's points, per kind of light (None without
    # reflectance)
    reflected_by_kind: dict | None = None

    def needs_recalc(self, calc_state, lamp_id, lamp_calc_state):
        if calc_state != self.calc_state:
            return True  # zone has changed
        if self.lamp_cache.get(lamp_id) is None:
            return True  # new lamp
        if self.lamp_cache.get(lamp_id).calc_state != lamp_calc_state:
            return True  # lamp has changed
        return False

    def needs_update(self, update_state, lamp_id, lamp_update_state):
        if update_state != self.update_state:
            return True  # zone has changed
        if self.lamp_cache.get(lamp_id) is None:
            return True  # new lamp
        if self.lamp_cache.get(lamp_id).update_state != lamp_update_state:
            return True
        return False

    def needs_surface_recalc(self, surface_id, surface_calc_state, zone_calc_state,
                             scene_geometry_state):
        """Check if form factors need recomputing for a surface→zone pair.

        Compares against the state stored with the entry: compute() has
        already moved the cache-wide calc_state/scene_geometry_state forward
        by the time reflectance runs."""
        entry = self.surface_cache.get(surface_id)
        if entry is None:
            return True
        if entry.form_factors is None:
            return True  # released to save memory; see release_form_factors
        if entry.zone_calc_state != zone_calc_state:
            return True
        if entry.scene_geometry_state != scene_geometry_state:
            return True  # some surface moved → occlusion changed
        if entry.surface_calc_state != surface_calc_state:
            return True
        return False

    def needs_surface_update(self, surface_id, surface_update_state, zone_update_state):
        """Check if reflected values need recomputing (surface incidence or
        the zone's view filters changed)."""
        entry = self.surface_cache.get(surface_id)
        if entry is None:
            return True
        if entry.surface_update_state != surface_update_state:
            return True
        if entry.zone_update_state != zone_update_state:
            return True
        return False

    def base_values(self, lamp_id):
        """convenience attribute for fetching lamp base values"""
        entry = self.lamp_cache.get(lamp_id)
        if entry is not None:
            return entry.base_values
        return None

    def values(self, lamp_id):
        """convenience attribute for fetching lamp values"""
        entry = self.lamp_cache.get(lamp_id)
        if entry is not None:
            return entry.values
        return None

    def direct_by_kind(self):
        """{light kind: the direct values of the cached lamps of that kind,
        summed}."""
        result = {}
        for lamp_id, entry in self.lamp_cache.items():
            if entry.values is None:
                continue
            kind = self.lamp_kinds.get(lamp_id)
            result[kind] = result[kind] + entry.values if kind in result else entry.values
        return result

    def values_by_lamp(self):
        """Each cached lamp's values at every point, its share of the
        reflected light included.

        Reflected light is tracked per kind of light (see light_kind), so a
        lamp that is the only one of its kind gets exactly its own. Lamps of
        the same kind share that kind's reflected light: at each point in
        the proportions of their direct light there, and where none of it
        reaches, in the proportions of their direct light over the zone.
        """
        direct = {
            lamp_id: entry.values
            for lamp_id, entry in self.lamp_cache.items()
            if entry.values is not None
        }
        if not self.reflected_by_kind or not direct:
            return direct
        result = {}
        for kind, reflected in self.reflected_by_kind.items():
            lamps = [k for k in direct if self.lamp_kinds.get(k) == kind]
            if not lamps:
                continue
            reflected = np.asarray(reflected, dtype=float).reshape(-1)
            values = {k: np.asarray(direct[k], dtype=float) for k in lamps}
            total = sum(v.reshape(-1) for v in values.values())
            grand = total.sum()
            for lamp_id, v in values.items():
                overall = v.sum() / grand if grand > 0 else 1 / len(lamps)
                share = np.divide(
                    v.reshape(-1), total,
                    out=np.full(total.shape, overall), where=total > 0,
                )
                result[lamp_id] = v + (reflected * share).reshape(v.shape)
        # lamps whose kind has no reflected light keep their direct values
        return {k: result.get(k, direct[k]) for k in direct}

    def by_wavelength(self, lamps, reduce=None):
        """Return {wavelength: summed values} for cached lamps, reflected
        light included (see values_by_lamp).

        If reduce is given (e.g. np.mean, np.max), apply it to each
        wavelength's summed array before returning.
        """
        result = {}
        by_lamp = self.values_by_lamp()
        for key, lamp in lamps.items():
            values = by_lamp.get(key)
            if values is None:
                continue
            if lamp.wavelength is None:
                msg = (
                    f"{lamp.name} ({key}) has an undefined wavelength. "
                    f"Its contribution will not be counted."
                )
                warnings.warn(msg, stacklevel=2)
                continue
            wv = lamp.wavelength
            if wv in result:
                result[wv] = result[wv] + values
            else:
                result[wv] = values.copy()
        if reduce is not None:
            result = {wv: reduce(vals) for wv, vals in result.items()}
        return result


class LightingCalculator:
    """
    Performs all computations for a calculation zone: direct irradiance,
    occlusion, and reflected contributions.
    """

    def __init__(self):
        self.cache = ZoneCache()

    def compute(self, lamps, zv, surfaces=None, enable_occlusion=True, hard=False):
        """
        Calculate and return direct irradiance values at all coordinate points.
        """

        if len(lamps) == 0:
            self.cache = ZoneCache()
            return np.zeros(zv.num_points, dtype="float32")

        occluders = surfaces if enable_occlusion else None

        # Direct values depend on which surfaces occlude the lamp→point rays, so
        # a change in the occluder set (an object added, moved, disabled or
        # removed, or occlusion switched on/off) invalidates every lamp entry,
        # not just the ones whose own state changed.
        scene_geo = None
        if occluders:
            scene_geo = tuple(s.calc_state for s in occluders.values())
        occluders_changed = scene_geo != self.cache.scene_geometry_state

        lamp_cache = {}
        for lamp_id, lamp in lamps.items():
            # potentially expensive
            base_values = self.calculate_lamp(
                lamp, zv, surfaces=occluders, hard=hard or occluders_changed
            )
            # always cheap
            values = self.apply_filters(lamp, base_values.copy(), zv)
            lamp_cache[lamp_id] = LampCacheEntry(
                base_values=base_values,
                values=values,
                calc_state=lamp.calc_state,
                update_state=lamp.update_state,
            )

        # update cache (scene_geo doubles as the reflectance occlusion key)
        self.cache = ZoneCache(
            lamp_cache=lamp_cache,
            surface_cache=self.cache.surface_cache,  # preserve across compute calls
            calc_state=zv.calc_state,
            update_state=zv.update_state,
            scene_geometry_state=scene_geo,
            lamp_kinds={lamp_id: light_kind(lamp) for lamp_id, lamp in lamps.items()},
        )

        # sum across lamp values
        return self.aggregate(lamps, zv)

    def release_form_factors(self):
        """Drop the cached surface→zone form factors, keeping the reflected
        values. They are the bulk of a calculated zone's memory (a volume
        zone's run to hundreds of MB) and are recomputed on the next
        calculation, at about a fifth of its cost."""
        if not self.cache.surface_cache:
            return
        self.cache = replace(
            self.cache,
            surface_cache={
                k: replace(entry, form_factors=None)
                for k, entry in self.cache.surface_cache.items()
            },
        )

    def compute_reflectance(self, surfaces, zv, enable_occlusion=True, hard=False):
        """Compute total reflected contribution from all surfaces to a zone."""
        if not surfaces:
            return np.zeros(zv.num_points, dtype="float32")

        scene_geo = self.cache.scene_geometry_state

        surface_cache = {}
        by_kind = {}

        for surface_id, surface in surfaces.items():
            if surface.R == 0 or surface.plane.values is None:
                continue

            RECALC = self.cache.needs_surface_recalc(
                surface_id, surface.calc_state, zv.calc_state, scene_geo
            ) or hard
            UPDATE = self.cache.needs_surface_update(
                surface_id, surface.update_state, zv.update_state
            ) or RECALC

            if RECALC:
                form_factors = surface._calculate_coordinates(zv)
                if enable_occlusion:
                    form_factors = _apply_transmission(form_factors, surface, surface_id, zv, surfaces)
            else:
                entry = self.cache.surface_cache[surface_id]
                form_factors = entry.form_factors

            if UPDATE:
                values = surface._calculate_values(form_factors, zv)
            else:
                values = self.cache.surface_cache[surface_id].values

            surface_cache[surface_id] = SurfaceCacheEntry(
                form_factors=form_factors,
                values=values,
                surface_calc_state=surface.calc_state,
                surface_update_state=surface.update_state,
                zone_calc_state=zv.calc_state,
                zone_update_state=zv.update_state,
                scene_geometry_state=scene_geo,
            )

            # the light of each kind is carried separately through the bounce
            for kind, kind_values in values.items():
                bounced = (kind_values * surface.R).astype("float32")
                by_kind[kind] = by_kind[kind] + bounced if kind in by_kind else bounced

        total = np.zeros(zv.num_points, dtype="float32")
        for bounced in by_kind.values():
            total += bounced
        # update cache with new surface entries
        self.cache = ZoneCache(
            lamp_cache=self.cache.lamp_cache,
            surface_cache=surface_cache,
            calc_state=self.cache.calc_state,
            update_state=self.cache.update_state,
            scene_geometry_state=scene_geo,
            lamp_kinds=self.cache.lamp_kinds,
            reflected_by_kind=by_kind,
        )

        return total

    def _to_meters(self, R, lamp):
        """Convert distance array to meters for inverse-square calculation."""
        if lamp.surface.units != LengthUnits.METERS:
            # convert_units returns a bare scalar for a single value, and
            # np.array(scalar) is 0-d — atleast_1d keeps single-point zones
            # (e.g. CalcPoint) indexable by np.where downstream.
            return np.atleast_1d(
                np.array(convert_units(lamp.surface.units, "meters", *R))
            )
        return R

    def _irradiance_at(self, lamp, coords):
        """Compute raw irradiance at arbitrary coordinates for a single lamp."""
        rel_coords = coords - lamp.surface.position
        Theta, Phi, R = lamp.transform_to_lamp(rel_coords, which="polar")
        R = self._to_meters(R, lamp)
        phot = lamp.ies.photometry.interpolated()
        values = phot.get_intensity(Theta, Phi) / R ** 2

        if lamp.nearfield:
            phot_dist_m = float(self._to_meters(
                np.array([lamp.surface.photometric_distance]), lamp
            ).ravel()[0])
            near_idx = np.where(R < phot_dist_m)
            if len(near_idx[0]) > 0:
                values[near_idx] = 0
                points = lamp.surface.surface_points
                imap = lamp.surface.intensity_map.reshape(-1)
                n_src = len(points)
                for point, mult in zip(points, imap):
                    rel = coords - point
                    Th, Ph, Rn = lamp.transform_to_lamp(rel, which="polar")
                    Rn_m = self._to_meters(Rn[near_idx], lamp)
                    nv = phot.get_intensity(Th[near_idx], Ph[near_idx]) / Rn_m ** 2
                    values[near_idx] += nv * mult / n_src

        return values, R

    def _cell_average_near_lamp(self, lamp, values, zv, R):
        """
        Replace near-lamp point-samples with median of cell sub-samples.
        NOTE: This is an improvement over Visual, which does not do any management of
        source-to-course-point blowups; which makes sense since Visual is rarely used
        with the average room fluence rate volume, where this fix actually matters.
        This note is here to clarify that because of this patch, guv-calcs outputs for
        fluence rate will often be lower compared to Visual--however, we currently believe
        that the guv-calcs solution is correct.
        """
        spacings = []
        for axis in range(3):
            u = np.unique(zv.coords[:, axis])
            if len(u) > 1:
                spacings.append(np.min(np.diff(u)))
        if not spacings:
            return values
        min_spacing = min(spacings)
        min_spacing_m = float(self._to_meters(
            np.array([min_spacing]), lamp
        ).ravel()[0])

        close_idx = np.where(R < min_spacing_m)[0]
        if len(close_idx) == 0:
            return values

        # Generate sub-sample offsets within each cell (5 per active dimension)
        n_sub = 5
        offset_arrays = []
        for axis in range(3):
            u = np.unique(zv.coords[:, axis])
            if len(u) > 1:
                s = np.min(np.diff(u))
                offset_arrays.append(
                    np.linspace(-s / 2, s / 2, n_sub, endpoint=False) + s / (2 * n_sub)
                )
            else:
                offset_arrays.append(np.array([0.0]))

        grids = np.meshgrid(*offset_arrays, indexing='ij')
        sub_offsets = np.column_stack([g.ravel() for g in grids])

        for idx in close_idx:
            sub_coords = zv.coords[idx] + sub_offsets
            sub_vals, _ = self._irradiance_at(lamp, sub_coords)
            valid = np.isfinite(sub_vals)
            if np.any(valid):
                values[idx] = np.median(sub_vals[valid])

        return values

    def calculate_lamp(self, lamp, zv, surfaces=None, hard=False):
        """Calculate the zone values for a single lamp."""

        RECALC = self.cache.needs_recalc(
            calc_state=zv.calc_state,
            lamp_id=lamp.lamp_id,
            lamp_calc_state=lamp.calc_state,
        )
        if hard or RECALC:
            values, R = self._irradiance_at(lamp, zv.coords)

            # Cell-average near-lamp points to prevent grid-alignment spikes
            values = self._cell_average_near_lamp(lamp, values, zv, R)

            # apply occlusion from room surfaces
            # use all surface points as sources for soft (penumbral) shadows
            if surfaces:
                source_pts = lamp.surface.surface_points
                if source_pts.ndim == 1:
                    source_pts = source_pts[None, :]
                transmission = compute_transmission(
                    source_pts, zv.coords, surfaces
                )
                avg_transmission = transmission.mean(axis=0)
                values *= avg_transmission.reshape(values.shape)

            if any(~np.isfinite(values)):  # mask any nans and infs near light source
                values = np.ma.masked_invalid(values)

            return values.astype("float32")
        # if no recalculation required use cached version
        return self.cache.base_values(lamp.lamp_id)

    def apply_filters(self, lamp, values, zv):
        """
        update the values of a single lamp based on the calc zone properties,
        but which don't require a full recalculation
        """

        if not zv.is_volume():
            if zv.has_view_mode():
                theta, elevation, azimuth = _compute_view_angles(lamp, zv)
                values = apply_plane_filters(values, theta, zv, elevation, azimuth)
            else:
                rel_coords = zv.coords - lamp.surface.position
                x, y, z = (rel_coords @ zv.basis).T
                r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
                theta = np.arccos(-z / r)
                values = apply_plane_filters(values, theta, zv)

        # TODO: This should maybe actually be in Lamp/Photometry
        values = values * lamp.intensity_units.factor

        return values.reshape(*zv.num_points)

    def aggregate(self, lamps, zv):
        """sum across lamp_values"""

        lamp_values = [self.cache.values(lamp_id) for lamp_id in lamps.keys()]

        if not zv.is_volume() and zv.fov_horiz < 360 and len(lamps) > 1 and not zv.has_view_mode():
            base_values = self.calculate_horizontal_fov(lamps, lamp_values, zv)
        else:
            base_values = sum(lamp_values)
        return base_values.reshape(*zv.num_points).astype("float32")

    def calculate_horizontal_fov(self, lamps, lamp_values, zv):
        """
        Vectorized function to compute the largest possible value for all lamps
        within a horizontal view field.
        """

        # Compute relative coordinates: Shape (num_points, num_lamps, 3)
        lamp_positions = np.array([lamp.surface.position for lamp in lamps.values()])
        rel_coords = zv.coords[:, None, :] - lamp_positions[None, :, :]
        rel_coords = rel_coords @ zv.basis

        # Calculate horizontal angles (in degrees)
        angles = np.degrees(np.arctan2(rel_coords[..., 1], rel_coords[..., 0]))
        angles = angles % 360  # Wrap; Shape (N, M)
        angles = angles[:, :, None]  # Expand; Shape (N, M, 1)

        # Compute pairwise angular differences for all rows
        diffs = np.abs(angles - angles.transpose(0, 2, 1))
        diffs = np.minimum(diffs, 360 - diffs)  # Wrap angular differences to [0, 180]

        # Create the adjacency mask for each pair within 180 degrees
        adjacency = diffs <= zv.fov_horiz / 2  # Shape (N, M, M)

        # current values to be transformed
        values = np.array([val.reshape(-1) for val in lamp_values]).T
        # Sum the values for all connected components (using the adjacency mask)
        value_sums = adjacency @ values[:, :, None]  # Shape (N, M, 1)
        # Remove the last singleton dimension,
        value_sums = value_sums.squeeze(-1)  # Shape (N, M)

        return np.max(value_sums, axis=1)  # Shape (N,)


# Transient memory budget for one chunk of a surface→zone computation. The
# chunk loops size their surface-point slices so that the float64
# intermediates (several arrays of (rows, zone points) entries) stay under
# this, whatever the surface resolution. Before chunking, one 25x25 surface
# against a 25^3 volume needed ~1.1 GB of temporaries for a 39 MB result.
_CHUNK_BYTES = 48 * 2**20


def _chunk_rows(n_rows, n_cols, bytes_per_entry):
    """Yield row slices of an (n_rows, n_cols) computation whose
    intermediates, at bytes_per_entry each, fit in _CHUNK_BYTES."""
    rows = max(1, int(_CHUNK_BYTES // max(1, n_cols * bytes_per_entry)))
    for start in range(0, n_rows, rows):
        yield slice(start, min(start + rows, n_rows))


# Bytes of ray-test intermediates per (surface point, zone point) pair in
# compute_transmission: the float64 transmission, the hit test's (rows, Z, 3)
# direction and hit-point arrays and its boolean masks.
_TRANSMISSION_BYTES_PER_ENTRY = 128


def _apply_transmission(form_factors, surface, surface_id, zv, surfaces):
    """The (surface grid, zone grid) form factors scaled by the transmission
    of the other surfaces along each surface point → zone point ray (in
    place where the array allows). Done in chunks of surface points: the ray
    tests build several float64 (rows, Z, 3) arrays per occluder."""
    sources = surface.plane.coords.reshape(-1, 3)
    targets = zv.coords.reshape(-1, 3)
    flat = form_factors.reshape(sources.shape[0], targets.shape[0])
    for rows in _chunk_rows(*flat.shape, bytes_per_entry=_TRANSMISSION_BYTES_PER_ENTRY):
        transmission = compute_transmission(
            sources[rows], targets, surfaces, exclude=surface_id
        )
        flat[rows] *= transmission.astype("float32")
    return flat.reshape(form_factors.shape)


# reused in reflectance.py
def apply_plane_filters(values, theta, zv, elevation=None, azimuth=None):
    """apply angular view filters to a plane or point"""
    if not zv.is_volume():
        # apply normals/directions — shared weighting (same code, different theta)
        if zv.use_normal:
            values[theta > np.pi / 2] = 0

        # apply vertical/horizontal irradiances
        if zv.vert:
            values *= np.sin(theta)
        if zv.horiz:
            values *= abs(np.cos(theta))

        # FOV — branches on mode
        if elevation is not None and azimuth is not None:
            # View mode: rectangular FOV centered on view direction
            if zv.fov_vert < 180:
                values[np.abs(elevation) > np.radians(zv.fov_vert / 2)] = 0
            if zv.fov_horiz < 360:
                values[np.abs(azimuth) > np.radians(zv.fov_horiz / 2)] = 0
        else:
            # Normal mode: FOV centered on horizontal (existing)
            if zv.fov_vert < 180:
                values[theta < (np.pi / 2 - np.radians(zv.fov_vert / 2))] = 0
                values[theta > (np.pi / 2 + np.radians(zv.fov_vert / 2))] = 0
            # fov_horiz handled at aggregation time (worst-case search)
        return values
    else:
        return values


def _compute_view_angles(lamp, zv):
    """Compute theta, elevation, and azimuth of a lamp for view mode.

    Returns (theta, elevation, azimuth) arrays, all shape (N,).
    """
    lamp_pos = np.asarray(lamp.surface.position, dtype="float64")
    return view_angles(lamp_pos - zv.coords, zv.compute_view_normals())


# reused in reflectance.py
def view_angles(to_source, forward):
    """Angles of incoming light relative to a view direction.

    to_source: (..., 3) vectors from each point toward the light source
    forward: (..., 3) unit view directions, broadcastable against to_source

    Returns (theta, elevation, azimuth):
    theta: angle between the incoming light and the view direction
    elevation: angle above/below the view plane
    azimuth: angle left/right of the view direction
    """
    dist = np.linalg.norm(to_source, axis=-1, keepdims=True)
    dist = np.where(dist < 1e-12, 1.0, dist)
    to_source = to_source / dist

    cos_theta = np.clip(np.sum(to_source * forward, axis=-1), -1.0, 1.0)
    theta = np.arccos(cos_theta)

    # Build the view frame: forward, right, up
    world_up = np.array([0.0, 0.0, 1.0])
    right = np.cross(forward, world_up)
    right_norm = np.linalg.norm(right, axis=-1, keepdims=True)
    # Fallback for forward parallel to world_up
    parallel = right_norm[..., 0] < 1e-6
    if np.any(parallel):
        fallback_up = np.array([0.0, 1.0, 0.0])
        right = np.where(parallel[..., None], np.cross(forward, fallback_up), right)
        right_norm = np.linalg.norm(right, axis=-1, keepdims=True)
    right = right / right_norm

    up = np.cross(right, forward)  # already normalized (cross of two unit vectors at 90°)

    # Project into the view frame
    fwd_component = np.sum(to_source * forward, axis=-1)
    right_component = np.sum(to_source * right, axis=-1)
    up_component = np.sum(to_source * up, axis=-1)

    # Elevation: angle above/below the forward-right plane
    horiz_dist = np.sqrt(fwd_component ** 2 + right_component ** 2)
    elevation = np.arctan2(up_component, horiz_dist)

    # Azimuth: angle left/right of forward in the forward-right plane
    azimuth = np.arctan2(right_component, fwd_component)

    return theta, elevation, azimuth
