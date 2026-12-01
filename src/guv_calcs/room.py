import warnings
import copy
from math import prod
import numpy as np
from collections.abc import Iterable
from matplotlib import colormaps
from .lamp import Lamp, LampPlacer, obstacle_footprints
from .calc_zone import CalcPlane, CalcPoint, CalcVol, CalcZone
from .room_plotter import RoomPlotter
from .geometry import RoomDimensions
from .geometry import Polygon2D
from .reflectance import ReflectanceManager, Surface, init_room_surfaces
from .io import parse_guv_file, save_room_data, export_room_zip, generate_report, get_version
from pathlib import Path
from .safety import PhotStandard, check_lamps, SafetyCheckResult
from .standard_zones import create_standard_zones, WHOLE_ROOM_FLUENCE, STANDARD_ZONE_IDS
from .units import LengthUnits, convert_length
from .efficacy import InactivationData
from .scene_registry import LampRegistry, ZoneRegistry, SurfaceRegistry, ObjectRegistry
from .object import Object
from ._serialization import init_from_dict, migrate_room_dict
from . import performance
from .ashrae241 import Ashrae241Inputs, Ashrae241Result, evaluate as evaluate_ashrae241

DEFAULT_DIMS = {}
for member in list(LengthUnits):
    base = (6.0, 4.0, 2.7)  # meters
    DEFAULT_DIMS[member] = convert_length("meters", member, *base, sigfigs=0)

_CARDINAL_WALL_IDS = ("south", "east", "north", "west")


def _is_room_wall_id(key: str) -> bool:
    """True for surface keys that name a room wall (cardinal or ``wall_N``)."""
    if key in _CARDINAL_WALL_IDS:
        return True
    return key.startswith("wall_") and key[5:].isdigit()


class Room:
    """
    Represents a room containing lamps and calculation zones.

    The room is defined by its dimensions and can contain multiple lamps and
    different calculation zones for evaluating lighting conditions and other
    characteristics.
    """

    def __init__(
        self,
        room_id: str = None,
        name: str = None,
        x: "float | tuple[float, float] | list[float]" = None,
        y: "float | tuple[float, float] | list[float]" = None,
        z: "float | tuple[float, float] | list[float]" = None,
        polygon: "Polygon2D | list[tuple[float, float]]" = None,
        origin: "tuple[float, float] | None" = None,
        units: str = "meters",
        standard: str = "ANSI IES RP 27.1-22 (ACGIH Limits)",
        enable_reflectance: bool = True,
        reflectance_max_num_passes: int = 100,
        reflectance_threshold: float = 0.02,
        air_changes: float = 1.0,
        ozone_decay_constant: float = 2.7,
        precision: int = 1,
        colormap: str = "plasma",
        on_collision: str = "increment",  # error | increment | overwrite
        ashrae241: "Ashrae241Inputs | dict | None" = None,
    ):

        ### Identity
        self._room_id = room_id or "Room"
        self.name = str(self._room_id) if name is None else str(name)

        ### Dimensions — always polygon-based internally
        units = LengthUnits.from_any(units)

        if polygon is not None:
            if not isinstance(polygon, Polygon2D):
                polygon = Polygon2D(vertices=tuple(tuple(v) for v in polygon))
            self._explicit_polygon = True
        else:
            # Normalize x/y: scalar → (0, val), tuple/list → (min, max)
            def _parse_range(val, default):
                if val is None:
                    return (0.0, float(default))
                if isinstance(val, (tuple, list)):
                    return (float(val[0]), float(val[1]))
                return (0.0, float(val))

            x1, x2 = _parse_range(x, DEFAULT_DIMS[units][0])
            y1, y2 = _parse_range(y, DEFAULT_DIMS[units][1])
            # origin places the rectangle's minimum corner; (0, 0) by default
            if origin is not None:
                ox, oy = float(origin[0]), float(origin[1])
                x1, x2, y1, y2 = x1 + ox, x2 + ox, y1 + oy, y2 + oy
            polygon = Polygon2D(vertices=(
                (x1, y1), (x2, y1), (x2, y2), (x1, y2)
            ))
            self._explicit_polygon = False

        # Normalize z: scalar → height, tuple/list → (z_min, z_max) → height = max - min
        if z is None:
            z_val = DEFAULT_DIMS[units][2]
        elif isinstance(z, (tuple, list)):
            z_val = float(z[1]) - float(z[0])
        else:
            z_val = float(z)

        self.dim = RoomDimensions(
            polygon=polygon,
            z=z_val,
            units=units,
        )

        ### Registries — owned directly, no Scene intermediary
        self.colormap = colormap
        self.on_collision = on_collision

        dims_getter = lambda: self.dim
        self.lamps = LampRegistry(dims=dims_getter, on_collision=on_collision)
        self.calc_zones = ZoneRegistry(
            dims=dims_getter, on_collision=on_collision, fit=self._fit_standard_zone,
        )
        self.surfaces = SurfaceRegistry(dims=dims_getter, on_collision=on_collision)
        self.objects = ObjectRegistry(dims=dims_getter, on_collision=on_collision)

        # May be overridden if loaded serially
        self._init_standard_surfaces()

        ### Misc flags
        self._standard = PhotStandard.from_any(standard)
        self.air_changes = air_changes
        self.ozone_decay_constant = ozone_decay_constant
        self.precision = precision
        if isinstance(ashrae241, dict):
            ashrae241 = Ashrae241Inputs.from_dict(ashrae241)
        self.ashrae241 = ashrae241

        ### Reflectance
        self.ref_manager = ReflectanceManager(
            max_num_passes=reflectance_max_num_passes,
            threshold=reflectance_threshold,
            enabled=enable_reflectance,
        )

        ### Plotting
        self._plotter = RoomPlotter(self)

        self.calc_state = {}
        self.update_state = {}

    def __deepcopy__(self, memo):
        """Deep copy with proper rebinding of registry lambdas."""
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result

        for k, v in self.__dict__.items():
            setattr(result, k, copy.deepcopy(v, memo))

        # Rebind registry lambdas to point to the new instance's dim
        result.lamps.dims = lambda: result.dim
        result.calc_zones.dims = lambda: result.dim
        result.calc_zones.fit = result._fit_standard_zone
        result.surfaces.dims = lambda: result.dim
        result.objects.dims = lambda: result.dim

        return result

    def __eq__(self, other):
        if not isinstance(other, Room):
            return NotImplemented

        if self.lamps != other.lamps:
            return False

        for lamp_id in self.lamps.keys():
            if self.lamps[lamp_id] != other.lamps[lamp_id]:
                return False

        return self.to_dict() == other.to_dict()

    def __repr__(self):
        if self.is_polygon:
            dim_str = f"polygon={self.polygon.n_vertices} vertices, z={self.dim.z}"
        else:
            dim_str = f"x={self.dim.x}, y={self.dim.y}, z={self.dim.z}"
        reflectances = {k: v.R for k, v in self.surfaces.items()}
        return (
            f"Room(room_id='{self._room_id}', {dim_str}, "
            f"units='{self.units}', lamps={[k for k,v in self.lamps.items()]}, "
            f"calc_zones={[k for k,v in self.calc_zones.items()]}), "
            f"enable_reflectance={self.ref_manager.enabled}, "
            f"reflectances={reflectances}"
        )

    @property
    def room_id(self) -> str:
        return self._room_id

    @property
    def id(self) -> str:
        return self._room_id

    def _assign_id(self, value: str) -> None:
        """Used by RoomRegistry to set the resolved ID."""
        self._room_id = value

    def copy(self):
        return copy.deepcopy(self)

    def save(self, fname=None):
        """Save all relevant parameters to a json file."""
        return save_room_data(self, fname)

    def to_dict(self):
        data = {}
        data["room_id"] = self._room_id
        data["name"] = self.name
        if self.is_polygon:
            data["polygon"] = self.polygon.to_dict()
        else:
            bb = self.dim.polygon.bounding_box
            if bb[0] == 0.0 and bb[1] == 0.0:
                data["x"] = self.dim.x
                data["y"] = self.dim.y
            else:
                data["x"] = [bb[0], bb[2]]
                data["y"] = [bb[1], bb[3]]
        data["z"] = self.dim.z
        data["units"] = self.units

        data["enable_reflectance"] = self.ref_manager.enabled
        data["reflectance_max_num_passes"] = self.ref_manager.max_num_passes
        data["reflectance_threshold"] = self.ref_manager.threshold

        data["standard"] = self.standard
        data["air_changes"] = self.air_changes
        data["ozone_decay_constant"] = self.ozone_decay_constant
        data["precision"] = self.precision
        data["on_collision"] = self.on_collision
        data["colormap"] = self.colormap
        data["ashrae241"] = self.ashrae241.to_dict() if self.ashrae241 else None

        dct = self.__dict__.copy()
        data["surfaces"] = {
            k: {"R": v.R, "T": v.T,
                "x_spacing": v.plane.x_spacing, "y_spacing": v.plane.y_spacing}
            for k, v in dct["surfaces"].items()
        }
        data["lamps"] = {k: v.to_dict() for k, v in dct["lamps"].items()}
        data["calc_zones"] = {k: v.to_dict() for k, v in dct["calc_zones"].items()}
        data["objects"] = {k: v.to_dict() for k, v in dct["objects"].items()}
        return data

    @classmethod
    def load(cls, filedata):
        """Load a room from a .guv file, JSON string, or dict."""
        load_data = parse_guv_file(filedata)

        saved_version = load_data.get("guv-calcs_version", "0.0.0")
        current_version = get_version(Path(__file__).parent / "_version.py")
        if saved_version != current_version:
            warnings.warn(
                f"File was saved with guv-calcs {saved_version}, "
                f"current version is {current_version}"
            )

        room_dict = load_data.get("data", load_data)

        # Project-format files nest room data under "rooms" — extract the first room
        if load_data.get("format") == "project" or "rooms" in room_dict:
            rooms = room_dict.get("rooms", {})
            if not rooms:
                raise ValueError("Project file contains no rooms")
            room_dict = next(iter(rooms.values()))

        room_dict = migrate_room_dict(room_dict, saved_version)

        return cls.from_dict(room_dict)
        
    @classmethod
    def from_file(cls, filedata):
        """alias for load"""
        return cls.load(filedata)

    @classmethod
    def from_dict(cls, data: dict):
        """Recreate a room from a dict."""

        # Handle polygon deserialization
        init_data = dict(data)
        if "polygon" in init_data and init_data["polygon"] is not None:
            init_data["polygon"] = Polygon2D.from_dict(init_data["polygon"])

        room = init_from_dict(cls, init_data)

        surface_data = data.get("surfaces", {})
        if surface_data:
            reflectances = {k: v.get("R", 0.0) for k, v in surface_data.items()}
            transmittances = {k: v.get("T", 0.0) for k, v in surface_data.items()}
            x_spacings = {k: v.get("x_spacing") for k, v in surface_data.items()}
            y_spacings = {k: v.get("y_spacing") for k, v in surface_data.items()}
            room._init_standard_surfaces(
                reflectances=reflectances,
                transmittances=transmittances,
                x_spacings=x_spacings,
                y_spacings=y_spacings,
            )

        for lampid, lamp in data.get("lamps", {}).items():
            room.add_lamp(Lamp.from_dict(lamp))

        zone_types = {"Point": CalcPoint, "Plane": CalcPlane, "Volume": CalcVol}
        standard_types = {z.zone_id: type(z) for z in create_standard_zones(room.standard, room.dim)}
        for zoneid, zone in data.get("calc_zones", {}).items():
            if zone["calctype"] not in zone_types:
                continue
            zone = zone_types[zone["calctype"]].from_dict(zone)
            reserved = standard_types.get(zone.zone_id)
            if reserved is not None and type(zone) is not reserved:
                # a reserved id holding some other kind of zone: keep the zone
                new_id = room.calc_zones._unique_id(f"{zone.zone_id}-{zone.calctype}")
                warnings.warn(
                    f"{zone.zone_id} is reserved for the room's standard "
                    f"{reserved.__name__}; the saved {type(zone).__name__} "
                    f"was loaded as {new_id}"
                )
                zone._assign_id(new_id)
            if reserved is None or zone.zone_id not in standard_types:
                room.add_calc_zone(zone)
                continue
            # a standard zone is fitted to the room as it is added; say so
            # when that changes what the file had (to within a centimeter)
            saved_coords, saved_mode = zone.coords, getattr(zone, "calc_mode", None)
            room.add_calc_zone(zone)
            tol = convert_length(LengthUnits.METERS, room.dim.units, 0.01)
            changed = []
            if (saved_coords.shape != zone.coords.shape
                    or np.abs(saved_coords - zone.coords).max() > tol):
                changed.append("extents or height")
            if saved_mode != getattr(zone, "calc_mode", None):
                changed.append("calculation mode")
            if changed:
                warnings.warn(
                    f"{zone.zone_id} was saved with a different {' and '.join(changed)}; "
                    "it now follows the room's floor plan and safety standard"
                )

        for obj_id, obj_data in data.get("objects", {}).items():
            room.add_object(Object.from_dict(obj_data))

        return room

    def export_zip(
        self,
        fname=None,
        include_plots=False,
        include_lamp_files=False,
        include_lamp_plots=False,
        include_report=False,
        plot_kwargs=None,
        contour_kwargs=None,
    ):
        """Write the project file and all results files to a zip file.

        `plot_kwargs` maps a plane's zone id to extra `plot_plane` arguments;
        `contour_kwargs` maps one to `plot_contours` arguments, for a contour
        plot beside its heatmap.
        """
        return export_room_zip(
            self,
            fname=fname,
            include_plots=include_plots,
            include_lamp_files=include_lamp_files,
            include_lamp_plots=include_lamp_plots,
            include_report=include_report,
            plot_kwargs=plot_kwargs,
            contour_kwargs=contour_kwargs,
        )

    def generate_report(self, fname=None):
        """Generate a csv report of all the room's contents and zone statistics."""
        return generate_report(self, fname)

    def get_calc_state(self):
        """Return hashed calc state per category.

        Returns a dict with:
        - "lamps": single hash of all valid (enabled, with photometry) lamp calc states
        - "calc_zones": dict of {zone_id: hash} for each enabled zone
        - "reflectance": hash of reflectance manager calc state

        Hash values are ints (consistent within a process lifetime).
        Per-zone hashes enable granular staleness detection on the frontend.
        """
        # Only lamps that calculate() actually uses (enabled AND with photometry)
        # contribute — a bare lamp can't change any result, so it must not
        # mark the room stale.
        lamp_state = {}
        for key, lamp in self.lamps.valid().items():
            lamp_state[key] = hash(lamp.calc_state)

        zone_state = {}
        for key, zone in self.calc_zones.items():
            if zone.enabled:
                zone_state[key] = hash(zone.calc_state)

        object_state = {}
        for key, obj in self.objects.items():
            if obj.enabled:
                object_state[key] = hash(obj.calc_state)

        return {
            "lamps": hash(tuple(sorted(lamp_state.items()))),
            "calc_zones": zone_state,
            "reflectance": hash(self.ref_manager.calc_state + self.surfaces.calc_state),
            "objects": hash(tuple(sorted(object_state.items()))),
        }

    def get_update_state(self):
        """Return hashed update state per category.

        Returns a dict with:
        - "lamps": single hash of all valid (enabled, with photometry) lamp update states
        - "calc_zones": dict of {zone_id: hash} for each zone
        - "reflectance": hash of reflectance/units state

        These capture state that should NOT trigger recalculation, only an update.
        """
        # Same predicate as get_calc_state: a lamp that contributes no values
        # has nothing to update either.
        lamp_state = {}
        for key, lamp in self.lamps.valid().items():
            lamp_state[key] = hash(lamp.update_state)

        zone_state = {}
        for key, zone in self.calc_zones.items():
            zone_state[key] = hash(zone.update_state)

        ref_state = (
            tuple(v.R for v in self.surfaces.values()),
            self.units,
        )

        return {
            "lamps": hash(tuple(sorted(lamp_state.items()))),
            "calc_zones": zone_state,
            "reflectance": hash(ref_state),
        }

    @property
    def recalculate_incidence(self) -> bool:
        """True if incident reflections need recalculation."""
        new_calc_state = self.get_calc_state()
        new_update_state = self.get_update_state()
        LAMP_RECALC = self.calc_state.get("lamps") != new_calc_state.get("lamps")
        REF_RECALC = self.calc_state.get("reflectance") != new_calc_state.get(
            "reflectance"
        )
        REF_UPDATE = self.update_state.get("reflectance") != new_update_state.get(
            "reflectance"
        )
        OBJ_RECALC = self.calc_state.get("objects") != new_calc_state.get("objects")
        # a lamp's kind of light (wavelength, spectrum) decides which light
        # its share of the bounces is carried with
        LAMP_UPDATE = self.update_state.get("lamps") != new_update_state.get("lamps")
        return LAMP_RECALC or REF_RECALC or REF_UPDATE or OBJ_RECALC or LAMP_UPDATE

    # --------------------- Misc flags -----------------------

    @property
    def standard(self):
        return self._standard

    @standard.setter
    def standard(self, value):
        self._standard = PhotStandard.from_any(value)
        self._sync_standard_zones()

    def set_standard(self, standard):
        """Update the photobiological safety standard the Room is subject to."""
        self.standard = standard
        return self

    # --------------------- Reflectance ----------------------

    def enable_reflectance(self, val):
        """Enable/disable reflectance."""
        self.ref_manager.enabled = val
        return self

    def _apply_to_surfaces(self, method_name, wall_id=None, **kwargs):
        """Apply a method to one or all surfaces."""
        keys = self.surfaces.keys()
        if wall_id is None:
            for wall in keys:
                getattr(self.surfaces[wall], method_name)(**kwargs)
        else:
            if wall_id not in keys:
                raise KeyError(f"wall_id must be in {keys}")
            getattr(self.surfaces[wall_id], method_name)(**kwargs)
        return self

    def set_reflectance(self, R, wall_id=None):
        """Set the reflectance for the reflective walls.

        If wall_id is None, the value is set for all walls.
        """
        return self._apply_to_surfaces("set_reflectance", wall_id, R=R)

    def set_reflectance_spacing(self, x_spacing=None, y_spacing=None, wall_id=None):
        """Set the spacing of the calculation points for the reflective walls."""
        return self._apply_to_surfaces("set_spacing", wall_id, x_spacing=x_spacing, y_spacing=y_spacing)

    def set_reflectance_num_points(self, num_x=None, num_y=None, wall_id=None):
        """Set the number of calculation points for the reflective walls."""
        return self._apply_to_surfaces("set_num_points", wall_id, num_x=num_x, num_y=num_y)

    def set_max_num_passes(self, max_num_passes):
        """Set the maximum number of passes for the interreflection module."""
        self.ref_manager.max_num_passes = max_num_passes
        return self

    def set_reflectance_threshold(self, reflectance_threshold):
        """Set the threshold percentage for the interreflection module."""
        self.ref_manager.threshold = reflectance_threshold
        return self

    # -------------- Dimensions and Units -----------------------

    def set_units(self, units):
        """Set room units, converting all spatial coordinates."""
        old_units = self.dim.units
        new_units = LengthUnits.from_any(units)
        if old_units == new_units:
            return self 

        # Room dimensions (polygon vertices + z). Bypasses the dim setter:
        # converting a fitted standard zone (below) already gives the fitted
        # zone, since their heights are defined in meters, and a refit would
        # discard results that are still valid
        self._dim = self.dim.with_(units=new_units)

        # Lamp positions and surface/fixture dimensions
        for lamp in self.lamps.values():
            x, y, z = convert_length(old_units, new_units, lamp.x, lamp.y, lamp.z)
            ax, ay, az = convert_length(old_units, new_units, lamp.pose.aimx, lamp.pose.aimy, lamp.pose.aimz)
            lamp.move(x=x, y=y, z=z)
            lamp.aim(x=ax, y=ay, z=az)
            lamp.set_units(new_units)

        # Zone geometry (origin, spans, spacing, polygon vertices, etc.)
        for zone in self.calc_zones.values():
            zone.convert_units(old_units, new_units)
        # Objects
        for obj in self.objects.values():
            obj.convert_units(old_units, new_units)
        # Surfaces (rebuild from new room dims, preserving reflectances)
        if self.surfaces:
            self._update_standard_surfaces()
            
        return self

    def set_dimensions(self, x=None, y=None, z=None, polygon=None):
        """Set room dimensions.

        ``x``/``y`` set the extents of an axis-aligned rectangular floor plan;
        on a polygon room this converts it back to a rectangle (the
        unspecified axis keeps its bounding-box extent). ``polygon`` replaces
        the floor plan with an explicit polygon (a ``Polygon2D`` or a list of
        ``(x, y)`` vertices). ``z`` sets the ceiling height in either case.
        Standard zones and room surfaces are rebuilt to match.
        """
        if polygon is not None and (x is not None or y is not None):
            raise ValueError("Specify either polygon or x/y, not both")
        self._update_dimensions(x=x, y=y, z=z, polygon=polygon)
        return self

    def set_polygon(self, vertices, z=None):
        """Set the floor plan to a polygon given as ``(x, y)`` vertices."""
        return self.set_dimensions(polygon=vertices, z=z)

    @property
    def dim(self) -> RoomDimensions:
        return self._dim

    @dim.setter
    def dim(self, value: RoomDimensions):
        self._dim = value
        self._sync_standard_zones()
        # planes made on a wall follow it
        for zone in self.__dict__.get("calc_zones", {}).values():
            if isinstance(zone, CalcPlane) and zone.geometry.wall_region is not None:
                zone.geometry = zone.geometry.follow_wall(value)

    @property
    def is_polygon(self) -> bool:
        """True if this is a polygon-based room."""
        return self._explicit_polygon or self.dim.is_polygon

    @property
    def polygon(self) -> "Polygon2D | None":
        """The floor polygon if this is a polygon room, else None."""
        if self.is_polygon:
            return self.dim.polygon
        return None

    @property
    def units(self) -> str:
        return self.dim.units

    @property
    def x(self) -> float:
        return self.dim.x

    @property
    def y(self) -> float:
        return self.dim.y

    @property
    def z(self) -> float:
        return self.dim.z

    @units.setter
    def units(self, value: str):
        self.set_units(value)

    @property
    def dimensions(self) -> tuple[float, float, float]:
        return (self.dim.x, self.dim.y, self.dim.z)

    @property
    def volume(self) -> float:
        return self.dim.volume

    # -------------------- Lamps, zones, surfaces ---------------------

    def lamp(self, lamp_id):
        return self.lamps[lamp_id]

    def zone(self, zone_id):
        return self.calc_zones[zone_id]

    @property
    def all_surfaces(self):
        """All surfaces for calculation: room walls + object faces."""
        merged = dict(self.surfaces)
        for obj in self.objects.values():
            if obj.enabled:
                merged.update(obj.surfaces)
        return merged

    def add(self, *args, on_collision=None):
        """Add objects to the Room (Lamp, CalcZone, Surface, Object, or iterables thereof)."""
        for obj in args:
            if isinstance(obj, Lamp):
                self.add_lamp(obj, on_collision=on_collision)
            elif isinstance(obj, CalcZone):
                self.add_calc_zone(obj, on_collision=on_collision)
            elif isinstance(obj, Object):
                self.add_object(obj, on_collision=on_collision)
            elif isinstance(obj, Surface):
                self.add_surface(obj, on_collision=on_collision)
            elif isinstance(obj, dict):
                self.add(*obj.values(), on_collision=on_collision)
            elif isinstance(obj, Iterable) and not isinstance(obj, (str, bytes)):
                self.add(*obj, on_collision=on_collision)
            else:
                msg = f"Cannot add object of type {type(obj).__name__} to Room."
                warnings.warn(msg, stacklevel=3)
        return self

    def add_lamp(self, lamp, **kwargs):
        self.lamps.add(lamp, **kwargs)
        return self

    def place_lamp(
        self,
        *args,
        on_collision=None,
        mode: str | None = None,
        tilt: float | None = None,
        max_tilt: float | None = None,
    ):
        """Position lamps using the specified placement mode."""
        offset = convert_length(LengthUnits.METERS, self.dim.units, 0.1, sigfigs=2)
        existing = [(l.position[0], l.position[1]) for l in self.lamps.values()]
        placer = self._lamp_placer(existing)

        for lamp in Lamp.resolve(*args):
            # Convert units before placement so bbox nudge sees correct dimensions
            if lamp.surface.units != self.dim.units:
                lamp.set_units(self.dim.units)
            placer.place_lamp(lamp, mode=mode, tilt=tilt, max_tilt=max_tilt, offset=offset)
            self.add_lamp(lamp, on_collision=on_collision)
        return self

    def _lamp_placer(self, existing=None) -> LampPlacer:
        """A placer for this room that keeps lamps out of, and from aiming
        through, the objects that reach up to where lamps hang."""
        lamp_z = self.dim.z - convert_length(LengthUnits.METERS, self.dim.units, 0.1)
        obstacles = obstacle_footprints(self.objects.values(), lamp_z)
        return LampPlacer.for_dims(self.dim, existing=existing, obstacles=obstacles)

    def place_lamps(self, lamps_by_mode, *, on_collision=None, tilt=None, max_tilt=None):
        """Position multiple lamps using mixed placement modes.

        Args:
            lamps_by_mode: {mode: [lamps]} dict, e.g.
                {"corner": [lamp1, lamp2], "downlight": [lamp3, lamp4]}
            on_collision: Registry collision strategy for add_lamp
            tilt: Force exact tilt angle in degrees
            max_tilt: Maximum allowed tilt angle in degrees
        """
        existing = [(l.position[0], l.position[1]) for l in self.lamps.values()]
        placer = self._lamp_placer(existing)

        resolved = {}
        for mode, lamps in lamps_by_mode.items():
            resolved[mode] = list(Lamp.resolve(*lamps))
            for lamp in resolved[mode]:
                if lamp.surface.units != self.dim.units:
                    lamp.set_units(self.dim.units)

        placer.place_lamps(resolved, tilt=tilt, max_tilt=max_tilt)

        for mode_lamps in resolved.values():
            for lamp in mode_lamps:
                self.add_lamp(lamp, on_collision=on_collision)
        return self

    def aim_lamps(self, aim_mode, *, target=None, direction=None, lamp_ids=None):
        """Aim lamps using the specified aim mode.

        Args:
            aim_mode: One of "down", "point", "direction", "centroid",
                "furthest_edge", "furthest_corner"
            target: (x, y, z) for "point" mode
            direction: (dx, dy, dz) for "direction" mode
            lamp_ids: List of lamp IDs to aim. None = all lamps.
        """
        lamps = [self.lamps[lid] for lid in lamp_ids] if lamp_ids else list(self.lamps.values())
        placer = self._lamp_placer()
        placer.aim_lamps(lamps, aim_mode, target=target, direction=direction)
        return self

    def set_lamp_height(self, *, z=None, ceiling_offset=None, lamp_ids=None):
        """Set the height of lamps.

        Args:
            z: Absolute height.
            ceiling_offset: Distance below ceiling.
            lamp_ids: List of lamp IDs. None = all lamps.
        """
        from .lamp.lamp_placement import set_height
        lamps = [self.lamps[lid] for lid in lamp_ids] if lamp_ids else list(self.lamps.values())
        set_height(lamps, z=z, ceiling_offset=ceiling_offset, room_z=self.dim.z)
        return self

    def remove_lamp(self, lamp_id):
        self.lamps.remove(lamp_id)
        return self

    def plane_from_face(self, wall, **kwargs):
        plane = CalcPlane.from_face(wall=wall, dims=self.dim, **kwargs)
        self.add_calc_zone(plane)
        return self

    def add_calc_zone(self, calc_zone, **kwargs):
        self.calc_zones.add(calc_zone, **kwargs)
        return self

    def add_standard_zones(self, on_collision=None):
        """Add SkinLimits, EyeLimits, and WholeRoomFluence to the room."""
        zones = create_standard_zones(self._standard, self.dim)
        self.add(zones, on_collision=on_collision or "overwrite")
        return self

    def remove_calc_zone(self, zone_id):
        """Remove a calculation zone from the room."""
        self.calc_zones.pop(zone_id, None)
        return self

    def add_surface(self, surface, **kwargs):
        self.surfaces.add(surface, **kwargs)
        return self

    def remove_surface(self, surface_id):
        self.surfaces.remove(surface_id)
        return self

    def add_object(self, obj, **kwargs):
        self.objects.add(obj, **kwargs)
        return self

    def remove_object(self, object_id):
        self.objects.remove(object_id)
        return self

    def set_colormap(self, colormap):
        """Set the room colormap."""
        if colormap not in list(colormaps):
            raise ValueError(f"{colormap} is not a valid colormap.")
        self.colormap = colormap
        return self

    def check_positions(self):
        """Verify the positions of all objects and return any warning messages."""
        msgs = {}
        msgs["lamps"] = self.lamps.get_position_warnings()
        msgs["calc_zones"] = self.calc_zones.get_position_warnings()
        msgs["surfaces"] = self.surfaces.get_position_warnings()
        msgs["objects"] = self.objects.get_position_warnings()
        return msgs

    # -------------------------- Calculation ---------------------------

    def _needs_occlusion(self, lamps):
        """Check if occlusion calculations can be skipped.

        Occlusion is unnecessary when the room polygon is convex, all lamps
        are inside it, and no objects are present.
        """
        if len(self.objects) > 0:
            return True
        if not self.dim.polygon.is_convex:
            return True
        for lamp in lamps.values():
            x, y = lamp.surface.position[0], lamp.surface.position[1]
            if not self.dim.polygon.contains_point_inclusive(x, y):
                return True
        return False

    def calculate(self, hard=False):
        """Triggers calculation of lighting values in each calculation zone."""

        valid_lamps = self.lamps.valid()
        all_surfs = self.all_surfaces
        enable_occlusion = self._needs_occlusion(valid_lamps)

        # calculate incidence on the surfaces (for reflectance)
        if self.recalculate_incidence or hard:
            self.ref_manager.calculate_incidence(
                valid_lamps, all_surfs, hard=hard, enable_occlusion=enable_occlusion
            )

        for name, zone in self.calc_zones.items():
            zone.calculate_values(
                lamps=valid_lamps, surfaces=all_surfs,
                enable_occlusion=enable_occlusion,
                enable_reflectance=self.ref_manager.enabled,
                hard=hard
            )

        # update calc states.
        self.calc_state = self.get_calc_state()
        self.update_state = self.get_update_state()

        if len(valid_lamps) == 0:
            msg = "No valid lamps are present in the room--either lamps have been disabled, or filedata has not been provided."
            if len(self.lamps) == 0:
                msg = "No lamps are present in the room."
            warnings.warn(msg, stacklevel=3)
        else:
            # the room-level warning above covers the case where none are valid
            for lamp_id, lamp in self.lamps.items():
                if lamp.enabled and lamp_id not in valid_lamps:
                    warnings.warn(
                        f"Lamp {lamp_id!r} has no photometric data and will not "
                        "contribute to calculations.", stacklevel=3)

        return self

    def release_form_factors(self):
        """Free the cached surface→zone form factors in every zone and
        surface, keeping all results. Cuts a calculated room's memory by
        most of its reflectance share; the next calculation recomputes them."""
        for zone in self.calc_zones.values():
            zone.calculator.release_form_factors()
        for surface in self.all_surfaces.values():
            surface.plane.calculator.release_form_factors()
        return self

    def calculate_by_id(self, zone_id, hard=False):
        """Calculate just the calc zone selected."""
        valid_lamps = self.lamps.valid()
        if len(valid_lamps) > 0:
            all_surfs = self.all_surfaces
            enable_occlusion = self._needs_occlusion(valid_lamps)
            if self.recalculate_incidence or hard:
                self.ref_manager.calculate_incidence(
                    valid_lamps, all_surfs, hard=hard, enable_occlusion=enable_occlusion
                )
            self.calc_zones[zone_id].calculate_values(
                lamps=valid_lamps, surfaces=all_surfs,
                enable_occlusion=enable_occlusion,
                enable_reflectance=self.ref_manager.enabled,
                hard=hard
            )
            self.calc_state = self.get_calc_state()
            self.update_state = self.get_update_state()
        return self

    def estimate_calculation_time(self) -> float:
        """Estimate wall-clock time (seconds) for the next calculate() call."""
        return performance.estimate_calculation_time(self)

    def estimate_memory(self) -> dict:
        """Estimate memory usage (bytes) for this Room during calculation."""
        return performance.estimate_memory(self)

    # ------------------- Ozone ----------------------

    def estimate_ozone_increase(self, zone_id=WHOLE_ROOM_FLUENCE, ozone_generation_constant=10.0):
        """Estimate steady-state ozone increase (ppb) from 222nm UV.

        Uses simple steady-state model:
          delta_O3 = (avg_fluence * generation_constant) / (air_changes + decay_constant)

        Returns None if the specified zone has no calculated values.
        """
        zone = self.calc_zones.get(zone_id)
        if zone is None:
            return None
        by_wv = zone.calculator.cache.by_wavelength(self.lamps, reduce=np.mean)
        avg_fluence = by_wv.get(222, 0)
        denominator = self.air_changes + self.ozone_decay_constant
        if denominator <= 0:
            return None
        return avg_fluence * ozone_generation_constant / denominator

    # ------------------- Data and Plotting ----------------------

    def get_efficacy_data(self, zone_id: str = WHOLE_ROOM_FLUENCE, **kwargs) -> InactivationData:
        """Create Data instance from this room's fluence values."""
        zone = self.zone(zone_id)
        fluence_dict = zone.calculator.cache.by_wavelength(self.lamps, reduce=np.mean)
        if len(fluence_dict) == 0:
            warnings.warn("Fluence not available; returning base table.", stacklevel=2)
            data = InactivationData()
        else:
            data = InactivationData(fluence=fluence_dict, volume_m3=self.dim.cubic_meters)
        use_metric = self.dim.units.is_metric

        if zone.calctype == "Plane" and zone.horiz:
            medium = "Surface"
        else:
            medium = "Aerosol"
        return data.subset(medium=medium, use_metric=use_metric, **kwargs)

    def disinfection_table(self, zone_id=WHOLE_ROOM_FLUENCE, which="default", **kwargs):
        """Return a table of expected disinfection rates."""
        data = self.get_efficacy_data(zone_id)
        if which == "default":
            return data.table(**kwargs)
        elif which == "full":
            return data.full_df
        elif which == "combined":
            return data.combined_df
        elif which == "combined_full":
            return data.combined_full_df
        raise ValueError(
            "Valid table arguments are default, full, combined, and combined_full"
        )

    def average_value(self, zone_id: str = WHOLE_ROOM_FLUENCE, **kwargs):
        """Compute a derived efficacy value from averaged k parameters."""
        data = self.get_efficacy_data(zone_id)
        return data.average_value(**kwargs)

    def disinfection_plot(self, zone_id=WHOLE_ROOM_FLUENCE, category=None, **kwargs):
        """A violin plot of expected disinfection rates for all available species."""
        data = self.get_efficacy_data(zone_id, category=category)
        return data.plot(air_changes=self.air_changes, **kwargs)

    def survival_plot(self, zone_id=WHOLE_ROOM_FLUENCE, species=None, **kwargs):
        """Plot survival fraction over time for pathogens in a calculation zone."""
        data = self.get_efficacy_data(zone_id)
        return data.plot_survival(species=species, **kwargs)

    def plot(self, fig=None, select_id=None, title=""):
        """Return a plotly figure of all the room's components.

        Args:
            fig: Existing plotly figure to update, or None to create new
            select_id: ID of selected element (highlighted in purple)
            title: Plot title
        """
        return self._plotter.plotly(
            fig=fig, select_id=select_id, title=title,
        )

    def check_lamps(self, standard=None) -> "SafetyCheckResult":
        """Check all lamps against skin and eye TLVs (the room's standard by default)."""
        return check_lamps(self, standard=standard)

    def check_ashrae241(self) -> Ashrae241Result:
        """Check the room against ASHRAE 241 using its `ashrae241` inputs."""
        if self.ashrae241 is None:
            raise ValueError("Room has no ASHRAE 241 inputs")
        return evaluate_ashrae241(self, self.ashrae241)

    # -------------------- Private helpers (absorbed from Scene) --------------------

    def _update_dimensions(self, x=None, y=None, z=None, polygon=None):
        """Update dimensions and rebuild dependent objects."""
        if polygon is not None:
            self.dim = self.dim.with_(z=z, polygon=polygon)
            self._explicit_polygon = True
        elif x is not None or y is not None:
            self.dim = self.dim.with_(x=x, y=y, z=z)
            self._explicit_polygon = False
        else:
            self.dim = self.dim.with_(z=z)
        self._update_standard_surfaces()

    def _fit_standard_zone(self, zone_id, zone, templates=None):
        """Fit a standard zone to the floor plan, height and safety standard.

        Only the zone's resolution, offset and settings like dose time are
        its own; everything else comes from the room.
        """
        if templates is None:
            templates = {z.zone_id: z for z in create_standard_zones(self._standard, self.dim)}
        template = templates[zone_id]
        if type(zone) is not type(template):
            raise TypeError(
                f"{zone_id} is reserved for a standard {type(template).__name__}"
            )
        geometry = zone.geometry
        zone._standard = False  # unlocked while the room sets it
        zone.geometry = template.geometry.update(
            spacing_init=geometry.spacing_init,
            num_points_init=geometry.num_points_init,
            offset=geometry.offset,
        )
        if isinstance(zone, CalcPlane):
            zone.horiz, zone.vert = template.horiz, template.vert
            zone.use_normal = template.use_normal
            zone.fov_vert, zone.fov_horiz = template.fov_vert, template.fov_horiz
            zone.view_direction = template.view_direction
            zone.view_target = template.view_target
        zone._standard = True

    def _sync_standard_zones(self):
        """Fit every standard zone in the room."""
        # dim and standard are set during __init__ before the zones exist
        if "calc_zones" not in self.__dict__ or "_standard" not in self.__dict__:
            return
        present = [zid for zid in STANDARD_ZONE_IDS if zid in self.calc_zones]
        if not present:
            return
        templates = {z.zone_id: z for z in create_standard_zones(self._standard, self.dim)}
        for zone_id in present:
            self._fit_standard_zone(zone_id, self.calc_zones[zone_id], templates)

    def _init_standard_surfaces(self, reflectances=None, transmittances=None,
                                 x_spacings=None, y_spacings=None,
                                 num_x=None, num_y=None):
        """Add surfaces to the room corresponding to the faces of the room."""
        room_surfaces = init_room_surfaces(
            dims=self.dim,
            reflectances=reflectances,
            transmittances=transmittances,
            x_spacings=x_spacings,
            y_spacings=y_spacings,
            num_x=num_x,
            num_y=num_y,
        )
        for key, val in room_surfaces.items():
            self.add_surface(val, on_collision="overwrite")

    def _update_standard_surfaces(self):
        """Update surfaces to match current dimensions.

        Wall surfaces are matched by edge index rather than by name, so
        reflectance settings survive the cardinal <-> ``wall_N`` renaming
        that happens when a room changes between rectangular and polygon
        shapes. Surfaces for edges that no longer exist are removed.
        """
        new_keys = list(self.dim.faces.keys())
        old_wall_keys = [k for k in self.surfaces.keys() if _is_room_wall_id(k)]
        new_wall_keys = [k for k in new_keys if k not in ("floor", "ceiling")]

        # Map old surface key -> new surface key (floor/ceiling by name,
        # walls by edge order).
        key_map = {k: k for k in ("floor", "ceiling") if k in self.surfaces}
        for old_key, new_key in zip(old_wall_keys, new_wall_keys):
            key_map[old_key] = new_key

        reflectances = {new: self.surfaces[old].R for old, new in key_map.items()}
        transmittances = {new: self.surfaces[old].T for old, new in key_map.items()}
        num_x = {new: self.surfaces[old].plane.num_x for old, new in key_map.items()}
        num_y = {new: self.surfaces[old].plane.num_y for old, new in key_map.items()}

        for stale in old_wall_keys:
            if stale not in new_keys:
                self.surfaces.remove(stale)

        room_surfaces = init_room_surfaces(
            dims=self.dim,
            reflectances=reflectances,
            transmittances=transmittances,
            num_x=num_x,
            num_y=num_y,
        )
        for key, val in room_surfaces.items():
            self.add_surface(val, on_collision="overwrite")
