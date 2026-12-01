import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib import patheffects
import plotly.graph_objs as go
import numpy as np
from scipy.ndimage import distance_transform_edt
import warnings
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 – registers '3d' projection


def plot_volume(zone, title=None, colormap=None):
    """
    Plot the fluence values as an isosurface using Plotly.

    Args:
        zone: CalcVol instance
        title: Optional plot title
        colormap: Plotly colorscale name (defaults to "plasma")
    """
    if colormap is None:
        colormap = "plasma"

    fig = go.Figure()

    if zone.values is None:
        warnings.warn("No values calculated for this volume.")
    else:
        values = zone.get_values().flatten()
        isomin = values.mean() / 2

        fig.add_trace(
            go.Isosurface(
                x=zone.coords.T[0],
                y=zone.coords.T[1],
                z=zone.coords.T[2],
                value=values,
                isomin=isomin,
                surface_count=3,
                opacity=0.25,
                showscale=False,
                colorbar=None,
                colorscale=colormap,
                caps=dict(x_show=False, y_show=False, z_show=False),
                name=zone.name + " Values",
            )
        )
    fig.update_layout(
        title=dict(
            text=zone.name if title is None else title,
            x=0.5,  # center horizontally
            y=0.85,  # lower this value to move the title down (default is 0.95)
            xanchor="center",
            yanchor="top",
            font=dict(size=18),
        ),
        scene=dict(
            xaxis_title="x", yaxis_title="y", zaxis_title="z", aspectmode="data"
        ),
        height=450,
    )
    fig.update_scenes(camera_projection_type="orthographic")
    return fig


def plot_plane(
    zone,
    fig=None,
    ax=None,
    vmin=None,
    vmax=None,
    title=None,
    colormap=None,
    show_values=False,
    decimals=2,
):
    """
    Plot the image of the radiation pattern as a heatmap.
    Works for any plane orientation (axis-aligned or arbitrary).

    Args:
        zone: CalcPlane instance
        colormap: Matplotlib colormap name (defaults to "plasma")
        show_values: print each cell's value where it fits
        decimals: decimals for the printed values
    """
    colormap = colormap or "plasma"
    fig, ax = _figure(fig, ax)
    values = zone.get_values()
    if values is None:
        return fig, ax

    as_image, extent, axis_labels = _plane_image(zone.geometry)
    values = np.asarray(values, dtype=float)
    vmin = np.nanmin(values) if vmin is None else vmin
    vmax = np.nanmax(values) if vmax is None else vmax
    img = ax.imshow(
        as_image(values), extent=extent, vmin=vmin, vmax=vmax, cmap=colormap,
        origin='lower', aspect='equal',
    )
    cbar = fig.colorbar(img, pad=0.03)
    cbar.set_label(zone.value_units, loc="center")
    if show_values:
        _draw_cell_values(
            fig, ax, as_image(values), extent, decimals,
            lambda v: plt.get_cmap(colormap)((v - vmin) / ((vmax - vmin) or 1))[:3],
        )
    _label_axes(ax, axis_labels, title)
    return fig, ax


def plot_contours(
    zone,
    levels,
    fig=None,
    ax=None,
    title=None,
    colormap=None,
    colors=None,
    labels=None,
    filled=True,
    contour_labels=True,
    show_values=False,
    decimals=2,
    floor_color="#eeeeee",
    level_fields=None,
):
    """
    Plot a plane as contours: filled bands between ascending levels, with a
    banded colorbar. Works for any plane orientation.

    Args:
        zone: CalcPlane instance
        levels: the contour levels, in the zone's value units
        colormap: Matplotlib colormap name the default colors are spaced
            along (defaults to "plasma")
        colors: one color per level
        labels: one name per level, drawn on its line and in the colorbar in
            place of the value (None or "" keeps the value)
        filled: fill the bands between levels; otherwise draw lines only
        contour_labels: label each line
        show_values: print each cell's value where it fits
        decimals: decimals for values, and for levels without a name
        floor_color: color below the lowest level
        level_fields: one array per level, shaped like the zone's values, to
            trace that level on in place of the values (None keeps the
            values): a limit's line drawn where each point's own fraction of
            the limit reaches it, in a room whose lamps have different limits
    """
    if levels is None or len(levels) == 0:
        raise ValueError("plot_contours needs at least one level")
    colormap = colormap or "plasma"
    fig, ax = _figure(fig, ax)
    values = zone.get_values()
    if values is None:
        return fig, ax

    as_image, extent, axis_labels = _plane_image(zone.geometry)
    plot_values = as_image(values)

    # ascending, each level with its color, name and field
    order = np.argsort(levels)

    def per_level(seq):
        seq = [] if seq is None else list(seq)
        return [seq[i] if i < len(seq) else None for i in order]

    levels = [float(levels[i]) for i in order]
    colors = _level_colors(levels, per_level(colors), colormap)
    fields = [None if f is None else as_image(f) for f in per_level(level_fields)]
    _draw_contours(
        fig, ax, plot_values, extent, levels, colors, per_level(labels), filled,
        contour_labels, decimals, floor_color, zone.value_units, fields,
    )
    if show_values:
        def band_color(v):
            band = np.searchsorted(levels, v, side="right") - 1
            return mcolors.to_rgb(colors[band] if band >= 0 else floor_color)

        _draw_cell_values(fig, ax, plot_values, extent, decimals, band_color)
    _label_axes(ax, axis_labels, title)
    return fig, ax


def _figure(fig, ax):
    """The figure and axes to draw on, made or found where not given."""
    if fig is None:
        if ax is None:
            return plt.subplots()
        return plt.gcf(), ax
    return fig, (fig.axes[0] if ax is None else ax)


def _plane_image(geom):
    """What lays a plane's values out as an image: a function turning values
    into the (rows=v, cols=u) array, the imshow extent and the axis labels."""
    u_label, v_label, extent, v_positive = _plane_axes(geom)

    def as_image(arr):
        if not geom.is_rectangular:
            # polygon planes: plot the full bounding grid, NaN (blank) outside
            arr = geom.values_to_full_grid(arr, fill=np.nan)
        # positive v at the top
        arr = np.asarray(arr, dtype=float).reshape(geom.num_x, geom.num_y).T
        return arr if v_positive else arr[::-1]

    return as_image, extent, (u_label, v_label)


def _label_axes(ax, axis_labels, title):
    ax.set_xlabel(axis_labels[0])
    ax.set_ylabel(axis_labels[1])
    ax.set_title("" if title is None else title)


def _plane_axes(geom):
    """Axis labels, imshow extent and v direction of a plane's grid."""
    u_hat = getattr(geom, 'u_hat', None)
    v_hat = getattr(geom, 'v_hat', None)
    if u_hat is None or v_hat is None:
        # Fallback for geometries without basis vectors
        return 'X', 'Y', [geom.x1, geom.x2, geom.y1, geom.y2], True

    def get_axis_label(vec):
        abs_vec = np.abs(vec)
        idx = int(np.argmax(abs_vec))
        if abs_vec[idx] > 0.9:
            return ['X', 'Y', 'Z'][idx]
        return None

    # mins/maxs are already the correct 2D bounds
    extent = [geom.mins[0], geom.maxs[0], geom.mins[1], geom.maxs[1]]
    # Whether v points in the positive direction of its dominant axis
    v_idx = int(np.argmax(np.abs(v_hat)))
    return get_axis_label(u_hat) or 'U', get_axis_label(v_hat) or 'V', extent, bool(v_hat[v_idx] > 0)


def _cell_centers(extent, shape):
    """Coordinates of the cell centres of an imshow image (rows=v from the bottom)."""
    nv, nu = shape
    du = (extent[1] - extent[0]) / nu
    dv = (extent[3] - extent[2]) / nv
    return (extent[0] + (np.arange(nu) + 0.5) * du, extent[2] + (np.arange(nv) + 0.5) * dv)


def _holes_filled(values):
    """`values` with each NaN given its nearest valid cell's value.

    Contouring the filled grid runs each level's line up to a hole (outside a
    polygon room, inside an obstacle) instead of stopping half a cell short of
    it; the holes are painted back on top afterwards.
    """
    holes = np.isnan(values)
    if not holes.any() or holes.all():
        return values
    idx = distance_transform_edt(holes, return_distances=False, return_indices=True)
    return values[tuple(idx)]


def _traced_values(values):
    """The grid to contour, and the unlit cells to paint back over it.

    Unlit cells (exactly zero: where the lamps are outside an eye's field of
    view, inside an obstacle, or in its shadow) sit a cliff away from their
    lit neighbours; interpolating across it would crowd every band into that
    one cell, so they're traced as holes, like NaN ones.
    """
    unlit = values == 0
    traced = _holes_filled(np.where(unlit, np.nan, values))
    if np.isnan(traced).all():
        return _holes_filled(values), np.zeros_like(unlit)
    return traced, unlit


def _level_colors(levels, colors, colormap):
    """One color per level: the one given, else its place along the colormap."""
    n = len(levels)
    cmap = plt.get_cmap(colormap)
    defaults = [mcolors.to_hex(cmap(0.5 if n == 1 else i / (n - 1))) for i in range(n)]
    return [c if c else d for c, d in zip(colors, defaults)]


def _level_text(level, label, decimals):
    return label if label else f"{level:.{decimals}f}"


def _draw_contours(fig, ax, values, extent, levels, colors, labels, filled,
                   contour_labels, decimals, floor_color, units, fields):
    """Filled bands (or lines) at ascending `levels`, holes blank, with a banded colorbar.

    `colors`, `labels` and `fields` hold one entry per level. Each level is
    traced on its field where it has one, else on the values, and drawn over
    the levels below it.
    """
    holes = np.isnan(values)
    unlit = _traced_values(values)[1]
    # Contour out to the plot's edges, not just its outer cell centres: the
    # edge cells' values carry on to the edge
    x, y = _cell_centers(extent, values.shape)
    x = np.concatenate(([extent[0]], x, [extent[1]]))
    y = np.concatenate(([extent[2]], y, [extent[3]]))

    def traced(field):
        return np.pad(_traced_values(values if field is None else field)[0], 1, mode="edge")

    # Below the lowest level, inside the room
    ax.imshow(np.ma.masked_array(np.zeros_like(values), holes), extent=extent, origin="lower",
              cmap=mcolors.ListedColormap([floor_color]), aspect="equal", interpolation="nearest")
    paths = []
    with warnings.catch_warnings():
        # A level the plane never reaches has no line
        warnings.filterwarnings("ignore", message="No contour levels were found")
        for level, color, field in zip(levels, colors, fields):
            grid = traced(field)
            if filled:
                top = max(np.nanmax(grid), level) * 1.001 + 1e-12
                ax.contourf(x, y, grid, levels=[level, top], colors=[color], extend="neither")
            line = ax.contour(x, y, grid, levels=[level], colors=[_darker(color) if filled else color],
                              linewidths=0.8 if filled else 1.5)
            paths.append(line.get_paths()[0] if line.get_paths() else None)
    # Paint the holes back over the bands and lines (an image otherwise draws beneath them)
    for cells, color in ((unlit, floor_color), (holes, "white")):
        if cells.any():
            ax.imshow(np.ma.masked_array(np.zeros_like(values), ~cells), extent=extent, origin="lower",
                      cmap=mcolors.ListedColormap([color]), aspect="equal", interpolation="nearest", zorder=2.5)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])

    # Colorbar: a floor band, then one band per level, labelled at the level
    bounds = list(range(len(levels) + 2))
    norm = mcolors.BoundaryNorm(bounds, len(levels) + 1)
    mappable = plt.cm.ScalarMappable(norm=norm, cmap=mcolors.ListedColormap([floor_color] + colors))
    cbar = fig.colorbar(mappable, ax=ax, pad=0.03, boundaries=bounds, ticks=bounds[1:-1])
    cbar.ax.set_yticklabels([_level_text(lvl, lab, decimals) for lvl, lab in zip(levels, labels)])
    cbar.set_label(units, loc="center")
    # Last, once the colorbar has taken its room, so labels are placed where they'll show
    if contour_labels:
        _draw_contour_labels(fig, ax, paths, [_level_text(lvl, lab, decimals) for lvl, lab in zip(levels, labels)])


_LABEL_INK = "#16205c"


def _draw_contour_labels(fig, ax, paths, texts):
    """Each level's name on its line, bold in a thin white outline, like the app's.

    Tries a few points along each ring and keeps the first where the label
    sits inside the plot without covering another, so nested rings don't
    stack their labels.
    """
    bounds = ax.get_window_extent()
    placed = []
    for li, (path, text) in enumerate(zip(paths, texts)):
        if path is None:
            continue
        for ring in path.to_polygons(closed_only=False):
            if len(ring) < 12:
                continue
            for attempt in range(4):
                x, y = ring[int(len(ring) * ((0.2 + 0.13 * li + 0.25 * attempt) % 1))]
                label = ax.text(x, y, text, fontsize=7, fontweight="bold", color=_LABEL_INK,
                                ha="center", va="center", zorder=3,
                                path_effects=[patheffects.withStroke(linewidth=2.2, foreground="white")])
                # Its extent leaves out the outline; pad it, so outlines don't touch
                box = label.get_window_extent().padded(3)
                inside = (box.x0 > bounds.x0 and box.y0 > bounds.y0
                          and box.x1 < bounds.x1 and box.y1 < bounds.y1)
                if inside and not any(box.overlaps(other) for other in placed):
                    placed.append(box)
                    break
                label.remove()


def _darker(color):
    r, g, b = mcolors.to_rgb(color)
    return (r * 0.55, g * 0.55, b * 0.55)


def _draw_cell_values(fig, ax, values, extent, decimals, cell_color):
    """Each cell's value, in black or white against its color (`cell_color`
    gives a value's rgb), sized to fit the cell."""
    nv, nu = values.shape
    bbox = ax.get_position()
    width_in, height_in = fig.get_size_inches()
    cell_w = bbox.width * width_in * 72 / nu
    cell_h = bbox.height * height_in * 72 / nv
    widest = max((len(f"{v:.{decimals}f}") for v in values[np.isfinite(values)]), default=1)
    size = min(cell_w / (widest * 0.62), cell_h * 0.7, 9)
    if size < 3:
        return
    x, y = _cell_centers(extent, values.shape)
    for j in range(nv):
        for i in range(nu):
            v = values[j, i]
            if not np.isfinite(v):
                continue
            rgb = cell_color(v)
            dark = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2] < 0.5
            ax.text(x[i], y[j], f"{v:.{decimals}f}", ha="center", va="center", fontsize=size,
                    color="white" if dark else "black")


def plot_point(zone, fig=None, ax=None, title=None, arrow_length=0.5, colormap=None):
    """Plot a CalcPoint as a 3D scatter marker with a normal arrow."""
    if colormap is None:
        colormap = "plasma"

    if fig is None and ax is None:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")
    elif fig is None:
        fig = plt.gcf()
    elif ax is None:
        ax = fig.add_subplot(111, projection="3d")

    pos = zone.geometry.position
    normal = zone.geometry.normal_direction
    values = zone.get_values()

    # scatter the point
    if values is not None:
        cmap = plt.get_cmap(colormap)
        color = cmap(0.5)
    else:
        color = "gray"
    ax.scatter(*pos, c=[color], s=80, depthshade=False, zorder=5)

    # normal arrow
    ax.quiver(
        pos[0], pos[1], pos[2],
        normal[0] * arrow_length,
        normal[1] * arrow_length,
        normal[2] * arrow_length,
        color="red", arrow_length_ratio=0.2,
    )

    # expand axes to include arrow tip with padding
    tip = [pos[i] + normal[i] * arrow_length for i in range(3)]
    margin = arrow_length * 0.3
    for i, setter in enumerate([ax.set_xlim, ax.set_ylim, ax.set_zlim]):
        lo = min(pos[i], tip[i]) - margin
        hi = max(pos[i], tip[i]) + margin
        setter(lo, hi)

    # annotate value
    if values is not None:
        label = f"{values.flat[0]:.2f} {zone.value_units}"
    else:
        label = "no value"
    ax.text(pos[0], pos[1], pos[2], f"  {label}", fontsize=8)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title(zone.name if title is None else title)

    return fig, ax
