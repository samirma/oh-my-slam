"""The bird's-eye image (``mapping.birdseye``, the later versioned ``GET birdseye.png``),
offline: its scale and pixel grid, the ceiling it leaves out, the highest point per pixel, the
OBB outlines in the objects' exact display colours, no camera, and its text metadata, on images drawn from a synthetic room."""

from __future__ import annotations

import io
import json

import numpy as np
from PIL import Image

from oh_my_slam.mapping import birdseye as be
from oh_my_slam.segmentation.colors import color_for_id

FLOOR, WALL, CEILING = (90, 90, 90), (60, 120, 200), (200, 30, 30)


def room(ceiling: bool = True, step: float = 0.04) -> tuple[np.ndarray, np.ndarray]:
    """A 4 x 4 m room, floor at -1.5 m, walls up to 1.0 m, the cameras at 0: its points and
    colours."""
    g = np.arange(-2.0, 2.0 + 1e-9, step)
    u, v = np.meshgrid(g, g)
    h = np.arange(-1.5, 1.0, step)
    a, z = np.meshgrid(g, h)
    parts = [(np.column_stack([u.ravel(), v.ravel(), np.full(u.size, -1.5)]), FLOOR)]
    for x in (-2.0, 2.0):
        parts.append((np.column_stack([np.full(a.size, x), a.ravel(), z.ravel()]), WALL))
        parts.append((np.column_stack([a.ravel(), np.full(a.size, x), z.ravel()]), WALL))
    if ceiling:
        parts.append((np.column_stack([u.ravel(), v.ravel(), np.full(u.size, 1.0)]), CEILING))
    xyz = np.concatenate([p for p, _ in parts])
    rgb = np.concatenate([np.tile(c, (len(p), 1)) for p, c in parts]).astype(np.uint8)
    return xyz, rgb


def obj(oid: int, centre: tuple[float, float], size: tuple[float, float], yaw: float = 0.0
        ) -> be.Footprint:
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    return be.Footprint(oid, color_for_id(oid),
                        be.corners(np.array(centre), size, np.array([[c, -s], [s, c]])))


OBJECTS = [obj(1, (0.8, -0.6), (0.6, 0.4), 30.0), obj(2, (-1.2, 1.9), (0.5, 0.2)),
           obj(23, (1.5, 1.2), (0.3, 0.3))]
CENTRES = np.array([[0.0, 0.0, 0.0], [0.3, 0.1, 0.0], [-0.4, -0.3, 0.05]])


def draw(objects: list[be.Footprint] = OBJECTS, centres: np.ndarray = CENTRES,
         points: bool = True) -> bytes:
    """The image of the synthetic room."""
    xyz, rgb = room() if points else (np.zeros((0, 3)), np.zeros((0, 3), np.uint8))
    return be.render(xyz, rgb, objects, centres, "room", lambda g: {"map": "room"})[0]


def rgb_of(png: bytes) -> tuple[np.ndarray, dict[str, str]]:
    with Image.open(io.BytesIO(png)) as img:
        return np.asarray(img.convert("RGB")), dict(img.text)  # type: ignore[attr-defined]


def pixel(text: dict[str, str], x: float, y: float) -> tuple[int, int]:
    M = np.asarray(json.loads(text["map_to_pixel"]))
    u, v = M @ [x, y, 1.0]
    return int(np.floor(v)), int(np.floor(u))  # row, column


def colours(rgb: np.ndarray) -> set[tuple[int, ...]]:
    return {tuple(int(c) for c in px) for px in np.unique(rgb.reshape(-1, 3), axis=0)}


# -- scale and grid --------------------------------------------------------------------------------


def test_the_scale_is_a_1_2_5_step_from_1_cm_up() -> None:
    assert be.nice_scale(0.0) == 0.01 and be.nice_scale(20.0) == 0.01  # 2000 px at 1 cm
    assert be.nice_scale(20.5) == 0.02 and be.nice_scale(90.0) == 0.05
    assert be.nice_scale(150.0) == 0.1 and be.nice_scale(3000.0) == 2.0


def test_the_grid_covers_the_points_with_its_margin_and_maps_both_ways() -> None:
    xy = np.array([[-1.234, 0.5], [2.0, -0.75], [0.004, 0.001]])
    g = be.grid_for(xy)
    assert g.s == 0.01 and (g.x0, g.y0) == (-1.48, 0.75)  # aligned to the scale
    uv = g.pixels(xy)
    m = be.MARGIN_PX
    # inside, with the margin around (a point on a cell's lower edge is drawn in the row below)
    assert np.all(uv >= m) and np.all(uv[:, 0] < g.width - m) and np.all(uv[:, 1] <= g.height - m)
    assert np.all(np.floor(uv) < [g.width, g.height])
    to_map = np.vstack([g.pixel_to_map(), [0, 0, 1]])
    to_px = np.vstack([g.map_to_pixel(), [0, 0, 1]])
    np.testing.assert_allclose(to_map @ to_px, np.eye(3), atol=1e-12)
    one = be.grid_for(np.array([[5.0, 5.0]]))  # a single point: one pixel and the margins
    assert (one.width, one.height) == (1 + 2 * m, 1 + 2 * m)
    assert be.Grid(0.0, 0.0, 0.5, 1, 1).map_to_pixel() == [[2.0, 0.0, 0.0], [0.0, -2.0, 0.0]]


# -- the ceiling -------------------------------------------------------------------------------------


def test_a_ceiling_above_the_cameras_is_recognised() -> None:
    xyz, _ = room()
    cut = be.ceiling_cut(xyz, 0.05)
    assert cut is not None and 0.6 < cut < 1.0  # under the ceiling, above the cameras
    assert np.all(xyz[xyz[:, 2] >= cut][:, 2] > 0.5)  # only the walls' tops go with it
    no_ceiling, _ = room(ceiling=False)
    assert be.ceiling_cut(no_ceiling, 0.05) is None  # walls alone: no dense layer
    assert be.ceiling_cut(xyz, None) is None  # no camera: nothing is known to be above
    assert be.ceiling_cut(np.zeros((0, 3)), 0.0) is None
    assert be.ceiling_cut(xyz, 2.0) is None  # nothing above the cameras
    assert be.ceiling_cut(xyz, 0.98 - be.CEILING_CLEARANCE_M) is None  # fewer bins than a layer
    # a table top above the cameras (a robot's view): dense, but not wide enough to be a ceiling
    g = np.arange(-0.3, 0.3, 0.01)
    u, v = np.meshgrid(g, g)
    table = np.column_stack([u.ravel(), v.ravel(), np.full(u.size, 0.7)])
    assert be.ceiling_cut(np.concatenate([no_ceiling, table]), 0.05) is None


def test_each_pixel_shows_its_highest_point() -> None:
    g = be.Grid(0.0, 1.0, 0.1, 10, 10)
    xyz = np.array([[0.05, 0.95, 0.0], [0.06, 0.94, 1.0], [0.07, 0.93, 0.5],
                    [0.55, 0.55, 2.0], [0.56, 0.56, 2.0]])
    rgb = np.array([[1, 1, 1], [2, 2, 2], [3, 3, 3], [4, 4, 4], [5, 5, 5]])
    pix, col = be.highest_rgb(g, xyz, rgb)
    assert dict(zip(pix.tolist(), col.tolist(), strict=True)) == {0: [2, 2, 2], 45: [5, 5, 5]}


def test_the_footprint_is_the_upright_box_s_rectangle() -> None:
    o = obj(5, (1.0, 2.0), (0.4, 0.2), 90.0)
    np.testing.assert_allclose(o.corners, [[1.1, 1.8], [1.1, 2.2], [0.9, 2.2], [0.9, 1.8]],
                               atol=1e-12)


# -- the image ---------------------------------------------------------------------------------------


def test_the_image_draws_the_cloud_and_objects() -> None:
    png = draw()
    assert png == draw()  # deterministic
    rgb, text = rgb_of(png)
    with Image.open(io.BytesIO(png)) as img:
        assert img.mode == "RGB" and img.size == (rgb.shape[1], rgb.shape[0])
    assert json.loads(text["metres_per_pixel"]) == 0.01
    assert text["Description"].startswith("Bird's-eye image of the map room, seen from straight "
                                          "above (an orthographic projection along the map's +z")
    assert "showing its point cloud and its objects' OBBs." in text["Description"]
    assert "pixel_to_map" not in text["Description"] and ";" not in text["Description"]
    assert text["map"] == "room" and "cameras" not in text
    # the height the ceiling was cut at comes from the cameras': the image does not tell it
    assert set(text) == {"map", "Description", "pixel_to_map", "map_to_pixel", "metres_per_pixel",
                         "legend"}
    # the floor plan, no ceiling; every outline in its exact colour; no other mark
    assert colours(rgb) == {be.BACKGROUND, FLOOR, WALL, *(color_for_id(o.id) for o in OBJECTS)}
    # the legend: every mark drawn, in the order it is drawn, with its shape
    legend = json.loads(text["legend"])
    assert [(m["mark"], m["shape"]) for m in legend] == [("cloud", "points"), ("obb", "outline")]
    assert all(m["text"] for m in legend)


def test_nothing_of_the_image_says_where_a_camera_stood() -> None:
    """map.md §8: the image covers the cloud and the objects alone; cameras outside them change
    neither its extent nor its text, and none is drawn."""
    out = np.array([[30.0, -20.0, 0.0], [-40.0, 20.0, 0.03]])  # under the same ceiling
    assert draw(centres=out) == draw()
    # a map without points or objects: its origin, wherever its cameras stood
    assert draw([], out, points=False) == draw([], CENTRES, points=False)
    rgb, text = rgb_of(draw([], out, points=False))
    assert rgb.shape[:2] == (1 + 2 * be.MARGIN_PX,) * 2 and colours(rgb) == {be.BACKGROUND}
    assert pixel(text, 0.0, 0.0)[1] == be.MARGIN_PX  # the origin in its middle


def test_a_tag_stays_inside_the_image() -> None:
    """An object at the top edge has its id above it clamped into the image, drawn in its
    colour."""
    rgb, text = rgb_of(draw(points=False))
    top = rgb[:be.MARGIN_PX + 5]
    assert np.any(np.all(top == color_for_id(2), axis=-1))  # object 2 lies at y = 1.9..2.0


def test_a_tag_never_hides_another_object_s_outline() -> None:
    """A small object right where a neighbour's id tag goes (a cluttered desk) keeps its whole
    outline: the tags lie under every outline."""
    big = obj(1, (0.0, 0.0), (0.6, 0.4))
    small = obj(7, (0.0, 0.29), (0.05, 0.04))  # under the tag above object 1's footprint
    rgb, text = rgb_of(draw([big, small], points=False))
    for x, y in ((-0.025, 0.29), (0.025, 0.29), (0.0, 0.27), (0.0, 0.31)):  # its four edges
        r, c = pixel(text, x, y)
        window = rgb[r - 1:r + 2, c - 1:c + 2].reshape(-1, 3)
        assert any(tuple(int(v) for v in px) == color_for_id(7) for px in window), (x, y)


def test_an_empty_map_is_drawn_around_its_origin() -> None:
    png, grid = be.render(np.zeros((0, 3)), np.zeros((0, 3), np.uint8), [], np.zeros((0, 3)),
                          "empty", lambda g: {"map": "empty"})
    img = Image.open(io.BytesIO(png))
    assert img.size == (grid.width, grid.height) == (2 * be.MARGIN_PX + 1,) * 2
    assert img.text["map"] == "empty"  # type: ignore[attr-defined]
