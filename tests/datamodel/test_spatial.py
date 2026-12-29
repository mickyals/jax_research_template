"""Test the geometry and meaning of sampled values independently of storage."""

from dataclasses import replace

import pytest

from jrt.datamodel import Attribute, Dataset, Field, Geometry, Grid


def harbour_grid(**changes):
    fields = dict(axes=(("east", 2), ("north", 3)), origin=(0, 0),
                  step=(10, 20), frame="harbour", unit="m")
    return Grid.uniform(**{**fields, **changes})


def measurements():
    return Field(grid=harbour_grid(), attributes={
        "u": Attribute("quantitative", meaning="First reading", unit="m s-1"),
        "v": Attribute("quantitative", meaning="Second reading", unit="m s-1"),
    })


def wind():
    return replace(measurements(), vectors={"wind": (("east", "u"), ("north", "v"))})


def arrays():
    return {"v": [[4, 2, 0], [1, 1, 3]], "u": [[3, 1, 2], [2, 1, 0]]}


def test_grid_preserves_axis_order_and_owns_nested_inputs():
    axes = [["east", 2], ["north", 3]]
    step = [10, -20]
    grid = harbour_grid(axes=axes, origin=[2, 4], step=step)
    step.reverse()
    axes[0][1] = 100
    assert grid.shape == (2, 3)
    assert grid.position((1, 2)) == (12, -36)
    assert set(grid.neighbours((0, 1))) == {(0, 0), (0, 2), (1, 1)}
    assert set(grid.neighbours((1, 2))) == {(0, 2), (1, 1)}


@pytest.mark.parametrize("change, message", [
    ({"axes": (("x", 1), ("x", 2))}, "duplicate"),
    ({"axes": (("x", True), ("y", 2))}, "length"),
    ({"axes": (("x", 0), ("y", 2))}, "length"),
    ({"origin": [0]}, "origin"),
    ({"step": [10, 0]}, "step"),
    ({"step": [10, float("nan")]}, "step"),
])
def test_invalid_grid_declaration(change, message):
    with pytest.raises(ValueError, match=message):
        harbour_grid(**change)


@pytest.mark.parametrize("index", [(-1, 0), (0, 3), (0,), (0.5, 1), (True, 1)])
def test_grid_and_sample_refuse_out_of_domain_or_interpolated_indices(index):
    grid = harbour_grid()
    air = Dataset("static", {"air": wind()}).bind(air=arrays())["air"]
    with pytest.raises(IndexError):
        grid.position(index)
    with pytest.raises(IndexError):
        air.sample(index)


def test_the_same_arrays_can_mean_two_scalars_or_one_vector():
    data = arrays()
    fields = measurements()
    components = [["east", "u"], ["north", "v"]]
    vector = replace(fields, vectors={"wind": components})
    components[0].reverse()
    assert vector.vectors["wind"] == (("east", "u"), ("north", "v"))
    with pytest.raises(TypeError):
        vector.vectors["wind"] = ()
    scalars = Dataset("static", {"air": fields}).bind(air=data)
    flow = Dataset("static", {"air": vector}).bind(air=data)
    assert fields.vectors == {}
    assert scalars["air"].sample((0, 0)) == {"u": 3, "v": 4}
    with pytest.raises(KeyError, match="wind"):
        scalars["air"].vector("wind", (0, 0))
    assert flow["air"].vector("wind", (0, 0)) == (3, 4)
    assert flow["air"].vector("wind", (1, 2)) == (0, 3)
    assert "wind" in flow.description.describe()


@pytest.mark.parametrize("components, message", [
    ((("east", "u"),), "two"),
    ((("east", "u"), ("north", "missing")), "missing"),
    ((("east", "u"), ("up", "v")), "up"),
    ((("east", "u"), ("east", "v")), "duplicate"),
    ((("east", "v"), ("north", "v")), "duplicate"),
])
def test_bad_component_references(components, message):
    with pytest.raises(ValueError, match=message):
        replace(measurements(), vectors={"wind": components})


def test_incompatible_units_require_an_explicit_conversion():
    fields = wind()
    attrs = dict(fields.attributes)
    attrs["v"] = replace(attrs["v"], unit="km h-1")
    with pytest.raises(ValueError, match="unit"):
        replace(fields, attributes=attrs)


def test_grid_positions_index_scalar_samples_not_components_inside_each_sample():
    field = measurements()
    indexed = replace(field.attributes["u"], axes=("east",))
    with pytest.raises(ValueError, match="'u'.*scalar"):
        replace(field, attributes={"u": indexed})


@pytest.mark.parametrize("bad, message", [
    ([[0, 1], [2, 3], [4, 5]], "shape"),
    ([[0, 1, 2], [3, 4]], "shape"),
    ([[0, 1, 2], [3, 4, "x"]], "quantitative"),
])
def test_full_check_descends_every_branch(bad, message):
    scene = Dataset("static", {"air": wind()}).bind(air={**arrays(), "u": bad})
    with pytest.raises(ValueError, match=f"air.*u.*{message}"):
        scene.check()


def test_missing_array():
    with pytest.raises(ValueError, match="air.*u"):
        Dataset("static", {"air": wind()}).bind(air={"v": arrays()["v"]}).check()


COAST = Geometry("polyline", coordinates=("east", "north"), frame="harbour", unit="m")


def test_polyline_owns_coordinate_order_and_rejects_ambiguous_replacement():
    coordinates = ["east", "north"]
    line = replace(COAST, coordinates=coordinates)
    coordinates.reverse()
    with pytest.raises(ValueError, match="duplicate"):
        replace(line, coordinates=["east", "east"])
    assert line.coordinates == ("east", "north")


def test_field_and_open_polyline_without_dummy_measurements():
    harbour = Dataset("static", {"air": wind(), "coast": COAST})
    points = [(0, 0), (5, 20), (10, 30)]
    scene = harbour.bind(air=arrays(), coast=points)
    scene.check()
    assert list(scene["coast"].segments()) == [((0, 0), (5, 20)), ((5, 20), (10, 30))]
    assert scene["air"].sample((1, 2)) == {"u": 0, "v": 3}
    summary = harbour.describe()
    assert "polyline" in summary and "harbour" in summary and "grid" in summary


@pytest.mark.parametrize("points", [[(0, 0)], [(0, 0), (1, 2, 3)], [(0, 0), (1, None)]])
def test_polyline_needs_at_least_two_finite_positions_of_declared_arity(points):
    with pytest.raises(ValueError, match="coast"):
        Dataset("static", {"coast": COAST}).bind(coast=points).check()


def test_an_unordered_set_cannot_supply_the_path_of_a_line():
    with pytest.raises(TypeError, match="ordered"):
        Dataset("static", {"coast": COAST}).bind(coast={(0, 0), (1, 2), (2, 0)})


def test_an_incomplete_line_cannot_silently_yield_no_segments():
    line = Dataset("static", {"coast": COAST}).bind(coast=[(1, 2)])["coast"]
    with pytest.raises(ValueError, match="two"):
        list(line.segments())
