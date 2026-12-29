"""Keyed applications of researcher-supplied operations."""

from dataclasses import replace

import pytest

from jrt.datamodel import Attribute, Dataset, Grid, Table, columns, rows
from jrt.representation import Application, GridView


STATION = Attribute("categorical", meaning="Station")
HOUR = Attribute("quantitative", meaning="Hour", temporal=True, unit="h")
TEMPERATURE = Attribute("quantitative", meaning="Temperature", unit="K")
REPORTS = Table("Report", {
    "station": STATION, "hour": HOUR,
    "revision": Attribute("quantitative", meaning="Revision"),
    "temperature": TEMPERATURE,
    "reference": TEMPERATURE,
}, key=("station", "hour", "revision"))
CHANGES = Table("Request", {
    "station": STATION, "issue": HOUR,
    "change": Attribute("quantitative", meaning="Temperature difference", unit="K"),
}, key=("station", "issue"))
LATER = {("A", 10): ("A", 9, 0), ("B", 10): ("B", 9, 0)}
EARLIER = {("B", 10): ("B", 8, 0), ("A", 10): ("A", 8, 0)}


def reports(values, scans):
    records = [dict(station=s, hour=t, revision=r, temperature=v)
               for (s, t, r), v in values]

    def scan(names):
        scans.append(names)
        return rows(records)(names)

    return Dataset("static", {"reports": REPORTS}).bind(reports=scan)["reports"]


def permitted(request, role, part, name, key):
    return (part == "reports" and name == "temperature"
            and key[0] == request[0] and key[2] == 0)


def test_repeated_quantity_keeps_both_roles_order_and_occurrences():
    calls, scans = [], []

    def difference(*, earlier, later):
        calls.append((earlier, later))
        return {"change": later - earlier}

    change = Application(difference, source=REPORTS, destination=CHANGES, arguments={
        "later": ("temperature", LATER), "earlier": ("temperature", EARLIER),
    })
    requested = [("B", 10), ("A", 10), ("B", 10)]
    observed = [(("A", 8, 0), 280), (("B", 9, 0), 278),
                (("A", 9, 0), 283), (("B", 8, 0), 282)]
    assert not calls and not scans
    for order, revised in [(observed, 999), (observed[::-1], 999), (observed[::-1], -1)]:
        bound = reports([*order, (("A", 9, 1), revised)], scans)
        result = change.apply(bound, requested, eligible=permitted)
        assert calls == [(282, 278), (280, 283), (282, 278)]
        assert result == (
            (("B", 10), {"change": -4}),
            (("A", 10), {"change": 3}),
            (("B", 10), {"change": -4}),
        )
        assert scans == [("station", "hour", "revision", "temperature")]
        calls.clear()
        scans.clear()


def test_forbidden_dependency_in_last_request_prevents_all_reads_and_calls():
    scans, calls, checks = [], [], []
    withheld = {**EARLIER, ("B", 10): ("B", 8, 1)}
    change = Application(lambda **kw: calls.append(kw), REPORTS, CHANGES, {
        "later": ("temperature", LATER), "earlier": ("temperature", withheld),
    })

    def policy(*args):
        checks.append(args)
        return permitted(*args)

    bound = reports([], scans)
    with pytest.raises(ValueError, match=r"Ineligible 'earlier'.*'B', 10.*reports.temperature.*'B', 8, 1"):
        change.apply(bound, list(LATER), eligible=policy)
    assert checks == [
        (("A", 10), "later", "reports", "temperature", ("A", 9, 0)),
        (("A", 10), "earlier", "reports", "temperature", ("A", 8, 0)),
        (("B", 10), "later", "reports", "temperature", ("B", 9, 0)),
        (("B", 10), "earlier", "reports", "temperature", ("B", 8, 1)),
    ]
    with pytest.raises(ValueError, match="Ineligible 'later'.*held_out"):
        change.apply(replace(bound, name="held_out"), [("A", 10)], eligible=permitted)
    with pytest.raises(ValueError, match="Ineligible"):
        change.apply(bound, [("A", 10)], eligible=lambda *args: "no")
    assert not calls and not scans


def test_shared_address_still_needs_permission_for_each_role_and_request():
    scans = []
    key = ("A", 8, 0)
    both = dict.fromkeys(LATER, key)
    change = Application(lambda **kw: pytest.fail("operation ran"), REPORTS, CHANGES, {
        "a": ("temperature", both), "b": ("temperature", both),
    })
    with pytest.raises(ValueError, match="Ineligible 'b'.*'B'"):
        change.apply(reports([], scans), list(LATER),
                     eligible=lambda q, role, *rest: role == "a" or q[0] == "A")
    assert not scans


def test_coverage_and_uniqueness_precede_execution_and_failed_reads_leave_no_index():
    scans, calls = [], []

    def copy(*, value):
        calls.append(value)
        return {"change": value}

    app = Application(copy, REPORTS, CHANGES, {"value": ("temperature", LATER)})
    a, b = list(LATER)
    first, second = (LATER[a], 0), (LATER[b], 4)
    with pytest.raises(KeyError, match=r"reports.*'B', 9, 0"):
        app.apply(reports([first], scans), [a, b], eligible=permitted)
    with pytest.raises(ValueError, match=r"duplicate key.*'B', 9, 0"):
        app.apply(reports([first, second, second], scans), [a, b], eligible=permitted)
    assert not calls
    # Only the requested destinations require source observations.
    assert app.apply(reports([first], scans), [a], eligible=permitted) == ((a, {"change": 0}),)
    assert calls == [0]


def test_application_owns_correspondence_and_checks_known_errors_offline():
    def identity(*, value):
        return {"change": value}

    key_map = dict(LATER)
    arguments = {"value": ("temperature", key_map)}
    app = Application(identity, REPORTS, CHANGES, arguments)
    arguments.clear()
    key_map.clear()
    assert app.arguments["value"] == ("temperature", LATER)
    with pytest.raises(TypeError):
        app.arguments["value"][1][("A", 10)] = ("B", 9, 0)
    with pytest.raises(TypeError):
        app.arguments["other"] = ("temperature", EARLIER)
    with pytest.raises(TypeError, match="value"):
        replace(app, arguments={"typo": ("temperature", LATER)})
    with pytest.raises(ValueError, match="Unknown source attribute.*missing"):
        replace(app, arguments={"value": ("missing", LATER)})
    with pytest.raises(ValueError, match="Destination keys differ.*other"):
        replace(app, arguments={**app.arguments, "other": ("temperature", {})})
    with pytest.raises(ValueError, match="3 destination keys"):
        replace(app, destination=replace(CHANGES, cardinality=3))
    with pytest.raises(ValueError, match="Source.*value.*tuple key"):
        replace(app, arguments={"value": ("temperature", {("A", 10): ("A", 9)})})
    with pytest.raises(ValueError, match="Destination.*value.*tuple key"):
        replace(app, arguments={"value": ("temperature", {("A",): ("A", 9, 0)})})
    scans = []
    bound = reports([], scans)
    with pytest.raises(KeyError, match="Unmapped destination"):
        app.apply(bound, [("X", 10)], eligible=permitted)
    celsius = replace(REPORTS, attributes={**REPORTS.attributes,
                                         "temperature": replace(TEMPERATURE, unit="°C")})
    with pytest.raises(ValueError, match="source"):
        app.apply(replace(bound, description=celsius), list(LATER), eligible=permitted)
    assert app.apply(bound, [], eligible=permitted) == ()
    assert not scans


def test_boolean_address_cannot_read_a_numeric_key_or_its_permissions():
    scans = []
    app = Application(lambda **kw: pytest.fail("operation ran"), REPORTS, CHANGES, {
        "value": ("temperature", {(True, 10): (True, 9, 0)}),
    })
    bound = reports([((1, 9, 0), 17)], scans)
    with pytest.raises(KeyError, match="Unmapped destination"):
        app.apply(bound, [(1, 10)], eligible=permitted)
    assert not scans
    with pytest.raises(KeyError, match=r"missing source key.*True"):
        app.apply(bound, [(True, 10)], eligible=permitted)


def test_study_lookup_returns_multiple_checked_outputs_for_only_requested_keys():
    archive = {"A": {"valid": True, "values": (2, 3)}, "B": {"valid": False, "values": (0, 0)}}
    inputs = Table("Record", {"id": STATION}, key=("id",))
    outputs = Table("Product", {
        "values": replace(TEMPERATURE, axes=("level",)),
        "valid": Attribute("categorical", meaning="Available", levels=(True, False)),
    }, dimensions={"level": 2}, cardinality=2)
    bound = Dataset("static", {"items": inputs}).bind(items=rows([{"id": "B"}, {"id": "A"}]))
    reads = []

    def lookup(*, station):
        reads.append(station)
        return archive[station]

    app = Application(lookup, inputs, outputs, {"station": ("id", {(0,): ("A",), (1,): ("B",)})})
    with pytest.raises(ValueError, match="cardinality"):
        replace(app, arguments={"station": ("id", {(0,): ("A",), (2,): ("B",)})})

    def run():
        return app.apply(bound["items"], [(0,)], eligible=lambda q, role, part, name, k: k == ("A",))

    assert run() == (((0,), {"values": (2, 3), "valid": True}),)
    assert reads == ["A"]
    del archive["A"]["valid"]
    with pytest.raises(ValueError, match=r"Expected outputs.*valid.*\(0,\)"):
        run()
    archive["A"]["valid"] = 1
    with pytest.raises(ValueError, match=r"Output 'valid'.*\(0,\).*Invalid label"):
        run()
    archive["A"] = {"valid": True, "values": (2,)}
    with pytest.raises(ValueError, match=r"Output 'values'.*\(0,\).*shape"):
        run()


def test_operation_on_a_grid_view_receives_only_declared_channels_by_key():
    unit = Attribute("quantitative", meaning="Reading")
    frames = Table("Frame", {"id": STATION, **dict.fromkeys("abcd", unit),
                             "label": STATION}, key=("id",))
    grid = Grid.uniform(axes=(("row", 1), ("column", 2)), origin=(0, 0),
                        step=(1, 1), frame="image", unit="pixel")
    view = GridView(frames, grid, {
        "x": {(0, 0): "b", (0, 1): "a"}, "y": {(0, 0): "c", (0, 1): "d"},
    })
    data = Dataset("static", {"train": frames}).bind(train=columns({
        "id": ["B", "A"], "a": [1, 2], "b": [3, 4], "c": [5, 6], "d": [7, 8],
    }))
    table = view.bind(data["train"])

    def combine(**channels):
        assert list(channels.items()) == [("left", ((4, 2),)), ("right", ((5, 7),))]
        return {"sum": channels["left"][0][0] + channels["right"][0][1]}

    app = Application(combine, view.destination, Table("Result", {"sum": unit}), {
        "left": ("x", {(0,): ("A",)}), "right": ("y", {(0,): ("B",)}),
    })
    assert app.apply(table, [(0,)], eligible=lambda *args: True) == (((0,), {"sum": 11}),)
