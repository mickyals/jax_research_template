"""Check declarations separately from membership in actual node sets."""

from dataclasses import replace

import pytest

from jrt.datamodel import Attribute, Dataset, Network, Table, Tree, columns


ID = Attribute("categorical", meaning="Station identifier")
STATIONS = Table("Station", {"station": ID}, key=("station",))
JOURNEYS = Table("Journey", {
    "journey": Attribute("categorical", meaning="Journey ID"),
    "origin": ID, "destination": ID,
    "duration": Attribute("quantitative", meaning="Travel time", temporal=True, unit="min"),
}, key=("journey",))
ROUTES = Network("stations", "journeys", ("origin", "destination"), directed=True)


def transport(relation=ROUTES, stations=STATIONS):
    return Dataset(availability="static", parts={
        "routes": relation, "stations": stations, "journeys": JOURNEYS,
    })


def bind(nodes, edges, relation=ROUTES):
    return transport(relation).bind(
        stations=columns({"station": nodes}),
        journeys=columns({
            "journey": list(range(len(edges))),
            "origin": [a for a, b in edges],
            "destination": [b for a, b in edges],
            "duration": [12 + i for i in range(len(edges))],
        }),
    )


def test_parallel_journeys_directed_loops_and_isolates():
    data = bind([7, 9, 10], [(7, 9), (7, 9), (9, 9)])
    data.check()
    assert data["journeys"].at((1,))["duration"] == 13
    assert [row["journey"] for row in data["routes"].outgoing(7)] == [0, 1]
    assert [row["journey"] for row in data["routes"].outgoing(9)] == [2]
    assert list(data["routes"].outgoing(10)) == []
    assert JOURNEYS.time_keys == ()


def test_endpoint_names_are_owned_and_revalidated_on_replacement():
    endpoints = ["origin", "destination"]
    source = transport(replace(ROUTES, endpoints=endpoints))
    endpoints.reverse()
    with pytest.raises(ValueError, match="routes.*destination"):
        replace(source, parts={**source.parts, "journeys": Table("Trip", {"origin": ID})})
    assert source.parts["routes"].endpoints == ("origin", "destination")


@pytest.mark.parametrize("fields, message", [
    ({"endpoints": ["origin"]}, "two"), ({"directed": "no"}, "directed"),
    ({"nodes": "missing"}, "missing"), ({"links": "missing"}, "missing"),
    ({"endpoints": ("origin", "station")}, "station"),
])
def test_bad_network_references_fail_without_data(fields, message):
    with pytest.raises((TypeError, ValueError), match=message):
        transport(replace(ROUTES, **fields))


def test_one_endpoint_cannot_refer_to_half_a_composite_key():
    with pytest.raises(ValueError, match="single"):
        transport(stations=replace(JOURNEYS, key=("origin", "destination")))


def test_missing_destination_reports_network_journey_and_endpoint_without_repair():
    data = bind([7, 9], [(7, 9), (9, 42)])
    with pytest.raises(ValueError, match=r"routes.*journeys.*1.*destination.*42"):
        data.check()
    assert data["journeys"].at((1,))["destination"] == 42


def test_undirected_incidence_has_no_source():
    routes = bind([7, 9], [(7, 9), (9, 9)], replace(ROUTES, directed=False))["routes"]
    assert [r["journey"] for r in routes.incident(9)] == [0, 1]
    with pytest.raises(ValueError, match="directed"):
        list(routes.outgoing(9))


TREE = Tree("stations", "journeys", ("origin", "destination"))


def test_single_node_and_branching_tree():
    bind([0], [], TREE).check()
    bind([0, 1, 2], [(0, 1), (2, 1)], TREE).check()
    bind([0, 1, 2], [(1, 0), (1, 2)], replace(TREE, directed=True)).check()


@pytest.mark.parametrize("nodes, edges, directed", [
    ([], [], False),
    ([1], [(1, 1)], False),
    ([1, 2, 3, 4], [(1, 2), (2, 3), (3, 1)], False),
    ([1, 2, 3], [(1, 2), (1, 2)], False),
    ([1, 2, 3], [(1, 2), (3, 2)], True),
    ([1, 2, 3, 4], [(1, 2), (3, 4), (4, 3)], True),
])
def test_tree_needs_more_than_an_edge_count(nodes, edges, directed):
    with pytest.raises(ValueError, match="tree"):
        bind(nodes, edges, replace(TREE, directed=directed)).check()


def test_a_boolean_endpoint_does_not_reference_an_integer_station():
    data = bind([1, 2], [(True, 2)])
    with pytest.raises(ValueError, match="origin.*True"):
        data.check()
    assert list(data["routes"].outgoing(1)) == []


def test_links_to_implicit_indices_follow_the_node_lookup_rules():
    archive = transport(stations=replace(STATIONS, key="index"))

    def snapshot(destination):
        return archive.bind(
            stations=columns({"station": [7, 9]}),
            journeys=columns({"journey": [1], "origin": [0],
                              "destination": [destination], "duration": [5]}),
        )

    snapshot(1).check()
    with pytest.raises(ValueError, match="destination"):
        snapshot(1.0).check()
