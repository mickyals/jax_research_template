"""Read, replace and bind descriptions without touching observations."""

from dataclasses import replace
from datetime import datetime, timezone

import pytest

from jrt.datamodel import Attribute, Dataset, Network, Table, rows


STATION = Attribute("categorical", meaning="Station ID")
TIME = Attribute("quantitative", meaning="Elapsed time", unit="h",
                 temporal=True, ordering="sequential")
TEMP = Attribute("quantitative", meaning="Air temperature", unit="K", ordering="sequential")
TABLE = Table("One reading", {"station": STATION, "hour": TIME, "temperature": TEMP},
              key=("station", "hour"))


def test_archive_description_needs_no_observations():
    parts = {"observations": TABLE}
    archive = Dataset(availability="static", parts=parts)
    parts.clear()

    def forbidden(names):
        raise AssertionError("Opening the source during inspection")

    data = archive.bind(observations=forbidden)
    summary = data.description.describe()
    for text in ("static", "One reading", "multidimensional table", "items", "attributes",
                 "station", "hour", "temperature", "Air temperature", "K", "categorical",
                 "sequential", "temporal key", "time-varying", "value", "spatial"):
        assert text in summary
    assert archive.parts["observations"] is TABLE
    with pytest.raises(TypeError):
        archive.parts["x"] = TABLE


def test_parts_are_local_names_and_network_requires_no_third_source():
    network = Network("nodes", "links", ("a", "b"))
    parts = {"nodes": Table("Station", {"id": STATION}, key=("id",)),
             "links": Table("Trip", {"id": TIME, "a": STATION, "b": STATION}, key=("id",)),
             "network": network}
    dataset = Dataset(availability="static", parts=parts)
    with pytest.raises(ValueError, match="network.*nodes"):
        replace(dataset, parts={k: v for k, v in parts.items() if k != "nodes"})
    with pytest.raises(ValueError, match="links"):
        dataset.bind(nodes=rows([]))
    with pytest.raises(ValueError, match="network"):
        dataset.bind(nodes=rows([]), links=rows([]), network=rows([]))
    data = dataset.bind(nodes=rows([]), links=rows([]))
    assert data["network"].nodes is data["nodes"]
    assert data["network"].links is data["links"]
    assert "undirected" in dataset.describe()


def test_temporal_values_do_not_imply_time_varying_or_dynamic():
    timed = Table("Journey", {"duration": TIME})
    dataset = Dataset(availability="dynamic", parts={"trips": timed})
    summary = dataset.describe()
    assert timed.time_keys == ()
    assert "temporal value" in summary
    assert "time-varying" not in summary
    assert "implicit" in summary


def test_publication_cutoff_is_a_consumer_choice_on_the_same_observation():
    def utc(minute):
        return datetime(2026, 1, 1, 9, minute, tzinfo=timezone.utc)

    reports = Table("Reading", {
        "station": STATION,
        "observed_at": Attribute("quantitative", meaning="Observed", temporal=True),
        "published_at": Attribute("quantitative", meaning="Published", temporal=True),
        "temperature": TEMP,
    }, key=("station", "observed_at"))
    record = {"station": 7, "observed_at": utc(0), "published_at": utc(15), "temperature": 281}
    fixed = Dataset(availability="static", parts={"reports": reports})
    feed = replace(fixed, availability="dynamic")
    key = (7, utc(0))
    with pytest.raises(KeyError):
        feed.bind(reports=rows([]))["reports"].at(key)
    for dataset in (fixed, feed):
        reading = dataset.bind(reports=rows([record]))["reports"].at(key)
        assert reading == record
        assert [reading["published_at"] <= t for t in (utc(5), utc(15))] == [False, True]
        assert dataset.parts["reports"].time_keys == ("observed_at",)
    assert fixed.availability == "static"


def test_markdown_keeps_an_attribute_in_one_cell():
    table = Table("Sensor", {"x": Attribute("quantitative", meaning="a | b\n<c>")})
    summary = Dataset(availability="static", parts={"measurements": table}).describe()
    assert r"a \| b" in summary
    assert "<c>" not in summary


def test_unknown_availability_or_part_type():
    with pytest.raises(ValueError, match="availability"):
        Dataset(availability="time+1H", parts={"obs": TABLE})
    with pytest.raises(TypeError, match="obs"):
        Dataset(availability="static", parts={"obs": {}})
