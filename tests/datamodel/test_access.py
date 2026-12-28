"""The same keyed lookup from records, columns or a custom scan."""

from itertools import permutations

import pytest

from jrt.datamodel import Attribute, Dataset, Table, columns, rows


OBSERVATIONS = [
    {"station": 7, "hour": 0, "temperature": 281.0},
    {"station": 7, "hour": 1, "temperature": 282.0},
    {"station": 9, "hour": 0, "temperature": 279.0},
]
READINGS = Table(
    item="One station reading",
    attributes={
        "station": Attribute("categorical", meaning="Station ID"),
        "hour": Attribute("quantitative", meaning="Elapsed time", unit="h", temporal=True),
        "temperature": Attribute("quantitative", meaning="Temperature", unit="K"),
    },
    key=("station", "hour"),
)
ARCHIVE = Dataset(availability="static", parts={"obs": READINGS})


def test_lookup_is_independent_of_layout_and_order():
    for order in permutations(OBSERVATIONS):
        packed = {name: [row[name] for row in order] for name in READINGS.attributes}
        for scan in (rows(order), columns(packed)):
            data = ARCHIVE.bind(obs=scan)
            data.check()
            for row in OBSERVATIONS:
                assert data["obs"].at((row["station"], row["hour"])) == row
            assert data["obs"].at((7, 1), names=("temperature",)) == {"temperature": 282.0}


def test_sparse_keys_do_not_require_cartesian_coverage():
    data = ARCHIVE.bind(obs=rows(OBSERVATIONS))
    data.check()
    with pytest.raises(KeyError, match=r"9, 1"):
        data["obs"].at((9, 1))


def test_recorded_zero_unavailable_and_absent_have_distinct_keyed_results():
    """KEY-03 uses a keyed validity flag even when both stored values are zero."""
    flags = Table("Temperature validity", {
        "station": READINGS.attributes["station"],
        "hour": READINGS.attributes["hour"],
        "valid": Attribute("categorical", meaning="Temperature available", levels=(False, True)),
    }, key=READINGS.key)
    catalogue = Dataset("static", {"obs": READINGS, "flags": flags})
    measurements = [
        {"station": 7, "hour": 0, "temperature": 0.0},
        {"station": 7, "hour": 1, "temperature": 0.0},
    ]
    validity = [
        {"station": 7, "hour": 1, "valid": False},
        {"station": 7, "hour": 0, "valid": True},
    ]
    for obs, mask in (
        (rows(measurements), rows(validity)),
        (columns({"station": [7, 7], "hour": [1, 0], "temperature": [0.0, 0.0]}),
         columns({"station": [7, 7], "hour": [0, 1], "valid": [True, False]})),
    ):
        data = catalogue.bind(obs=obs, flags=mask)
        data.check()
        for key, valid in [((7, 0), True), ((7, 1), False)]:
            assert data["obs"].at(key)["temperature"] == 0.0
            assert data["flags"].at(key)["valid"] is valid
        with pytest.raises(KeyError, match="9, 1"):
            data["obs"].at((9, 1))

    # Even equal-length tables cannot be aligned when one key has two flags.
    ambiguous = [validity[0], dict(validity[0], valid=True)]
    data = catalogue.bind(obs=rows(measurements), flags=rows(ambiguous))
    with pytest.raises(ValueError, match=r"flags.*duplicate key \(7, 1\).*rows 0 and 1"):
        data["flags"].at((7, 1))


def test_duplicate_key_never_selects_a_winner():
    data = ARCHIVE.bind(obs=rows([*OBSERVATIONS, OBSERVATIONS[1]]))
    for operation in (data.check, lambda: data["obs"].at((7, 1))):
        with pytest.raises(ValueError, match=r"obs.*duplicate key \(7, 1\).*rows 1 and 3"):
            operation()
    # A lookup of an unrelated key does not promise a full validation.
    assert data["obs"].at((7, 0)) == OBSERVATIONS[0]


def test_occurrence_ids_distinguish_readings_at_the_same_station_and_hour():
    readings = Table("One replicate", {
        **READINGS.attributes,
        "replicate": Attribute("categorical", meaning="Replicate ID"),
    }, key=(*READINGS.key, "replicate"))
    source = [
        dict(OBSERVATIONS[1], replicate="b", temperature=283.0),
        dict(OBSERVATIONS[1], replicate="a"),
    ]
    data = Dataset("static", {"obs": readings}).bind(obs=rows(source))
    data.check()
    assert data["obs"].at((7, 1, "a"))["temperature"] == 282.0
    assert data["obs"].at((7, 1, "b"))["temperature"] == 283.0


def test_reader_requests_key_plus_projection_without_hidden_io():
    scans = []

    def scan(names):
        scans.append(names)
        for row in OBSERVATIONS:
            yield {name: row[name] for name in names}

    data = ARCHIVE.bind(obs=scan)
    assert data.description is ARCHIVE
    repr(data)
    repr(data["obs"])
    with pytest.raises(KeyError, match="wind"):
        data["obs"].at((7, 0), names=("wind",))
    with pytest.raises(ValueError, match="key"):
        data["obs"].at((7,))
    assert not scans
    assert data["obs"].at((7, 0), names=("hour",)) == {"hour": 0}
    assert scans == [("station", "hour")]


def test_index_distinguishes_equal_rows_and_result_does_not_alias_source():
    people = Table("Person", {"name": Attribute("categorical", meaning="First name")})
    observations = [{"name": "Amy"}, {"name": "Amy"}]
    data = Dataset(availability="static", parts={"people": people}).bind(people=rows(observations))
    data.check()
    table = data["people"]
    assert list(table.items()) == [((0,), {"name": "Amy"}), ((1,), {"name": "Amy"})]
    table.at((1,))["name"] = "Eve"
    assert table.at((1,)) == {"name": "Amy"}
    with pytest.raises(KeyError):
        table.at((2,))
    with pytest.raises(ValueError):
        table.at((False,))


def test_lookup_distinguishes_row_index_from_explicit_index_column():
    attributes = {"index": Attribute("categorical", meaning="Record ID")}
    implicit = Table("Record", attributes, key="index")
    explicit = Table("Record", attributes, key=("index",))
    source = rows([{"index": 1}, {"index": 0}])
    data = Dataset("static", {"by_row": implicit, "by_id": explicit}).bind(
        by_row=source, by_id=source,
    )
    assert data["by_row"].at((0,)) == {"index": 1}
    assert data["by_id"].at((0,)) == {"index": 0}


def test_unequal_columns_cannot_truncate_the_table():
    source = columns({"station": [7, 9], "hour": [0, 1], "temperature": [281]})
    with pytest.raises(ValueError, match="length"):
        ARCHIVE.bind(obs=source).check()


def test_empty_columns_still_have_a_schema():
    with pytest.raises(ValueError, match="temperature"):
        ARCHIVE.bind(obs=columns({"station": [], "hour": []})).check()


@pytest.mark.parametrize("row, message", [
    ({"station": 7, "temperature": 2}, "hour"),
    (dict(OBSERVATIONS[1], station=None), "station"),
    (dict(OBSERVATIONS[1], hour=float("nan")), "hour"),
    (dict(OBSERVATIONS[1], temperature="hot"), "temperature"),
])
def test_invalid_observations_have_context(row, message):
    with pytest.raises(ValueError, match=f"obs.*row 1.*{message}"):
        ARCHIVE.bind(obs=rows([OBSERVATIONS[0], row])).check()


def test_unprojected_values_are_left_unread():
    source = rows([{"station": 7, "hour": 0}])
    table = ARCHIVE.bind(obs=source)["obs"]
    assert table.at((7, 0), names=("hour",)) == {"hour": 0}
    with pytest.raises(ValueError, match="temperature"):
        table.at((7, 0))


def test_one_shot_iterators_are_rejected_instead_of_disappearing_after_a_check():
    with pytest.raises(TypeError, match="repeatable"):
        rows(iter(OBSERVATIONS))


def test_bad_scanner_output_is_reported():
    with pytest.raises(ValueError, match="mapping"):
        ARCHIVE.bind(obs=lambda names: [[7, 0, 281]]).check()


def test_a_missing_column_does_not_call_a_default_factory():
    from collections import defaultdict

    row = defaultdict(int, station=9, hour=1)
    with pytest.raises(ValueError, match="temperature"):
        ARCHIVE.bind(obs=rows([row])).check()
    assert "temperature" not in row


def test_boolean_does_not_locate_an_integer_identifier():
    table = ARCHIVE.bind(obs=rows([dict(OBSERVATIONS[0], station=1)]))["obs"]
    with pytest.raises(KeyError):
        table.at((True, 0))


def test_lookup_distinguishes_boolean_and_numeric_duplicates():
    for stored, absent in ((1, True), (False, 0)):
        reading = dict(OBSERVATIONS[0], station=stored)
        table = ARCHIVE.bind(obs=rows([reading, reading]))["obs"]
        with pytest.raises(KeyError, match=rf"\({absent}, 0\)"):
            table.at((absent, 0))
        with pytest.raises(ValueError, match=rf"duplicate key \({stored}, 0\).*rows 0 and 1"):
            table.at((stored, 0))
