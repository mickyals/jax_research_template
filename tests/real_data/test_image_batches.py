"""Follow both bound tutorial parts through the shared image reader."""

from dataclasses import replace
from itertools import islice

from jrt.data import CatalogueSplit
from jrt.data.classification import ClassBatches
from jrt.datamodel import Attribute, Dataset, rows
from jrt.representation import ClassIndex, GridView

from .test_mnist import tutorial


def test_labelled_batches_preserve_member_and_row_across_layouts(tutorial):
    # Both members start at row zero. Keep their addresses distinct within
    # the snapshot verified by the tutorial fixture.
    records, expected = [], {}
    for part, preview in tutorial["examples"].items():
        member = tutorial["files"][part]
        source = tutorial["data"][part]
        for (i,), row in islice(source.items(), len(preview)):
            records.append(dict(row, address=f"{member}/{i}", part=part))
        # The tutorial's original CSV preview is independent of its scanner.
        expected[part] = {f"{member}/{i}": tuple(map(int, values))
                          for i, values in enumerate(preview)}

    native = tutorial["train"]
    table = replace(native, key=("address",), cardinality=sum(map(len, expected.values())),
                    attributes={**native.attributes,
                                "address": Attribute("categorical", meaning="Member and row"),
                                "part": Attribute("categorical", meaning="Archive split")})
    bound = Dataset("static", {"images": table}).bind(images=rows(records[::-1]))
    grid = tutorial["grid"]
    positions = {divmod(i, grid.shape[1]): name for i, name in enumerate(tutorial["pixel_names"])}
    view = GridView(table, grid, {"grey": positions})
    label = native.attributes["label"]
    classes = ClassIndex(label, labels=label.levels[::-1])
    reader = ClassBatches(view.bind(bound["images"]), view.channels, classes, CatalogueSplit("part"),
                            reference="label", evaluation="test")
    # Bind a native indexed layout directly from the independent CSV preview.
    width = grid.shape[1]
    arrays = [dict(address=key, part=part, label=label,
                   grey=[values[i:i+width] for i in range(0, len(values), width)])
              for part, entries in expected.items() for key, (label, *values) in entries.items()]
    indexed = Dataset("static", {"images": view.destination}).bind(images=rows(arrays))
    direct = ClassBatches(indexed["images"], view.channels, classes, CatalogueSplit("part"),
                          reference="label", evaluation="test")
    assert direct.coverage == reader.coverage and direct.partitions == reader.partitions
    training = [r[0] for r in expected["train"].values()]
    assert list(reader.coverage.items()) == [(k, training.count(k)) for k in label.levels]
    for part, originals in expected.items():
        assert reader.partitions[part] == tuple(originals)
        seen = []
        streams = (r.stream(part, 4).batches(0) for r in (reader, direct))
        for batch, other in zip(*streams, strict=True):
            x, y, mask = reader.arrays(batch)
            assert batch.keys == other.keys
            assert all((a == b).all() for a, b in zip((x, y, mask), direct.arrays(other), strict=True))
            assert mask.tolist() == [i < len(batch.keys) for i in range(4)]
            assert not x[~mask].any() and not y[~mask].any()
            for i, key in enumerate(batch.keys):
                truth, *pixels = originals[key]
                assert classes.decode(y[i]) == truth, key
                assert x[i].ravel().tolist() == pixels, key
                seen.append(key)
        assert seen == list(originals)
