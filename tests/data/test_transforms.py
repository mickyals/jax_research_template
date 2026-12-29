"""REG-02. Inspect the fitted layout before constructing any model."""

import pytest

from jrt.data import TableSource, fit_inputs, partition
from jrt.representation import Vector


def test_test_only_city_cannot_enter_training_vocabulary():
    features = ("area", "bedrooms", "location", "age")
    rows = [dict(house_id=key, area=100 + i, bedrooms=2, location=city,
                 age=10 - i, price=350000 + i * 50000)
            for i, (key, city) in enumerate(zip("ABCDE", ("West", "East", "North",
                                                         "Valley", "South"), strict=True))]
    vector = Vector(standardize=("area", "age"), one_hot=("location",), unknown_category="error")
    index, _ = TableSource().read(rows, None, features, "price", {}, key="house_id", categorical=vector.one_hot)
    parts = partition(index, lambda keys, seed: {"train": "BCA", "validation": "D", "test": "E"},
                      42, "test")

    fitted = fit_inputs(vector, features, index, parts)
    assert fitted.vocabulary == {"location": ("East", "North", "West")}
    assert fitted.columns == (("area",), ("bedrooms",), ("location", "East"),
                              ("location", "North"), ("location", "West"), ("age",))
    assert fitted.encode([index["B"]]).tolist() == [[0., 2., 1., 0., 0., 0.]]
    for key in ("D", "E"):
        with pytest.raises(ValueError, match="Unknown category.*location"):
            fitted.encode([index[key]])
    assert fitted.vocabulary == {"location": ("East", "North", "West")}
