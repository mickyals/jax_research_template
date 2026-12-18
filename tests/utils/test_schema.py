"""Test field validation and how Schema reports configuration errors."""

from copy import deepcopy
from dataclasses import FrozenInstanceError

import pytest

from jrt.utils.schema import Field, Schema, ValidationError


# ---------------------------------------------------------------------------
# Notebook inspection
# ---------------------------------------------------------------------------

def test_schema_table_distinguishes_presence_from_nullability():
    """Show one level in declaration order, including required sections."""
    schema = Schema({
        "training": Schema({"epochs": int}),
        "seed<1": Field(int, required=False, nullable=True),
        "notes": Field(str, required=True, nullable=True),
    })

    table = schema._repr_html_()
    assert "epochs" not in table
    assert table.index("training") < table.index("seed&lt;1") < table.index("notes")
    assert "<td>section</td><td>yes</td><td>no</td>" in table
    assert "<td>int</td><td>no</td><td>yes</td>" in table
    assert "<td>str</td><td>yes</td><td>yes</td>" in table


# ---------------------------------------------------------------------------
# Representation invariants and ownership of rules
# ---------------------------------------------------------------------------

def test_schema_copies_rule_bindings_and_preserves_declared_rules():
    """Only bare types need conversion. Explicit fields and children are shared."""
    seed = Field(int, required=False)
    training = Schema({"epochs": int})
    rules = {"name": str, "seed": seed, "training": training}
    schema = Schema(rules)
    rules.clear()

    assert list(schema.rules) == ["name", "seed", "training"]
    assert schema.rules["name"] == Field(str)
    assert schema.rules["seed"] is seed
    assert schema.rules["training"] is training


def test_schema_rules_are_read_only_at_every_level():
    """Sharing a child schema cannot give callers a way to rewrite its rules."""
    child = Schema({"epochs": int})
    experiment = Schema({"training": child})

    with pytest.raises(TypeError):
        experiment.rules["seed"] = int
    with pytest.raises(TypeError):
        del experiment.rules["training"]
    with pytest.raises(TypeError):
        experiment.rules["training"].rules["epochs"] = Field(str)

    assert experiment({"training": {"epochs": 3}}) is None
    with pytest.raises(ValidationError, match="training.epochs"):
        experiment({"training": {"epochs": "three"}})


def test_schema_rules_cannot_be_rebound_or_deleted():
    """Protect the attribute as well as the individual rule bindings."""
    schema = Schema({"seed": int})
    with pytest.raises(AttributeError):
        schema.rules = {}
    with pytest.raises(AttributeError):
        del schema.rules

    assert schema({"seed": 1}) is None


def test_field_settings_are_frozen():
    """A shared field keeps the settings it was constructed with."""
    field = Field(int, minimum=1)

    with pytest.raises(FrozenInstanceError):
        field.minimum = 0


def test_field_snapshots_the_supplied_choices():
    """Editing the original choice list cannot change an existing schema."""
    choices = ["lower", "higher"]
    schema = Schema({"better": Field(str, choices=choices)})
    choices.append("sideways")

    assert schema.rules["better"].choices == ("lower", "higher")
    assert schema({"better": "lower"}) is None
    with pytest.raises(ValidationError, match="better"):
        schema({"better": "sideways"})


# ---------------------------------------------------------------------------
# Field names
# ---------------------------------------------------------------------------

def test_schema_reports_all_unknown_fields():
    """A single error identifies all extra keys in a stable order."""
    schema = Schema({"epochs": int})
    config = {"epochs": 100, "seed": 42, "batch_size": 32}

    with pytest.raises(ValidationError) as exc_info:
        schema(config)

    assert exc_info.value.errors == (
        "Unknown field 'batch_size'.",
        "Unknown field 'seed'.",
    )


# ---------------------------------------------------------------------------
# Required, optional, and nullable fields
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rule", [int, Field(int), Field(int, nullable=True)])
def test_required_field_must_be_present(rule):
    """Allowing None still requires the caller to supply the key."""
    schema = Schema({"seed": rule})

    with pytest.raises(ValidationError, match="Missing required field 'seed'"):
        schema({})


@pytest.mark.parametrize("nullable", [False, True])
def test_optional_field_can_be_omitted_without_inserting_a_default(nullable):
    """An absent option stays absent so a later resolver can apply its default."""
    schema = Schema({
        "epochs": int,
        "seed": Field(int, required=False, nullable=nullable),
    })
    config = {"epochs": 10}

    assert schema.validate(config) is None
    assert config == {"epochs": 10}


@pytest.mark.parametrize("required", [True, False])
def test_nullable_field_preserves_explicit_none(required):
    """An explicit null can disable an activation even if it has a default."""
    schema = Schema({"activation": Field(str, required=required, nullable=True)})
    config = {"activation": None}

    assert schema(config) is None
    assert config == {"activation": None}


@pytest.mark.parametrize("rule", [int, Field(int), Field(int, required=False)])
def test_non_nullable_field_rejects_explicit_none(rule):
    """A key supplied with None is present, so this is a value error."""
    schema = Schema({"seed": rule})

    with pytest.raises(ValidationError, match="Field 'seed' expects int, got NoneType"):
        schema({"seed": None})


def test_optional_nullable_field_still_checks_supplied_values():
    """Only None bypasses type checking. Zero is valid and False is a boolean."""
    schema = Schema({"seed": Field(int, required=False, nullable=True)})

    assert schema({"seed": 0}) is None
    with pytest.raises(ValidationError, match="Field 'seed' expects int, got bool"):
        schema({"seed": False})


# ---------------------------------------------------------------------------
# Boolean flags and integer settings
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("value", [True, False])
def test_integer_field_rejects_booleans(value):
    """A boolean flag cannot supply an epoch count."""
    # Python considers bool a subclass of int, so isinstance alone misses this.
    schema = Schema({"epochs": int})

    with pytest.raises(ValidationError, match="Field 'epochs' expects int, got bool"):
        schema.validate({"epochs": value})


@pytest.mark.parametrize("value", [0, 1])
def test_boolean_field_rejects_integers(value):
    """A flag requires an explicit boolean even when the number is zero or one."""
    schema = Schema({"shuffle": bool})

    with pytest.raises(ValidationError, match="Field 'shuffle' expects bool, got int"):
        schema({"shuffle": value})


@pytest.mark.parametrize("seed, shuffle", [(0, False), (1, True)])
def test_integer_and_boolean_fields_accept_their_own_types(seed, shuffle):
    """Equal values such as 0 and False are valid in their respective fields."""
    schema = Schema({"seed": int, "shuffle": bool})

    assert schema({"seed": seed, "shuffle": shuffle}) is None


# ---------------------------------------------------------------------------
# Inclusive and exclusive numeric bounds
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bound, below, equal, above",
    [
        ("minimum", False, True, True),
        ("maximum", True, True, False),
        ("greater_than", False, False, True),
        ("less_than", True, False, False),
    ],
)
def test_numeric_bounds_at_and_around_zero(bound, below, equal, above):
    """Zero is a real boundary, even though it is false in a boolean check."""
    field = Field(int, **{bound: 0})

    assert field.accepts(-1) is below
    assert field.accepts(0) is equal
    assert field.accepts(1) is above


def test_dropout_accepts_zero_and_excludes_one():
    """Combine an inclusive lower bound with an exclusive upper bound."""
    field = Field(float, minimum=0, less_than=1)

    assert field.accepts(0.0)
    assert field.accepts(0.5)
    assert field.errors_for(-0.1) == ["must be at least 0."]
    assert field.errors_for(1.0) == ["must be less than 1."]


@pytest.mark.parametrize("bound", ["minimum", "maximum", "greater_than", "less_than"])
def test_nan_cannot_satisfy_a_numeric_bound(bound):
    """NaN fails every ordered comparison, including equality at a bound."""
    field = Field(float, **{bound: 0})

    assert not field.accepts(float("nan"))


# ---------------------------------------------------------------------------
# Permitted values and interactions with other field rules
# ---------------------------------------------------------------------------

def test_choices_require_an_exact_match():
    """A metric must declare which direction indicates improvement."""
    direction = Field(str, choices=("higher", "lower"))

    assert direction.accepts("higher")
    assert direction.accepts("lower")
    assert not direction.accepts("high")


def test_constraints_only_run_after_presence_nullability_and_type_checks():
    """Allow omission and None, but reject a boolean before comparing it to 1."""
    schema = Schema({
        "workers": Field(int, required=False, nullable=True, minimum=1, choices=(1, 2)),
    })

    assert schema({}) is None
    assert schema({"workers": None}) is None
    assert schema({"workers": 2}) is None
    with pytest.raises(ValidationError) as exc_info:
        schema({"workers": True})
    assert exc_info.value.errors == ("Field 'workers' expects int, got bool.",)


def test_constraints_report_every_violation_in_schema_order():
    """Keep multiple problems for one field alongside errors in other fields."""
    schema = Schema({
        "batch_size": Field(int, minimum=1, choices=(8, 16)),
        "learning_rate": Field(float, greater_than=0),
        "epochs": Field(int, maximum=100),
        "better": Field(str, choices=("higher", "lower")),
    })
    config = {"batch_size": 0, "learning_rate": 0.0, "epochs": 101, "better": "sideways"}

    with pytest.raises(ValidationError) as exc_info:
        schema.validate(config)

    assert exc_info.value.errors == (
        "Field 'batch_size' must be at least 1.",
        "Field 'batch_size' must be one of (8, 16).",
        "Field 'learning_rate' must be greater than 0.",
        "Field 'epochs' must be at most 100.",
        "Field 'better' must be one of ('higher', 'lower').",
    )


# ---------------------------------------------------------------------------
# Custom field validators
# ---------------------------------------------------------------------------

def is_power_of_two(value: int) -> bool:
    """A positive power of two has exactly one set bit in binary."""
    return value > 0 and value.bit_count() == 1


def test_custom_validator_checks_a_rule_supplied_by_the_caller():
    """The same integer can be valid for one experiment and invalid for another."""
    batch_size = Field(int, minimum=1, validator=is_power_of_two)

    assert batch_size.accepts(32)
    assert not batch_size.accepts(24)
    assert Field(int, minimum=1).accepts(24)


def test_custom_errors_join_the_other_field_errors():
    """Report the field and failing rule alongside unrelated errors."""
    schema = Schema({
        "batch_size": Field(int, validator=is_power_of_two),
        "epochs": Field(int, minimum=1),
    })

    with pytest.raises(ValidationError) as exc_info:
        schema({"batch_size": 24, "epochs": 0})

    assert exc_info.value.errors == (
        "Field 'batch_size' failed custom validation (is_power_of_two).",
        "Field 'epochs' must be at least 1.",
    )


def test_custom_validator_only_runs_on_present_values_that_pass_builtin_checks():
    """Record calls to verify that the validator runs once per eligible value."""
    calls = []

    def check_workers(value):
        calls.append(value)
        return True

    schema = Schema({
        "workers": Field(
            int, required=False, nullable=True, minimum=1, validator=check_workers
        ),
    })

    assert schema({}) is None
    assert schema({"workers": None}) is None
    for invalid in (True, "four", 0):
        with pytest.raises(ValidationError):
            schema({"workers": invalid})

    assert schema({"workers": 4}) is None
    assert calls == [4]


def test_custom_validator_must_be_callable():
    """Catch a misconfigured rule when the field is created."""
    with pytest.raises(TypeError, match="validator must be callable"):
        Field(int, validator="is_power_of_two")


def test_custom_validator_must_return_a_boolean():
    """A forgotten return statement is a bug in the validator."""

    def missing_return(value):
        pass

    with pytest.raises(TypeError, match="bool"):
        Field(int, validator=missing_return).accepts(8)


def test_bug_in_custom_validator_propagates():
    """Keep unexpected exceptions visible to the author of the rule."""

    def broken(value):
        raise RuntimeError("bug in validator")

    schema = Schema({"epochs": Field(int, validator=broken)})
    with pytest.raises(RuntimeError, match="bug in validator"):
        schema({"epochs": 3})


# ---------------------------------------------------------------------------
# Recursive validation of nested configurations
# ---------------------------------------------------------------------------

@pytest.fixture
def experiment_schema():
    """Three levels of rules, ending in ordinary fields."""
    optimizer = Schema({"learning_rate": Field(float, greater_than=0)})
    training = Schema({"optimizer": optimizer, "epochs": Field(int, minimum=1)})
    return Schema({"training": training, "seed": int})


def test_nested_schema_accepts_a_valid_experiment(experiment_schema):
    """Each child receives only its own part of the configuration."""
    config = {
        "training": {"optimizer": {"learning_rate": 0.001}, "epochs": 10},
        "seed": 42,
    }

    original = deepcopy(config)

    assert experiment_schema(config) is None
    assert config == original


def test_nested_errors_include_paths_and_validation_resumes_at_each_parent(experiment_schema):
    """After checking learning_rate, return to training, then to the root."""
    config = {
        "training": {"optimizer": {"learning_rate": 0.0}, "epochs": 0},
        "seed": True,
    }

    original = deepcopy(config)

    with pytest.raises(ValidationError) as exc_info:
        experiment_schema.validate(config)

    assert config == original
    assert exc_info.value.errors == (
        "Field 'training.optimizer.learning_rate' must be greater than 0.",
        "Field 'training.epochs' must be at least 1.",
        "Field 'seed' expects int, got bool.",
    )


def test_nested_typo_reports_both_unknown_and_missing_keys(experiment_schema):
    """A spelling mistake leaves the expected key missing in the same branch."""
    config = {
        "training": {"optimizer": {"lerning_rate": 0.01}, "epochs": 5},
        "seed": 0,
    }

    with pytest.raises(ValidationError) as exc_info:
        experiment_schema(config)

    assert exc_info.value.errors == (
        "Unknown field 'training.optimizer.lerning_rate'.",
        "Missing required field 'training.optimizer.learning_rate'.",
    )


def test_missing_section_and_wrong_section_type_have_distinct_errors():
    """Stop at a malformed section and continue checking its siblings."""
    split = Schema({"fraction": float})
    schema = Schema({"train": split, "test": split})

    with pytest.raises(ValidationError) as exc_info:
        schema({"test": 0.2})

    assert exc_info.value.errors == (
        "Missing required field 'train'.",
        "Field 'test' expects a mapping, got float.",
    )


def test_plain_dictionary_field_is_a_leaf():
    """Only a nested Schema declares rules for the contents of a mapping."""
    schema = Schema({"metadata": dict})

    assert schema({"metadata": {"notes": {"source": "experiment"}}}) is None


# ---------------------------------------------------------------------------
# Reporting all field errors in one validation pass
# ---------------------------------------------------------------------------

def test_validation_error_snapshots_messages_in_order():
    """Reusing the caller's list cannot change an earlier error report."""
    messages = ["first", "second"]
    error = ValidationError(messages)
    messages.clear()

    assert error.errors == ("first", "second")
    assert str(error) == "first\nsecond"


def test_schema_reports_unknown_missing_and_mistyped_fields_together():
    """One bad key must not hide missing fields or type errors elsewhere."""
    schema = Schema({"epochs": int, "learning_rate": float, "seed": int})
    config = {"epohcs": 100, "learning_rate": "fast", "seed": None}
    original = config.copy()

    with pytest.raises(ValidationError) as exc_info:
        schema.validate(config)

    error = exc_info.value
    assert error.errors == (
        "Unknown field 'epohcs'.",
        "Missing required field 'epochs'.",
        "Field 'learning_rate' expects float, got str.",
        "Field 'seed' expects int, got NoneType.",
    )
    assert all(problem in str(error) for problem in error.errors)
    assert config == original


def test_schema_does_not_keep_errors_between_calls():
    """A failed check must not affect the next configuration."""
    schema = Schema({"epochs": int})

    with pytest.raises(ValidationError, match="Missing required field 'epochs'"):
        schema({})

    assert schema({"epochs": 100}) is None
