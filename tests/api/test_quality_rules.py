import pytest

from quantlyra.api.app import (
    QualityRuleRequest,
    build_quality_rules,
)
from quantlyra.data_quality import Severity
from quantlyra.data_quality.rules import (
    MissingValuesRule,
    DuplicateRowsRule,
    NumericRangeRule,
    CategoricalRule,
    DataTypeRule,
    UniqueValuesRule,
)


def test_build_missing_values_rule():
    rules = build_quality_rules([
        QualityRuleRequest(
            rule_id="missing",
            rule_type="missing_values",
            column="price",
            max_missing_percentage=10,
        )
    ])

    assert len(rules) == 1
    assert isinstance(rules[0], MissingValuesRule)
    assert rules[0].column == "price"
    assert rules[0].max_missing_percentage == 10
    assert rules[0].severity == Severity.ERROR


def test_build_duplicate_rows_rule():
    rules = build_quality_rules([
        QualityRuleRequest(
            rule_id="duplicates",
            rule_type="duplicate_rows",
            columns=["product", "price"],
        )
    ])

    assert isinstance(rules[0], DuplicateRowsRule)
    assert rules[0].columns == ["product", "price"]


def test_build_numeric_range_rule():
    rules = build_quality_rules([
        QualityRuleRequest(
            rule_id="price_range",
            rule_type="numeric_range",
            column="price",
            min_value=0,
            max_value=1000,
        )
    ])

    assert isinstance(rules[0], NumericRangeRule)
    assert rules[0].min_value == 0
    assert rules[0].max_value == 1000


def test_build_categorical_rule():
    rules = build_quality_rules([
        QualityRuleRequest(
            rule_id="categories",
            rule_type="categorical",
            column="status",
            allowed_values=["active", "inactive"],
        )
    ])

    assert isinstance(rules[0], CategoricalRule)
    assert rules[0].allowed_values == {"active", "inactive"}


def test_build_data_type_rule():
    rules = build_quality_rules([
        QualityRuleRequest(
            rule_id="data_type",
            rule_type="data_type",
            column="price",
            expected_dtype="numeric",
        )
    ])

    assert isinstance(rules[0], DataTypeRule)
    assert rules[0].expected_dtype == "numeric"


def test_build_unique_values_rule():
    rules = build_quality_rules([
        QualityRuleRequest(
            rule_id="unique",
            rule_type="unique_values",
            column="email",
        )
    ])

    assert isinstance(rules[0], UniqueValuesRule)
    assert rules[0].column == "email"


def test_build_rules_preserves_common_fields():
    rules = build_quality_rules([
        QualityRuleRequest(
            rule_id="missing",
            rule_type="missing_values",
            severity="warning",
            description="Check missing values",
            column="price",
            max_missing_percentage=5,
        )
    ])

    assert rules[0].rule_id == "missing"
    assert rules[0].severity == Severity.WARNING
    assert rules[0].description == "Check missing values"


@pytest.mark.parametrize(
    ("rule_type", "extra"),
    [
        ("missing_values", {"max_missing_percentage": 10}),
        ("numeric_range", {"min_value": 0}),
        ("categorical", {"allowed_values": ["active"]}),
        ("data_type", {"expected_dtype": "numeric"}),
        ("unique_values", {}),
    ],
)
def test_build_rules_requires_column(rule_type, extra):
    request = QualityRuleRequest(
        rule_id="invalid",
        rule_type=rule_type,
        **extra,
    )

    with pytest.raises(ValueError, match="column is required"):
        build_quality_rules([request])


def test_build_missing_values_requires_percentage():
    request = QualityRuleRequest(
        rule_id="invalid",
        rule_type="missing_values",
        column="price",
    )

    with pytest.raises(ValueError, match="max_missing_percentage"):
        build_quality_rules([request])


def test_build_numeric_range_requires_boundary():
    request = QualityRuleRequest(
        rule_id="invalid",
        rule_type="numeric_range",
        column="price",
    )

    with pytest.raises(ValueError, match="min_value or max_value"):
        build_quality_rules([request])


def test_build_categorical_requires_allowed_values():
    request = QualityRuleRequest(
        rule_id="invalid",
        rule_type="categorical",
        column="status",
    )

    with pytest.raises(ValueError, match="allowed_values"):
        build_quality_rules([request])


def test_build_data_type_requires_expected_dtype():
    request = QualityRuleRequest(
        rule_id="invalid",
        rule_type="data_type",
        column="price",
    )

    with pytest.raises(ValueError, match="expected_dtype"):
        build_quality_rules([request])


def test_build_multiple_rules():
    requests = [
        QualityRuleRequest(
            rule_id="missing",
            rule_type="missing_values",
            column="price",
            max_missing_percentage=10,
        ),
        QualityRuleRequest(
            rule_id="duplicates",
            rule_type="duplicate_rows",
        ),
        QualityRuleRequest(
            rule_id="unique",
            rule_type="unique_values",
            column="email",
        ),
    ]

    rules = build_quality_rules(requests)

    assert len(rules) == 3
    assert isinstance(rules[0], MissingValuesRule)
    assert isinstance(rules[1], DuplicateRowsRule)
    assert isinstance(rules[2], UniqueValuesRule)
