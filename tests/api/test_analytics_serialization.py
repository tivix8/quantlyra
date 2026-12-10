from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from quantlyra.analytics import (
    AnalyticsOperation,
    analyze_dataframe,
)

from quantlyra.api.serialization import (
    serialize_value,
    build_analytics_response,
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        (pd.NA, None),
        (pd.NaT, None),
        (float("nan"), None),
        (float("inf"), None),
        (float("-inf"), None),
        (np.int64(42), 42),
        (np.float64(3.5), 3.5),
        (True, True),
        ("test", "test"),
    ],
)
def test_serialize_value(value, expected):
    assert serialize_value(value) == expected


def test_serialize_date():
    value = date(2026, 12, 10)

    assert serialize_value(value) == "2026-12-10"


def test_serialize_datetime():
    value = datetime(2026, 12, 10, 15, 30)

    assert serialize_value(value) == "2026-12-10T15:30:00"


def test_serialize_timestamp():
    value = pd.Timestamp("2026-12-10 15:30:00")

    assert serialize_value(value) == "2026-12-10T15:30:00"


def test_serialize_nested_dictionary():
    value = {
        "number": np.int64(10),
        "missing": np.nan,
        "nested": {
            "value": np.float64(2.5),
        },
        "items": [
            np.int64(1),
            np.int64(2),
            pd.NA,
        ],
    }

    expected = {
        "number": 10,
        "missing": None,
        "nested": {
            "value": 2.5,
        },
        "items": [1, 2, None],
    }

    assert serialize_value(value) == expected


def test_serialize_tuple():
    value = (np.int64(1), np.int64(2))

    assert serialize_value(value) == [1, 2]


def test_serialize_response_preserves_index():
    dataframe = pd.DataFrame(
        {
            "revenue": [100, 200, 300],
            "quantity": [1, 2, 3],
        }
    )

    result = analyze_dataframe(
        dataframe,
        [
            AnalyticsOperation(
                operation_type="describe",
                parameters={},
            )
        ],
    )

    response = build_analytics_response(
        table_name="sales",
        result=result,
        limit=10,
        offset=0,
    )

    assert response.index == [
        "count",
        "mean",
        "std",
        "min",
        "25%",
        "50%",
        "75%",
        "max",
    ]

    assert response.row_count == 8
    assert response.column_count == 2


def test_serialize_response_pagination():
    dataframe = pd.DataFrame(
        {
            "revenue": [100, 200, 300, 400, 500],
        }
    )

    result = analyze_dataframe(
        dataframe,
        [
            AnalyticsOperation(
                operation_type="sort",
                parameters={
                    "by": "revenue",
                    "ascending": False,
                },
            )
        ],
    )

    response = build_analytics_response(
        table_name="sales",
        result=result,
        limit=2,
        offset=1,
    )

    assert response.row_count == 5
    assert response.limit == 2
    assert response.offset == 1

    assert [
        row["revenue"]
        for row in response.data
    ] == [400, 300]

    assert response.index == [3, 2]


def test_serialize_response_empty_page():
    dataframe = pd.DataFrame(
        {
            "revenue": [100, 200, 300],
        }
    )

    result = analyze_dataframe(
        dataframe,
        [
            AnalyticsOperation(
                operation_type="sort",
                parameters={
                    "by": "revenue",
                },
            )
        ],
    )

    response = build_analytics_response(
        table_name="sales",
        result=result,
        limit=10,
        offset=100,
    )

    assert response.row_count == 3
    assert response.data == []
    assert response.index == []


def test_serialize_response_missing_values():
    dataframe = pd.DataFrame(
        {
            "revenue": [100.0, np.nan, 300.0],
        }
    )

    result = analyze_dataframe(
        dataframe,
        [
            AnalyticsOperation(
                operation_type="sort",
                parameters={
                    "by": "revenue",
                    "ascending": True,
                },
            )
        ],
    )

    response = build_analytics_response(
        table_name="sales",
        result=result,
        limit=10,
        offset=0,
    )

    values = [
        row["revenue"]
        for row in response.data
    ]

    assert values == [100.0, 300.0, None]


def test_serialize_response_history():
    dataframe = pd.DataFrame(
        {
            "revenue": [100, 200, 300],
        }
    )

    result = analyze_dataframe(
        dataframe,
        [
            AnalyticsOperation(
                operation_type="filter",
                column="revenue",
                parameters={
                    "operator": "gt",
                    "value": 100,
                },
            ),
            AnalyticsOperation(
                operation_type="sort",
                parameters={
                    "by": "revenue",
                    "ascending": False,
                },
            ),
        ],
    )

    response = build_analytics_response(
        table_name="sales",
        result=result,
        limit=10,
        offset=0,
    )

    assert response.operations_count == 2
    assert len(response.history) == 2

    assert response.history[0].operation_type == "filter"
    assert response.history[1].operation_type == "sort"

    assert response.history[0].rows_before == 3
    assert response.history[0].rows_after == 2
