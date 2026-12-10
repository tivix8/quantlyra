import pandas as pd
import pytest

from fastapi.testclient import TestClient

from quantlyra.api.app import create_app


@pytest.fixture
def client(tmp_path):
    app = create_app(data_dir=tmp_path)

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def uploaded_dataset(client):
    response = client.post(
        "/datasets/upload",
        files={
            "file": (
                "sales.csv",
                (
                    b"product,category,revenue,quantity\n"
                    b"Laptop,Electronics,1000,2\n"
                    b"Phone,Electronics,500,5\n"
                    b"Desk,Furniture,300,3\n"
                    b"Chair,Furniture,200,4\n"
                    b"Tablet,Electronics,700,2\n"
                ),
                "text/csv",
            )
        },
    )

    assert response.status_code == 200

    return response.json()["file_id"]


def analytics_url(file_id, table_name="sales"):
    return (
        f"/datasets/{file_id}/tables/"
        f"{table_name}/analytics/run"
    )


def test_analytics_filter(client, uploaded_dataset):
    response = client.post(
        analytics_url(uploaded_dataset),
        json={
            "operations": [
                {
                    "operation_type": "filter",
                    "column": "revenue",
                    "parameters": {
                        "operator": "gt",
                        "value": 500,
                    },
                }
            ]
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["row_count"] == 2
    assert result["operations_count"] == 1
    assert all(
        row["revenue"] > 500
        for row in result["data"]
    )


def test_analytics_sort(client, uploaded_dataset):
    response = client.post(
        analytics_url(uploaded_dataset),
        json={
            "operations": [
                {
                    "operation_type": "sort",
                    "parameters": {
                        "by": "revenue",
                        "ascending": False,
                    },
                }
            ]
        },
    )

    assert response.status_code == 200

    revenues = [
        row["revenue"]
        for row in response.json()["data"]
    ]

    assert revenues == [1000, 700, 500, 300, 200]


def test_analytics_group(client, uploaded_dataset):
    response = client.post(
        analytics_url(uploaded_dataset),
        json={
            "operations": [
                {
                    "operation_type": "group",
                    "parameters": {
                        "group_by": ["category"],
                        "aggregations": {
                            "revenue": ["sum"],
                            "quantity": ["sum"],
                        }
                    },
                }
            ]
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["row_count"] == 2

    grouped = {
        row["category"]: row
        for row in result["data"]
    }

    assert grouped["Electronics"]["revenue_sum"] == 2200
    assert grouped["Electronics"]["quantity_sum"] == 9

    assert grouped["Furniture"]["revenue_sum"] == 500
    assert grouped["Furniture"]["quantity_sum"] == 7


def test_analytics_calculate(client, uploaded_dataset):
    response = client.post(
        analytics_url(uploaded_dataset),
        json={
            "operations": [
                {
                    "operation_type": "calculate",
                    "column": "total",
                    "parameters": {
                        "left_column": "revenue",
                        "operator": "multiply",
                        "right_column": "quantity",
                    },
                }
            ]
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert "total" in result["columns"]

    totals = [
        row["total"]
        for row in result["data"]
    ]

    assert totals == [2000, 2500, 900, 800, 1400]


def test_analytics_describe(client, uploaded_dataset):
    response = client.post(
        analytics_url(uploaded_dataset),
        json={
            "operations": [
                {
                    "operation_type": "describe",
                    "parameters": {},
                }
            ]
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["row_count"] == 8
    assert result["operations_count"] == 1

    assert result["index"] == [
        "count",
        "mean",
        "std",
        "min",
        "25%",
        "50%",
        "75%",
        "max",
    ]

    assert "revenue" in result["columns"]
    assert "quantity" in result["columns"]


def test_analytics_multiple_operations(client, uploaded_dataset):
    response = client.post(
        analytics_url(uploaded_dataset),
        json={
            "operations": [
                {
                    "operation_type": "filter",
                    "column": "revenue",
                    "parameters": {
                        "operator": "gt",
                        "value": 200,
                    },
                },
                {
                    "operation_type": "sort",
                    "parameters": {
                        "by": "revenue",
                        "ascending": False,
                    },
                },
            ]
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["operations_count"] == 2
    assert result["row_count"] == 4

    revenues = [
        row["revenue"]
        for row in result["data"]
    ]

    assert revenues == [1000, 700, 500, 300]

    assert len(result["history"]) == 2
    assert result["history"][0]["rows_before"] == 5
    assert result["history"][0]["rows_after"] == 4


def test_analytics_pagination(client, uploaded_dataset):
    response = client.post(
        analytics_url(uploaded_dataset),
        json={
            "operations": [
                {
                    "operation_type": "sort",
                    "parameters": {
                        "by": "revenue",
                        "ascending": False,
                    },
                }
            ]
        },
        params={
            "limit": 2,
            "offset": 1,
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["row_count"] == 5
    assert result["limit"] == 2
    assert result["offset"] == 1

    assert [
        row["revenue"]
        for row in result["data"]
    ] == [700, 500]

    assert len(result["index"]) == 2


def test_analytics_empty_page(client, uploaded_dataset):
    response = client.post(
        analytics_url(uploaded_dataset),
        json={
            "operations": [
                {
                    "operation_type": "describe",
                    "parameters": {},
                }
            ]
        },
        params={
            "limit": 10,
            "offset": 100,
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["row_count"] == 8
    assert result["data"] == []
    assert result["index"] == []


def test_analytics_dataset_not_found(client):
    response = client.post(
        analytics_url("unknown_dataset"),
        json={
            "operations": [
                {
                    "operation_type": "describe",
                    "parameters": {},
                }
            ]
        },
    )

    assert response.status_code == 404


def test_analytics_table_not_found(client, uploaded_dataset):
    response = client.post(
        analytics_url(
            uploaded_dataset,
            table_name="unknown_table",
        ),
        json={
            "operations": [
                {
                    "operation_type": "describe",
                    "parameters": {},
                }
            ]
        },
    )

    assert response.status_code == 404


def test_analytics_invalid_column(client, uploaded_dataset):
    response = client.post(
        analytics_url(uploaded_dataset),
        json={
            "operations": [
                {
                    "operation_type": "filter",
                    "column": "unknown_column",
                    "parameters": {
                        "operator": "gt",
                        "value": 100,
                    },
                }
            ]
        },
    )

    assert response.status_code == 400


def test_analytics_unsupported_operation(client, uploaded_dataset):
    response = client.post(
        analytics_url(uploaded_dataset),
        json={
            "operations": [
                {
                    "operation_type": "unknown_operation",
                    "parameters": {},
                }
            ]
        },
    )

    assert response.status_code == 422


def test_analytics_empty_operations(client, uploaded_dataset):
    response = client.post(
        analytics_url(uploaded_dataset),
        json={
            "operations": [],
        },
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "params",
    [
        {"limit": 0},
        {"limit": 501},
        {"offset": -1},
    ],
)
def test_analytics_invalid_pagination(
    client,
    uploaded_dataset,
    params,
):
    response = client.post(
        analytics_url(uploaded_dataset),
        json={
            "operations": [
                {
                    "operation_type": "describe",
                    "parameters": {},
                }
            ]
        },
        params=params,
    )

    assert response.status_code == 422


def test_analytics_source_dataframe_is_not_modified(
    client,
    uploaded_dataset,
):
    app = client.app

    original = app.state.datasets.get_table(
        uploaded_dataset,
        "sales",
    ).copy(deep=True)

    response = client.post(
        analytics_url(uploaded_dataset),
        json={
            "operations": [
                {
                    "operation_type": "filter",
                    "column": "revenue",
                    "parameters": {
                        "operator": "gt",
                        "value": 500,
                    },
                },
                {
                    "operation_type": "sort",
                    "parameters": {
                        "by": "revenue",
                        "ascending": False,
                    },
                },
            ]
        },
    )

    assert response.status_code == 200

    current = app.state.datasets.get_table(
        uploaded_dataset,
        "sales",
    )

    pd.testing.assert_frame_equal(
        current,
        original,
    )


def test_analytics_result_serializes_missing_values(client):
    app = client.app

    dataframe = pd.DataFrame(
        {
            "value": [1.0, float("nan"), 3.0],
        }
    )

    from quantlyra.analytics import (
        AnalyticsOperation,
        analyze_dataframe,
    )

    from quantlyra.api.serialization import (
        build_analytics_response,
    )

    result = analyze_dataframe(
        dataframe,
        [
            AnalyticsOperation(
                operation_type="sort",
                parameters={
                    "by": "value",
                    "ascending": True,
                },
            )
        ],
    )

    response = build_analytics_response(
        table_name="test",
        result=result,
        limit=10,
        offset=0,
    )

    assert response.data[0]["value"] == 1.0
    assert response.data[-1]["value"] is None
