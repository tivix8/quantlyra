import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from quantlyra.data_processing import SourceFile
from quantlyra.api.app import create_app


def test_create_app():
    app = create_app()

    assert app.title == "Quantlyra API"
    assert app.version == "0.1.0"


def test_health_endpoint():
    client = TestClient(create_app())

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "application": "Quantlyra",
        "version": "0.1.0",
    }


def test_health_endpoint_response_type():
    client = TestClient(create_app())

    response = client.get("/health")

    assert response.headers["content-type"].startswith(
        "application/json"
    )


def test_upload_csv():
    app = create_app()
    client = TestClient(app)

    response = client.post(
        "/datasets/upload",
        files={
            "file": (
                "sales.csv",
                b"product,revenue\nLaptop,1000\nPhone,500\n",
                "text/csv",
            )
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["name"] == "sales.csv"
    assert result["format"] == "csv"
    assert len(result["tables"]) == 1

    table = result["tables"][0]

    assert table["name"] == "sales"
    assert table["rows"] == 2
    assert table["columns"] == ["product", "revenue"]

    source = app.state.datasets.get_source(result["file_id"])

    assert source.name == "sales.csv"
    assert "sales" in source.tables


def test_upload_rejects_unsupported_format():
    client = TestClient(create_app())

    response = client.post(
        "/datasets/upload",
        files={
            "file": (
                "data.txt",
                b"some data",
                "text/plain",
            )
        },
    )

    assert response.status_code == 400


def test_upload_rejects_empty_file():
    client = TestClient(create_app())

    response = client.post(
        "/datasets/upload",
        files={
            "file": (
                "empty.csv",
                b"",
                "text/csv",
            )
        },
    )

    assert response.status_code == 400


def test_upload_rejects_invalid_csv():
    client = TestClient(create_app())

    response = client.post(
        "/datasets/upload",
        files={
            "file": (
                "invalid.csv",
                b"",
                "text/csv",
            )
        },
    )

    assert response.status_code == 400



def test_get_datasets():
    app = create_app()
    client = TestClient(app)

    upload_response = client.post(
        "/datasets/upload",
        files={
            "file": (
                "sales.csv",
                b"product,revenue\nLaptop,1000\nPhone,500\n",
                "text/csv",
            )
        },
    )

    assert upload_response.status_code == 200

    response = client.get("/datasets")

    assert response.status_code == 200

    result = response.json()

    assert len(result) == 1
    assert result[0]["name"] == "sales.csv"
    assert result[0]["format"] == "csv"
    assert result[0]["tables"][0]["name"] == "sales"


def test_get_dataset_by_id():
    app = create_app()
    client = TestClient(app)

    upload_response = client.post(
        "/datasets/upload",
        files={
            "file": (
                "sales.csv",
                b"product,revenue\nLaptop,1000\nPhone,500\n",
                "text/csv",
            )
        },
    )

    file_id = upload_response.json()["file_id"]

    response = client.get(f"/datasets/{file_id}")

    assert response.status_code == 200

    result = response.json()

    assert result["file_id"] == file_id
    assert result["name"] == "sales.csv"
    assert result["tables"][0]["rows"] == 2
    assert result["tables"][0]["columns"] == [
        "product",
        "revenue",
    ]


def test_get_dataset_not_found():
    app = create_app()
    client = TestClient(app)

    response = client.get("/datasets/nonexistent-id")

    assert response.status_code == 404
    assert response.json()["detail"] == "Dataset not found"


def test_get_datasets_empty():
    app = create_app()
    client = TestClient(app)

    response = client.get("/datasets")

    assert response.status_code == 200
    assert response.json() == []


def test_get_table_data():
    app = create_app()
    client = TestClient(app)

    upload_response = client.post(
        "/datasets/upload",
        files={
            "file": (
                "sales.csv",
                b"product,revenue\nLaptop,1000\nPhone,500\nTablet,300\n",
                "text/csv",
            )
        },
    )

    file_id = upload_response.json()["file_id"]

    response = client.get(
        f"/datasets/{file_id}/tables/sales",
    )

    assert response.status_code == 200

    result = response.json()

    assert result["file_id"] == file_id
    assert result["table_name"] == "sales"
    assert result["total_rows"] == 3
    assert result["limit"] == 100
    assert result["offset"] == 0
    assert result["data"] == [
        {"product": "Laptop", "revenue": 1000},
        {"product": "Phone", "revenue": 500},
        {"product": "Tablet", "revenue": 300},
    ]


def test_get_table_data_pagination():
    app = create_app()
    client = TestClient(app)

    upload_response = client.post(
        "/datasets/upload",
        files={
            "file": (
                "sales.csv",
                b"product,revenue\nLaptop,1000\nPhone,500\nTablet,300\n",
                "text/csv",
            )
        },
    )

    file_id = upload_response.json()["file_id"]

    response = client.get(
        f"/datasets/{file_id}/tables/sales",
        params={
            "limit": 1,
            "offset": 1,
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["total_rows"] == 3
    assert result["limit"] == 1
    assert result["offset"] == 1
    assert result["data"] == [
        {"product": "Phone", "revenue": 500},
    ]


def test_get_table_data_offset_beyond_rows():
    app = create_app()
    client = TestClient(app)

    upload_response = client.post(
        "/datasets/upload",
        files={
            "file": (
                "sales.csv",
                b"product,revenue\nLaptop,1000\n",
                "text/csv",
            )
        },
    )

    file_id = upload_response.json()["file_id"]

    response = client.get(
        f"/datasets/{file_id}/tables/sales",
        params={"offset": 10},
    )

    assert response.status_code == 200
    assert response.json()["total_rows"] == 1
    assert response.json()["data"] == []


def test_get_table_data_dataset_not_found():
    client = TestClient(create_app())

    response = client.get(
        "/datasets/nonexistent-id/tables/sales",
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Dataset not found"


def test_get_table_data_table_not_found():
    app = create_app()
    client = TestClient(app)

    upload_response = client.post(
        "/datasets/upload",
        files={
            "file": (
                "sales.csv",
                b"product,revenue\nLaptop,1000\n",
                "text/csv",
            )
        },
    )

    file_id = upload_response.json()["file_id"]

    response = client.get(
        f"/datasets/{file_id}/tables/nonexistent",
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Table not found"


def test_get_table_data_rejects_invalid_pagination():
    client = TestClient(create_app())

    response = client.get(
        "/datasets/some-id/tables/sales",
        params={"limit": 0},
    )

    assert response.status_code == 422

    response = client.get(
        "/datasets/some-id/tables/sales",
        params={"limit": 501},
    )

    assert response.status_code == 422

    response = client.get(
        "/datasets/some-id/tables/sales",
        params={"offset": -1},
    )

    assert response.status_code == 422


def test_get_table_data_serializes_pandas_and_numpy_values():
    app = create_app()
    client = TestClient(app)

    dataframe = pd.DataFrame({
        "integer": pd.Series([np.int64(42)], dtype="int64"),
        "float": pd.Series([np.float64(3.14)], dtype="float64"),
        "missing_float": pd.Series([np.nan], dtype="float64"),
        "missing_value": pd.Series([pd.NA], dtype="object"),
        "missing_datetime": pd.Series([pd.NaT], dtype="datetime64[ns]"),
        "date": pd.Series(
            [pd.Timestamp("2026-12-01 12:30:00")],
            dtype="datetime64[ns]",
        ),
    })

    source = SourceFile(
        name="mixed.csv",
        format="csv",
        tables={"mixed": dataframe},
    )

    app.state.datasets.add_source(source)

    response = client.get(
        f"/datasets/{source.file_id}/tables/mixed",
    )

    assert response.status_code == 200

    result = response.json()
    row = result["data"][0]

    assert row == {
        "integer": 42,
        "float": 3.14,
        "missing_float": None,
        "missing_value": None,
        "missing_datetime": None,
        "date": "2026-12-01T12:30:00",
    }


def test_get_table_profile():
    app = create_app()
    client = TestClient(app)

    upload_response = client.post(
        "/datasets/upload",
        files={
            "file": (
                "sales.csv",
                b"product,revenue\nLaptop,1000\nPhone,500\nLaptop,1000\n",
                "text/csv",
            )
        },
    )

    file_id = upload_response.json()["file_id"]

    response = client.get(
        f"/datasets/{file_id}/tables/sales/profile"
    )

    assert response.status_code == 200

    result = response.json()

    assert result["table_name"] == "sales"
    assert result["row_count"] == 3
    assert result["column_count"] == 2
    assert result["duplicate_rows"] == 1

    columns = {
        column["name"]: column
        for column in result["columns"]
    }

    assert columns["revenue"]["numeric_stats"]["mean"] == 833.3333333333334
    assert columns["product"]["categorical_stats"]["top_values"]["Laptop"] == 2


def test_get_table_profile_dataset_not_found():
    app = create_app()
    client = TestClient(app)

    response = client.get(
        "/datasets/unknown/tables/sales/profile"
    )

    assert response.status_code == 404


def test_get_table_profile_table_not_found():
    app = create_app()
    client = TestClient(app)

    upload_response = client.post(
        "/datasets/upload",
        files={
            "file": (
                "sales.csv",
                b"product,revenue\nLaptop,1000\n",
                "text/csv",
            )
        },
    )

    file_id = upload_response.json()["file_id"]

    response = client.get(
        f"/datasets/{file_id}/tables/unknown/profile"
    )

    assert response.status_code == 404


def test_check_table_quality():
    app = create_app()
    client = TestClient(app)

    upload_response = client.post(
        "/datasets/upload",
        files={
            "file": (
                "sales.csv",
                b"product,price\nLaptop,1000\nPhone,-50\nLaptop,1000\n",
                "text/csv",
            )
        },
    )

    file_id = upload_response.json()["file_id"]

    response = client.post(
        f"/datasets/{file_id}/tables/sales/quality/check",
        json={
            "rules": [
                {
                    "rule_id": "price_range",
                    "rule_type": "numeric_range",
                    "column": "price",
                    "min_value": 0,
                    "max_value": 10000,
                },
                {
                    "rule_id": "unique_product",
                    "rule_type": "unique_values",
                    "column": "product",
                    "severity": "warning",
                },
                {
                    "rule_id": "duplicates",
                    "rule_type": "duplicate_rows",
                },
            ]
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["table_name"] == "sales"
    assert result["row_count"] == 3
    assert result["checked_rules"] == 3
    assert result["error_count"] == 2
    assert result["warning_count"] == 1
    assert result["is_valid"] is False

    issues = {
        issue["rule_id"]: issue
        for issue in result["issues"]
    }

    assert issues["price_range"]["affected_rows"] == 1
    assert issues["unique_product"]["severity"] == "warning"
    assert issues["duplicates"]["affected_rows"] == 2


def test_check_table_quality_dataset_not_found():
    app = create_app()
    client = TestClient(app)

    response = client.post(
        "/datasets/unknown/tables/sales/quality/check",
        json={"rules": []},
    )

    assert response.status_code == 404


def test_check_table_quality_table_not_found():
    app = create_app()
    client = TestClient(app)

    upload_response = client.post(
        "/datasets/upload",
        files={
            "file": (
                "sales.csv",
                b"product,price\nLaptop,1000\n",
                "text/csv",
            )
        },
    )

    file_id = upload_response.json()["file_id"]

    response = client.post(
        f"/datasets/{file_id}/tables/unknown/quality/check",
        json={"rules": []},
    )

    assert response.status_code == 404


def test_check_table_quality_invalid_rule():
    app = create_app()
    client = TestClient(app)

    upload_response = client.post(
        "/datasets/upload",
        files={
            "file": (
                "sales.csv",
                b"product,price\nLaptop,1000\n",
                "text/csv",
            )
        },
    )

    file_id = upload_response.json()["file_id"]

    response = client.post(
        f"/datasets/{file_id}/tables/sales/quality/check",
        json={
            "rules": [
                {
                    "rule_id": "invalid_range",
                    "rule_type": "numeric_range",
                    "column": "price",
                }
            ]
        },
    )

    assert response.status_code == 400
    assert "min_value or max_value" in response.json()["detail"]


def test_check_table_quality_invalid_column():
    app = create_app()
    client = TestClient(app)

    upload_response = client.post(
        "/datasets/upload",
        files={
            "file": (
                "sales.csv",
                b"product,price\nLaptop,1000\n",
                "text/csv",
            )
        },
    )

    file_id = upload_response.json()["file_id"]

    response = client.post(
        f"/datasets/{file_id}/tables/sales/quality/check",
        json={
            "rules": [
                {
                    "rule_id": "missing",
                    "rule_type": "missing_values",
                    "column": "unknown_column",
                    "max_missing_percentage": 10,
                }
            ]
        },
    )

    assert response.status_code == 400
    assert "unknown_column" in response.json()["detail"]
