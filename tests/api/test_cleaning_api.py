from fastapi.testclient import TestClient

from quantlyra.api.app import create_app


def upload_sales(client):
    response = client.post(
        "/datasets/upload",
        files={
            "file": (
                "sales.csv",
                (
                    b"product,price,category\n"
                    b" Laptop ,1000,electronics\n"
                    b"Phone,-50,electronics\n"
                    b"Laptop,1000,electronics\n"
                ),
                "text/csv",
            )
        },
    )

    assert response.status_code == 200
    return response.json()["file_id"]


def test_clean_table_normalize_text():
    app = create_app()
    client = TestClient(app)

    file_id = upload_sales(client)

    response = client.post(
        f"/datasets/{file_id}/tables/sales/clean",
        json={
            "operations": [
                {
                    "operation_type": "normalize_text",
                    "column": "product",
                    "parameters": {
                        "strip": True,
                        "lowercase": True,
                    },
                }
            ]
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["operations_count"] == 1
    assert result["total_affected_rows"] == 3
    assert result["row_count"] == 3



def test_clean_table_drop_duplicates():
    app = create_app()
    client = TestClient(app)

    upload_response = client.post(
        "/datasets/upload",
        files={
            "file": (
                "sales.csv",
                (
                    b"product,price,category\n"
                    b"Laptop,1000,electronics\n"
                    b"Phone,-50,electronics\n"
                    b"Laptop,1000,electronics\n"
                ),
                "text/csv",
            )
        },
    )

    assert upload_response.status_code == 200
    file_id = upload_response.json()["file_id"]

    response = client.post(
        f"/datasets/{file_id}/tables/sales/clean",
        json={
            "operations": [
                {
                    "operation_type": "drop_duplicates",
                }
            ]
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["row_count"] == 2
    assert result["operations_count"] == 1
    assert result["total_affected_rows"] == 1

def test_clean_table_multiple_operations():
    app = create_app()
    client = TestClient(app)

    file_id = upload_sales(client)

    response = client.post(
        f"/datasets/{file_id}/tables/sales/clean",
        json={
            "operations": [
                {
                    "operation_type": "normalize_text",
                    "column": "product",
                    "parameters": {
                        "strip": True,
                    },
                },
                {
                    "operation_type": "clip_numeric_values",
                    "column": "price",
                    "parameters": {
                        "min_value": 0,
                    },
                },
            ]
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["operations_count"] == 2
    assert result["total_affected_rows"] == 2


def test_cleaning_history():
    app = create_app()
    client = TestClient(app)

    file_id = upload_sales(client)

    client.post(
        f"/datasets/{file_id}/tables/sales/clean",
        json={
            "operations": [
                {
                    "operation_type": "drop_duplicates",
                }
            ]
        },
    )

    response = client.get(
        f"/datasets/{file_id}/tables/sales/cleaning-history"
    )

    assert response.status_code == 200

    result = response.json()

    assert result["operations_count"] == 1
    assert len(result["history"]) == 1
    assert result["history"][0]["operation_type"] == "drop_duplicates"


def test_undo_last_cleaning_operation():
    app = create_app()
    client = TestClient(app)

    file_id = upload_sales(client)

    client.post(
        f"/datasets/{file_id}/tables/sales/clean",
        json={
            "operations": [
                {
                    "operation_type": "drop_duplicates",
                }
            ]
        },
    )

    response = client.post(
        f"/datasets/{file_id}/tables/sales/undo"
    )

    assert response.status_code == 200
    assert response.json()["row_count"] == 3
    assert response.json()["operations_count"] == 0


def test_undo_only_last_operation():
    app = create_app()
    client = TestClient(app)

    file_id = upload_sales(client)

    client.post(
        f"/datasets/{file_id}/tables/sales/clean",
        json={
            "operations": [
                {
                    "operation_type": "normalize_text",
                    "column": "product",
                    "parameters": {
                        "strip": True,
                    },
                },
                {
                    "operation_type": "drop_duplicates",
                },
            ]
        },
    )

    response = client.post(
        f"/datasets/{file_id}/tables/sales/undo"
    )

    assert response.status_code == 200

    result = response.json()

    assert result["row_count"] == 3
    assert result["operations_count"] == 1
    assert result["history"][0]["operation_type"] == "normalize_text"


def test_clean_table_invalid_operation():
    app = create_app()
    client = TestClient(app)

    file_id = upload_sales(client)

    response = client.post(
        f"/datasets/{file_id}/tables/sales/clean",
        json={
            "operations": [
                {
                    "operation_type": "convert_dtype",
                    "column": "price",
                    "parameters": {
                        "dtype": "unsupported",
                    },
                }
            ]
        },
    )

    assert response.status_code == 400


def test_clean_table_missing_column():
    app = create_app()
    client = TestClient(app)

    file_id = upload_sales(client)

    response = client.post(
        f"/datasets/{file_id}/tables/sales/clean",
        json={
            "operations": [
                {
                    "operation_type": "normalize_text",
                    "column": "unknown",
                }
            ]
        },
    )

    assert response.status_code == 400


def test_cleaning_history_dataset_not_found():
    app = create_app()
    client = TestClient(app)

    response = client.get(
        "/datasets/unknown/tables/sales/cleaning-history"
    )

    assert response.status_code == 404


def test_cleaning_history_table_not_found():
    app = create_app()
    client = TestClient(app)

    file_id = upload_sales(client)

    response = client.get(
        f"/datasets/{file_id}/tables/unknown/cleaning-history"
    )

    assert response.status_code == 404


def test_undo_without_history():
    app = create_app()
    client = TestClient(app)

    file_id = upload_sales(client)

    response = client.post(
        f"/datasets/{file_id}/tables/sales/undo"
    )

    assert response.status_code == 400


def test_clean_table_requires_operations():
    app = create_app()
    client = TestClient(app)

    file_id = upload_sales(client)

    response = client.post(
        f"/datasets/{file_id}/tables/sales/clean",
        json={"operations": []},
    )

    assert response.status_code == 422
