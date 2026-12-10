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
    content = (
        "category,sales,profit\n"
        "A,100,20\n"
        "B,200,40\n"
        "A,150,30\n"
        "C,300,60\n"
        "B,250,50\n"
        "C,350,70\n"
    )

    response = client.post(
        "/datasets/upload",
        files={
            "file": (
                "sales.csv",
                content.encode("utf-8"),
                "text/csv",
            )
        },
    )

    assert response.status_code == 200

    return response.json()["file_id"]


def visualization_url(file_id, table_name="sales"):
    return (
        f"/datasets/{file_id}/tables/{table_name}"
        "/visualization"
    )


def test_build_line_chart(client, uploaded_dataset):
    response = client.post(
        f"{visualization_url(uploaded_dataset)}/build",
        json={
            "config": {
                "chart_type": "line",
                "x_column": "category",
                "y_columns": ["sales"],
                "title": "Sales by category",
            }
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["chart_type"] == "line"
    assert result["title"] == "Sales by category"
    assert result["series"] == ["sales"]
    assert len(result["data"]) == 6


def test_build_bar_chart_with_aggregation(
    client,
    uploaded_dataset,
):
    response = client.post(
        f"{visualization_url(uploaded_dataset)}/build",
        json={
            "config": {
                "chart_type": "bar",
                "x_column": "category",
                "y_columns": ["sales"],
                "aggregation": "sum",
            }
        },
    )

    assert response.status_code == 200

    data = response.json()["data"]

    values = {
        row["category"]: row["sales"]
        for row in data
    }

    assert values == {
        "A": 250,
        "B": 450,
        "C": 650,
    }


def test_build_scatter_chart(client, uploaded_dataset):
    response = client.post(
        f"{visualization_url(uploaded_dataset)}/build",
        json={
            "config": {
                "chart_type": "scatter",
                "x_column": "sales",
                "y_columns": ["profit"],
            }
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["chart_type"] == "scatter"
    assert len(result["data"]) == 6


def test_build_histogram(client, uploaded_dataset):
    response = client.post(
        f"{visualization_url(uploaded_dataset)}/build",
        json={
            "config": {
                "chart_type": "histogram",
                "y_columns": ["sales"],
                "options": {
                    "bins": 3,
                },
            }
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["chart_type"] == "histogram"
    assert len(result["data"]) == 3

    total_count = sum(
        item["count"]
        for item in result["data"]
    )

    assert total_count == 6


def test_build_box_chart(client, uploaded_dataset):
    response = client.post(
        f"{visualization_url(uploaded_dataset)}/build",
        json={
            "config": {
                "chart_type": "box",
                "y_columns": ["sales", "profit"],
            }
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["chart_type"] == "box"
    assert len(result["data"]) == 2


def test_build_pie_chart(client, uploaded_dataset):
    response = client.post(
        f"{visualization_url(uploaded_dataset)}/build",
        json={
            "config": {
                "chart_type": "pie",
                "x_column": "category",
                "y_columns": ["sales"],
            }
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["chart_type"] == "pie"
    assert len(result["data"]) == 3

    total = sum(
        item["value"]
        for item in result["data"]
    )

    assert total == 1350


def test_build_area_chart(client, uploaded_dataset):
    response = client.post(
        f"{visualization_url(uploaded_dataset)}/build",
        json={
            "config": {
                "chart_type": "area",
                "x_column": "category",
                "y_columns": ["sales", "profit"],
            }
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["chart_type"] == "area"
    assert result["series"] == ["sales", "profit"]


def test_build_heatmap(client, uploaded_dataset):
    response = client.post(
        f"{visualization_url(uploaded_dataset)}/build",
        json={
            "config": {
                "chart_type": "heatmap",
                "y_columns": [
                    "sales",
                    "profit",
                ],
            }
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["chart_type"] == "heatmap"
    assert len(result["data"]) == 4
    assert result["metadata"]["matrix_size"] == 2


def test_build_chart_with_sorting_and_limit(
    client,
    uploaded_dataset,
):
    response = client.post(
        f"{visualization_url(uploaded_dataset)}/build",
        json={
            "config": {
                "chart_type": "bar",
                "x_column": "sales",
                "y_columns": ["profit"],
                "sort_ascending": False,
                "limit": 2,
            }
        },
    )

    assert response.status_code == 200

    data = response.json()["data"]

    assert len(data) == 2
    assert data[0]["sales"] == 350
    assert data[1]["sales"] == 300


def test_build_many_charts(client, uploaded_dataset):
    response = client.post(
        f"{visualization_url(uploaded_dataset)}/build-many",
        json={
            "configs": [
                {
                    "chart_type": "line",
                    "x_column": "category",
                    "y_columns": ["sales"],
                },
                {
                    "chart_type": "bar",
                    "x_column": "category",
                    "y_columns": ["profit"],
                    "aggregation": "sum",
                },
            ]
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["table_name"] == "sales"
    assert len(result["results"]) == 2
    assert result["results"][0]["chart_type"] == "line"
    assert result["results"][1]["chart_type"] == "bar"


def test_build_many_rejects_empty_configs(
    client,
    uploaded_dataset,
):
    response = client.post(
        f"{visualization_url(uploaded_dataset)}/build-many",
        json={"configs": []},
    )

    assert response.status_code == 422


def test_visualization_dataset_not_found(client):
    response = client.post(
        f"{visualization_url('unknown')}/build",
        json={
            "config": {
                "chart_type": "line",
                "x_column": "category",
                "y_columns": ["sales"],
            }
        },
    )

    assert response.status_code == 404


def test_visualization_table_not_found(
    client,
    uploaded_dataset,
):
    response = client.post(
        f"{visualization_url(uploaded_dataset, 'unknown')}/build",
        json={
            "config": {
                "chart_type": "line",
                "x_column": "category",
                "y_columns": ["sales"],
            }
        },
    )

    assert response.status_code == 404


def test_visualization_rejects_missing_column(
    client,
    uploaded_dataset,
):
    response = client.post(
        f"{visualization_url(uploaded_dataset)}/build",
        json={
            "config": {
                "chart_type": "bar",
                "x_column": "category",
                "y_columns": ["revenue"],
            }
        },
    )

    assert response.status_code == 400
    assert "Columns not found" in response.json()["detail"]


def test_visualization_rejects_missing_x_column(
    client,
    uploaded_dataset,
):
    response = client.post(
        f"{visualization_url(uploaded_dataset)}/build",
        json={
            "config": {
                "chart_type": "line",
                "y_columns": ["sales"],
            }
        },
    )

    assert response.status_code == 400
    assert "x_column" in response.json()["detail"]


def test_visualization_rejects_invalid_histogram_bins(
    client,
    uploaded_dataset,
):
    response = client.post(
        f"{visualization_url(uploaded_dataset)}/build",
        json={
            "config": {
                "chart_type": "histogram",
                "y_columns": ["sales"],
                "options": {
                    "bins": 0,
                },
            }
        },
    )

    assert response.status_code == 400
    assert "bins" in response.json()["detail"]


def test_visualization_rejects_multiple_pie_values(
    client,
    uploaded_dataset,
):
    response = client.post(
        f"{visualization_url(uploaded_dataset)}/build",
        json={
            "config": {
                "chart_type": "pie",
                "x_column": "category",
                "y_columns": ["sales", "profit"],
            }
        },
    )

    assert response.status_code == 400
    assert "only one value column" in response.json()["detail"]


def test_visualization_rejects_multiple_histogram_values(
    client,
    uploaded_dataset,
):
    response = client.post(
        f"{visualization_url(uploaded_dataset)}/build",
        json={
            "config": {
                "chart_type": "histogram",
                "y_columns": ["sales", "profit"],
            }
        },
    )

    assert response.status_code == 400
    assert "only one value column" in response.json()["detail"]


def test_visualization_rejects_invalid_chart_type(
    client,
    uploaded_dataset,
):
    response = client.post(
        f"{visualization_url(uploaded_dataset)}/build",
        json={
            "config": {
                "chart_type": "unknown",
                "y_columns": ["sales"],
            }
        },
    )

    assert response.status_code == 422


def test_visualization_rejects_invalid_aggregation(
    client,
    uploaded_dataset,
):
    response = client.post(
        f"{visualization_url(uploaded_dataset)}/build",
        json={
            "config": {
                "chart_type": "bar",
                "x_column": "category",
                "y_columns": ["sales"],
                "aggregation": "unknown",
            }
        },
    )

    assert response.status_code == 422


def test_visualization_rejects_invalid_limit(
    client,
    uploaded_dataset,
):
    response = client.post(
        f"{visualization_url(uploaded_dataset)}/build",
        json={
            "config": {
                "chart_type": "bar",
                "x_column": "category",
                "y_columns": ["sales"],
                "limit": 0,
            }
        },
    )

    assert response.status_code == 422