import pytest
from fastapi.testclient import TestClient

from quantlyra.api.app import create_app


@pytest.fixture
def client(tmp_path):
    app = create_app(data_dir=tmp_path)

    with TestClient(app) as test_client:
        yield test_client


def upload_dataset(client, filename, content):
    response = client.post(
        "/datasets/upload",
        files={
            "file": (
                filename,
                content.encode("utf-8"),
                "text/csv",
            )
        },
    )

    assert response.status_code == 200, response.text

    return response.json()["file_id"]


@pytest.fixture
def business_datasets(client):
    sales_id = upload_dataset(
        client,
        "sales.csv",
        (
            "date,order_id,product,category,quantity,price\n"
            "2026-01-01,1,Apple,Fruit,2,100\n"
            "2026-01-01,1,Banana,Fruit,3,50\n"
            "2026-01-02,2,Apple,Fruit,1,100\n"
            "2026-02-01,3,Orange,Fruit,4,75\n"
        ),
    )

    procurement_id = upload_dataset(
        client,
        "procurement.csv",
        (
            "date,supplier,product,quantity,unit_cost\n"
            "2026-01-01,A,Apple,10,50\n"
            "2026-01-10,B,Banana,20,30\n"
            "2026-02-01,A,Apple,5,60\n"
        ),
    )

    inventory_id = upload_dataset(
        client,
        "inventory.csv",
        (
            "product,category,quantity,unit_cost,minimum_quantity\n"
            "Apple,Fruit,10,50,5\n"
            "Banana,Fruit,3,30,5\n"
            "Orange,Fruit,0,40,2\n"
            "Pear,Fruit,20,25,10\n"
        ),
    )

    return {
        "sales": sales_id,
        "procurement": procurement_id,
        "inventory": inventory_id,
    }


def sales_url(file_id):
    return (
        f"/datasets/{file_id}/tables/sales/"
        "business-analytics/sales"
    )


def procurement_url(file_id):
    return (
        f"/datasets/{file_id}/tables/procurement/"
        "business-analytics/procurement"
    )


def inventory_url(file_id):
    return (
        f"/datasets/{file_id}/tables/inventory/"
        "business-analytics/inventory"
    )


SALES_COLUMNS = {
    "date": "date",
    "order_id": "order_id",
    "quantity": "quantity",
    "unit_price": "price",
    "product": "product",
    "category": "category",
}

PROCUREMENT_COLUMNS = {
    "quantity": "quantity",
    "unit_cost": "unit_cost",
    "date": "date",
    "supplier": "supplier",
    "product": "product",
}

INVENTORY_COLUMNS = {
    "quantity": "quantity",
    "unit_cost": "unit_cost",
    "product": "product",
    "category": "category",
    "minimum_quantity": "minimum_quantity",
}


# SALES METRICS


def test_sales_metrics(client, business_datasets):
    response = client.post(
        f"{sales_url(business_datasets['sales'])}/metrics",
        json={"columns": SALES_COLUMNS},
    )

    assert response.status_code == 200, response.text

    result = response.json()

    assert result["table_name"] == "sales"
    assert result["metrics"]["total_revenue"] == 750
    assert result["metrics"]["units_sold"] == 10
    assert result["metrics"]["transactions_count"] == 3
    assert result["metrics"]["average_order_value"] == 250
    assert result["metrics"]["rows_count"] == 4


def test_sales_metrics_without_order_id(
    client,
    business_datasets,
):
    columns = {
        key: value
        for key, value in SALES_COLUMNS.items()
        if key != "order_id"
    }

    response = client.post(
        f"{sales_url(business_datasets['sales'])}/metrics",
        json={"columns": columns},
    )

    assert response.status_code == 200, response.text

    metrics = response.json()["metrics"]

    assert metrics["transactions_count"] == 4
    assert metrics["average_order_value"] is None


def test_sales_metrics_with_revenue_column(
    client,
    business_datasets,
):
    file_id = upload_dataset(
        client,
        "sales_revenue.csv",
        (
            "date,quantity,revenue\n"
            "2026-01-01,2,200\n"
            "2026-01-02,3,150\n"
        ),
    )

    response = client.post(
        f"/datasets/{file_id}/tables/sales_revenue/"
        "business-analytics/sales/metrics",
        json={
            "columns": {
                "date": "date",
                "quantity": "quantity",
                "revenue": "revenue",
            }
        },
    )

    assert response.status_code == 200, response.text

    metrics = response.json()["metrics"]

    assert metrics["total_revenue"] == 350
    assert metrics["units_sold"] == 5


def test_sales_metrics_missing_column(
    client,
    business_datasets,
):
    columns = {
        **SALES_COLUMNS,
        "quantity": "missing_quantity",
    }

    response = client.post(
        f"{sales_url(business_datasets['sales'])}/metrics",
        json={"columns": columns},
    )

    assert response.status_code == 400


def test_sales_metrics_invalid_cost_configuration(
    client,
    business_datasets,
):
    columns = {
        **SALES_COLUMNS,
        "revenue": "revenue",
    }

    response = client.post(
        f"{sales_url(business_datasets['sales'])}/metrics",
        json={"columns": columns},
    )

    assert response.status_code == 400


# SALES BY DIMENSION


def test_sales_by_product(client, business_datasets):
    response = client.post(
        f"{sales_url(business_datasets['sales'])}/by-dimension",
        json={
            "columns": SALES_COLUMNS,
            "dimension": "product",
        },
    )

    assert response.status_code == 200, response.text

    result = response.json()

    assert result["row_count"] == 3
    assert "product" in result["columns"]

    grouped = {
        row["product"]: row
        for row in result["data"]
    }

    assert grouped["Apple"]["quantity_sold"] == 3
    assert grouped["Apple"]["revenue"] == 300

    assert grouped["Banana"]["quantity_sold"] == 3
    assert grouped["Banana"]["revenue"] == 150

    assert grouped["Orange"]["quantity_sold"] == 4
    assert grouped["Orange"]["revenue"] == 300


def test_sales_by_category(client, business_datasets):
    response = client.post(
        f"{sales_url(business_datasets['sales'])}/by-dimension",
        json={
            "columns": SALES_COLUMNS,
            "dimension": "category",
        },
    )

    assert response.status_code == 200, response.text

    result = response.json()

    assert result["row_count"] == 1
    assert result["data"][0]["category"] == "Fruit"
    assert result["data"][0]["quantity_sold"] == 10
    assert result["data"][0]["revenue"] == 750


def test_sales_by_unconfigured_dimension(
    client,
    business_datasets,
):
    columns = {
        key: value
        for key, value in SALES_COLUMNS.items()
        if key != "product"
    }

    response = client.post(
        f"{sales_url(business_datasets['sales'])}/by-dimension",
        json={
            "columns": columns,
            "dimension": "product",
        },
    )

    assert response.status_code == 400


def test_sales_invalid_dimension(
    client,
    business_datasets,
):
    response = client.post(
        f"{sales_url(business_datasets['sales'])}/by-dimension",
        json={
            "columns": SALES_COLUMNS,
            "dimension": "supplier",
        },
    )

    assert response.status_code == 422


# SALES OVER TIME


def test_sales_over_time(client, business_datasets):
    response = client.post(
        f"{sales_url(business_datasets['sales'])}/over-time",
        json={
            "columns": SALES_COLUMNS,
            "frequency": "D",
        },
    )

    assert response.status_code == 200, response.text

    result = response.json()

    assert result["row_count"] == 32
    assert result["data"][0]["revenue"] == 350
    assert result["data"][1]["revenue"] == 100
    assert result["data"][-1]["revenue"] == 300


def test_sales_over_time_monthly(
    client,
    business_datasets,
):
    response = client.post(
        f"{sales_url(business_datasets['sales'])}/over-time",
        json={
            "columns": SALES_COLUMNS,
            "frequency": "M",
        },
    )

    assert response.status_code == 200, response.text

    result = response.json()

    assert result["row_count"] == 2
    assert result["data"][0]["revenue"] == 450
    assert result["data"][1]["revenue"] == 300


def test_sales_over_time_invalid_frequency(
    client,
    business_datasets,
):
    response = client.post(
        f"{sales_url(business_datasets['sales'])}/over-time",
        json={
            "columns": SALES_COLUMNS,
            "frequency": "Y",
        },
    )

    assert response.status_code == 422


# PROCUREMENT METRICS


def test_procurement_metrics(client, business_datasets):
    response = client.post(
        f"{procurement_url(business_datasets['procurement'])}/metrics",
        json={"columns": PROCUREMENT_COLUMNS},
    )

    assert response.status_code == 200, response.text

    metrics = response.json()["metrics"]

    assert metrics["total_spending"] == 1400
    assert metrics["units_purchased"] == 35
    assert metrics["purchases_count"] == 3
    assert metrics["average_purchase_cost"] == pytest.approx(
        1400 / 3
    )
    assert metrics["rows_count"] == 3


def test_procurement_metrics_with_total_cost(
    client,
    business_datasets,
):
    file_id = upload_dataset(
        client,
        "procurement_total.csv",
        (
            "quantity,total_cost\n"
            "2,100\n"
            "3,150\n"
        ),
    )

    response = client.post(
        f"/datasets/{file_id}/tables/procurement_total/"
        "business-analytics/procurement/metrics",
        json={
            "columns": {
                "quantity": "quantity",
                "total_cost": "total_cost",
            }
        },
    )

    assert response.status_code == 200, response.text

    metrics = response.json()["metrics"]

    assert metrics["total_spending"] == 250
    assert metrics["units_purchased"] == 5


def test_procurement_metrics_missing_column(
    client,
    business_datasets,
):
    columns = {
        **PROCUREMENT_COLUMNS,
        "quantity": "missing_quantity",
    }

    response = client.post(
        f"{procurement_url(business_datasets['procurement'])}/metrics",
        json={"columns": columns},
    )

    assert response.status_code == 400


def test_procurement_invalid_cost_configuration(
    client,
    business_datasets,
):
    columns = {
        **PROCUREMENT_COLUMNS,
        "total_cost": "total_cost",
    }

    response = client.post(
        f"{procurement_url(business_datasets['procurement'])}/metrics",
        json={"columns": columns},
    )

    assert response.status_code == 400


# PROCUREMENT BY DIMENSION


def test_procurement_by_supplier(
    client,
    business_datasets,
):
    response = client.post(
        f"{procurement_url(business_datasets['procurement'])}/by-dimension",
        json={
            "columns": PROCUREMENT_COLUMNS,
            "dimension": "supplier",
        },
    )

    assert response.status_code == 200, response.text

    result = response.json()

    assert result["row_count"] == 2

    grouped = {
        row["supplier"]: row
        for row in result["data"]
    }

    assert grouped["A"]["quantity_purchased"] == 15
    assert grouped["A"]["total_cost"] == 800

    assert grouped["B"]["quantity_purchased"] == 20
    assert grouped["B"]["total_cost"] == 600


def test_procurement_by_product(
    client,
    business_datasets,
):
    response = client.post(
        f"{procurement_url(business_datasets['procurement'])}/by-dimension",
        json={
            "columns": PROCUREMENT_COLUMNS,
            "dimension": "product",
        },
    )

    assert response.status_code == 200, response.text

    result = response.json()

    grouped = {
        row["product"]: row
        for row in result["data"]
    }

    assert grouped["Apple"]["total_cost"] == 800
    assert grouped["Banana"]["total_cost"] == 600


def test_procurement_by_unconfigured_dimension(
    client,
    business_datasets,
):
    columns = {
        key: value
        for key, value in PROCUREMENT_COLUMNS.items()
        if key != "supplier"
    }

    response = client.post(
        f"{procurement_url(business_datasets['procurement'])}/by-dimension",
        json={
            "columns": columns,
            "dimension": "supplier",
        },
    )

    assert response.status_code == 400


def test_procurement_invalid_dimension(
    client,
    business_datasets,
):
    response = client.post(
        f"{procurement_url(business_datasets['procurement'])}/by-dimension",
        json={
            "columns": PROCUREMENT_COLUMNS,
            "dimension": "category",
        },
    )

    assert response.status_code == 422


# PROCUREMENT OVER TIME


def test_procurement_over_time(
    client,
    business_datasets,
):
    response = client.post(
        f"{procurement_url(business_datasets['procurement'])}/over-time",
        json={"columns": PROCUREMENT_COLUMNS},
    )

    assert response.status_code == 200, response.text

    result = response.json()

    assert result["row_count"] == 2
    assert result["data"][0]["total_cost"] == 1100
    assert result["data"][1]["total_cost"] == 300


def test_procurement_over_time_without_date(
    client,
    business_datasets,
):
    columns = {
        key: value
        for key, value in PROCUREMENT_COLUMNS.items()
        if key != "date"
    }

    response = client.post(
        f"{procurement_url(business_datasets['procurement'])}/over-time",
        json={"columns": columns},
    )

    assert response.status_code == 400


def test_procurement_over_time_invalid_frequency(
    client,
    business_datasets,
):
    response = client.post(
        f"{procurement_url(business_datasets['procurement'])}/over-time",
        json={
            "columns": PROCUREMENT_COLUMNS,
            "frequency": "Y",
        },
    )

    assert response.status_code == 422


# INVENTORY METRICS


def test_inventory_metrics(client, business_datasets):
    response = client.post(
        f"{inventory_url(business_datasets['inventory'])}/metrics",
        json={
            "columns": INVENTORY_COLUMNS,
            "low_stock_threshold": 5,
        },
    )

    assert response.status_code == 200, response.text

    metrics = response.json()["metrics"]

    assert metrics["total_units"] == 33
    assert metrics["inventory_value"] == 1090
    assert metrics["products_count"] == 4
    assert metrics["low_stock_count"] == 1
    assert metrics["out_of_stock_count"] == 1


def test_inventory_metrics_without_unit_cost(
    client,
    business_datasets,
):
    columns = {
        "quantity": "quantity",
        "product": "product",
    }

    response = client.post(
        f"{inventory_url(business_datasets['inventory'])}/metrics",
        json={"columns": columns},
    )

    assert response.status_code == 200, response.text

    metrics = response.json()["metrics"]

    assert metrics["inventory_value"] is None
    assert metrics["total_units"] == 33


def test_inventory_metrics_without_minimum_quantity(
    client,
    business_datasets,
):
    columns = {
        "quantity": "quantity",
        "product": "product",
        "unit_cost": "unit_cost",
    }

    response = client.post(
        f"{inventory_url(business_datasets['inventory'])}/metrics",
        json={
            "columns": columns,
            "low_stock_threshold": 5,
        },
    )

    assert response.status_code == 200, response.text

    metrics = response.json()["metrics"]

    assert metrics["low_stock_count"] == 1
    assert metrics["out_of_stock_count"] == 1


def test_inventory_negative_threshold(
    client,
    business_datasets,
):
    response = client.post(
        f"{inventory_url(business_datasets['inventory'])}/metrics",
        json={
            "columns": INVENTORY_COLUMNS,
            "low_stock_threshold": -1,
        },
    )

    assert response.status_code == 422


def test_inventory_missing_column(
    client,
    business_datasets,
):
    columns = {
        **INVENTORY_COLUMNS,
        "quantity": "missing_quantity",
    }

    response = client.post(
        f"{inventory_url(business_datasets['inventory'])}/metrics",
        json={"columns": columns},
    )

    assert response.status_code == 400


# INVENTORY BY DIMENSION


def test_inventory_by_product(
    client,
    business_datasets,
):
    response = client.post(
        f"{inventory_url(business_datasets['inventory'])}/by-dimension",
        json={
            "columns": INVENTORY_COLUMNS,
            "dimension": "product",
        },
    )

    assert response.status_code == 200, response.text

    result = response.json()

    assert result["row_count"] == 4
    assert result["data"][0]["product"] == "Orange"
    assert result["data"][0]["quantity"] == 0
    assert result["data"][1]["product"] == "Banana"
    assert result["data"][1]["quantity"] == 3


def test_inventory_by_category(
    client,
    business_datasets,
):
    response = client.post(
        f"{inventory_url(business_datasets['inventory'])}/by-dimension",
        json={
            "columns": INVENTORY_COLUMNS,
            "dimension": "category",
        },
    )

    assert response.status_code == 200, response.text

    result = response.json()

    assert result["row_count"] == 1
    assert result["data"][0]["category"] == "Fruit"
    assert result["data"][0]["quantity"] == 33
    assert result["data"][0]["inventory_value"] == 1090


def test_inventory_by_unconfigured_dimension(
    client,
    business_datasets,
):
    columns = {
        key: value
        for key, value in INVENTORY_COLUMNS.items()
        if key != "product"
    }

    response = client.post(
        f"{inventory_url(business_datasets['inventory'])}/by-dimension",
        json={
            "columns": columns,
            "dimension": "product",
        },
    )

    assert response.status_code == 400


def test_inventory_invalid_dimension(
    client,
    business_datasets,
):
    response = client.post(
        f"{inventory_url(business_datasets['inventory'])}/by-dimension",
        json={
            "columns": INVENTORY_COLUMNS,
            "dimension": "supplier",
        },
    )

    assert response.status_code == 422


def test_complete_business_report(
    client,
    business_datasets,
):
    response = client.post(
        "/business-analytics/report",
        json={
            "sales": {
                "source": {
                    "file_id": business_datasets["sales"],
                    "table_name": "sales",
                },
                "columns": SALES_COLUMNS,
            },
            "procurement": {
                "source": {
                    "file_id": business_datasets["procurement"],
                    "table_name": "procurement",
                },
                "columns": PROCUREMENT_COLUMNS,
            },
            "inventory": {
                "source": {
                    "file_id": business_datasets["inventory"],
                    "table_name": "inventory",
                },
                "columns": INVENTORY_COLUMNS,
            },
            "low_stock_threshold": 5,
        },
    )

    assert response.status_code == 200, response.text

    result = response.json()

    assert result["sales"]["total_revenue"] == 750
    assert result["sales"]["units_sold"] == 10

    assert result["procurement"]["total_spending"] == 1400
    assert result["procurement"]["units_purchased"] == 35

    assert result["inventory"]["total_units"] == 33
    assert result["inventory"]["inventory_value"] == 1090

    assert result["details"] is None


def test_business_report_sales_only(
    client,
    business_datasets,
):
    response = client.post(
        "/business-analytics/report",
        json={
            "sales": {
                "source": {
                    "file_id": business_datasets["sales"],
                    "table_name": "sales",
                },
                "columns": SALES_COLUMNS,
            }
        },
    )

    assert response.status_code == 200, response.text

    result = response.json()

    assert result["sales"]["total_revenue"] == 750
    assert result["procurement"] is None
    assert result["inventory"] is None


def test_business_report_without_datasets(client):
    response = client.post(
        "/business-analytics/report",
        json={},
    )

    assert response.status_code == 400


def test_business_report_missing_dataset(client):
    response = client.post(
        "/business-analytics/report",
        json={
            "sales": {
                "source": {
                    "file_id": "unknown",
                    "table_name": "sales",
                },
                "columns": SALES_COLUMNS,
            }
        },
    )

    assert response.status_code == 404


def test_business_report_missing_table(
    client,
    business_datasets,
):
    response = client.post(
        "/business-analytics/report",
        json={
            "sales": {
                "source": {
                    "file_id": business_datasets["sales"],
                    "table_name": "unknown_table",
                },
                "columns": SALES_COLUMNS,
            }
        },
    )

    assert response.status_code == 404


@pytest.mark.parametrize(
    ("endpoint", "columns"),
    [
        (
            "/datasets/unknown/tables/sales/"
            "business-analytics/sales/metrics",
            {
                "date": "date",
                "quantity": "quantity",
                "unit_price": "price",
            },
        ),
        (
            "/datasets/unknown/tables/procurement/"
            "business-analytics/procurement/metrics",
            {
                "quantity": "quantity",
                "unit_cost": "unit_cost",
            },
        ),
        (
            "/datasets/unknown/tables/inventory/"
            "business-analytics/inventory/metrics",
            {
                "quantity": "quantity",
            },
        ),
    ],
)
def test_business_analytics_dataset_not_found(
    client,
    endpoint,
    columns,
):
    response = client.post(
        endpoint,
        json={"columns": columns},
    )

    assert response.status_code == 404