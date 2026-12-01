from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SalesColumns:
    quantity: str
    date: str
    order_id: str | None = None
    unit_price: str | None = None
    revenue: str | None = None
    product: str | None = None
    category: str | None = None

    def __post_init__(self) -> None:
        if not self.quantity or not self.date:
            raise ValueError("Quantity and date columns are required")

        if (self.unit_price is None) == (self.revenue is None):
            raise ValueError(
                "Specify either unit_price or revenue, but not both"
            )


@dataclass(frozen=True)
class ProcurementColumns:
    quantity: str
    unit_cost: str | None = None
    date: str | None = None
    supplier: str | None = None
    product: str | None = None
    total_cost: str | None = None

    def __post_init__(self) -> None:
        if not self.quantity:
            raise ValueError("Quantity column is required")

        if (self.unit_cost is None) == (self.total_cost is None):
            raise ValueError(
                "Specify either unit_cost or total_cost, but not both"
            )


@dataclass(frozen=True)
class InventoryColumns:
    quantity: str
    unit_cost: str | None = None
    product: str | None = None
    category: str | None = None
    minimum_quantity: str | None = None

    def __post_init__(self) -> None:
        if not self.quantity:
            raise ValueError("Quantity column is required")


@dataclass
class SalesMetrics:
    total_revenue: float
    units_sold: float
    transactions_count: int
    average_order_value: float | None
    rows_count: int


@dataclass
class ProcurementMetrics:
    total_spending: float
    units_purchased: float
    purchases_count: int
    average_purchase_cost: float
    rows_count: int


@dataclass
class InventoryMetrics:
    total_units: float
    inventory_value: float | None
    products_count: int
    low_stock_count: int
    out_of_stock_count: int


@dataclass
class BusinessAnalyticsReport:
    sales: SalesMetrics | None = None
    procurement: ProcurementMetrics | None = None
    inventory: InventoryMetrics | None = None
    details: dict[str, Any] | None = None
