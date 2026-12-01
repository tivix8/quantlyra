from fastapi.testclient import TestClient

from quantlyra.api.app import create_app
from quantlyra.data_integration.models import (
    ColumnPair,
    TableRef,
    TableRelationship,
)


def test_relationships_persist_between_app_instances(tmp_path):
    first_app = create_app(data_dir=tmp_path)

    relationship = TableRelationship(
        left_table=TableRef(
            source_id="sales",
            table_name="orders",
        ),
        right_table=TableRef(
            source_id="sales",
            table_name="customers",
        ),
        key_pairs=[
            ColumnPair(
                left_column="customer_id",
                right_column="id",
            )
        ],
        key_schema_fingerprint="test-schema",
    )

    saved_relationship = (
        first_app.state.relationship_manager.add_relationship(
            relationship
        )
    )

    second_app = create_app(data_dir=tmp_path)

    restored_relationship = (
        second_app.state.relationship_manager.get_relationship(
            saved_relationship.relationship_id
        )
    )

    assert restored_relationship is not None
    assert (
        restored_relationship.relationship_id
        == saved_relationship.relationship_id
    )
    assert (
        restored_relationship.left_table
        == saved_relationship.left_table
    )
    assert (
        restored_relationship.right_table
        == saved_relationship.right_table
    )
