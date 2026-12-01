import json

import numpy as np
import pandas as pd
import pytest

from quantlyra.machine_learning import (
    MLModelConfig,
    MLTaskType,
    MLTrainingConfig,
)
from quantlyra.machine_learning.model_registry import ModelRegistry
from quantlyra.machine_learning.training import train_model


@pytest.fixture
def trained_result():
    rng = np.random.default_rng(42)
    size = 60

    area = rng.uniform(20, 150, size)
    rooms = rng.integers(1, 6, size)

    dataframe = pd.DataFrame({
        "area": area,
        "rooms": rooms,
        "price": (
            area * 100000
            + rooms * 500000
            + rng.normal(0, 100000, size)
        ),
    })

    config = MLModelConfig(
        task_type=MLTaskType.REGRESSION,
        target_column="price",
    )

    return train_model(
        dataframe,
        config,
        MLTrainingConfig(cross_validation=3),
    )


@pytest.fixture
def registry(tmp_path):
    return ModelRegistry(tmp_path / "registry")


def test_register_model_creates_registry_entry(
    registry,
    trained_result,
):
    entry = registry.register_model(
        trained_result,
        name="Price prediction",
        description="Test model",
        tags=["regression", "prices"],
    )

    assert entry.model_id
    assert entry.name == "Price prediction"
    assert entry.description == "Test model"
    assert entry.tags == ["regression", "prices"]
    assert entry.task_type == "regression"
    assert entry.target_column == "price"
    assert entry.algorithm == trained_result.selected_algorithm


def test_register_model_creates_artifact(
    registry,
    trained_result,
):
    entry = registry.register_model(
        trained_result,
        name="Price prediction",
    )

    artifact_path = (
        registry.artifacts_directory
        / entry.artifact_file
    )

    assert artifact_path.exists()
    assert artifact_path.is_file()


def test_register_multiple_models(
    registry,
    trained_result,
):
    first = registry.register_model(
        trained_result,
        name="First model",
    )

    second = registry.register_model(
        trained_result,
        name="Second model",
    )

    assert first.model_id != second.model_id
    assert len(registry.list_models()) == 2


def test_list_models_returns_entries(
    registry,
    trained_result,
):
    first = registry.register_model(
        trained_result,
        name="First model",
    )

    second = registry.register_model(
        trained_result,
        name="Second model",
    )

    entries = registry.list_models()
    ids = {entry.model_id for entry in entries}

    assert len(entries) == 2
    assert first.model_id in ids
    assert second.model_id in ids


def test_get_entry_returns_correct_model(
    registry,
    trained_result,
):
    entry = registry.register_model(
        trained_result,
        name="Price prediction",
    )

    loaded_entry = registry.get_entry(entry.model_id)

    assert loaded_entry == entry


def test_get_model_loads_registered_model(
    registry,
    trained_result,
):
    entry = registry.register_model(
        trained_result,
        name="Price prediction",
    )

    loaded_result = registry.get_model(entry.model_id)

    assert loaded_result.task_type == trained_result.task_type
    assert loaded_result.target_column == trained_result.target_column
    assert loaded_result.feature_columns == trained_result.feature_columns
    assert loaded_result.selected_algorithm == trained_result.selected_algorithm


def test_get_model_preserves_predictions(
    registry,
    trained_result,
):
    entry = registry.register_model(
        trained_result,
        name="Price prediction",
    )

    loaded_result = registry.get_model(entry.model_id)

    new_data = pd.DataFrame({
        "area": [45.0, 80.0, 120.0],
        "rooms": [1, 2, 4],
    })

    original = trained_result.model.predict(new_data)
    loaded = loaded_result.model.predict(new_data)

    assert np.allclose(original, loaded)


def test_delete_model_removes_entry_and_artifact(
    registry,
    trained_result,
):
    entry = registry.register_model(
        trained_result,
        name="Price prediction",
    )

    artifact_path = (
        registry.artifacts_directory
        / entry.artifact_file
    )

    registry.delete_model(entry.model_id)

    assert registry.list_models() == []
    assert not artifact_path.exists()


def test_delete_model_does_not_remove_other_models(
    registry,
    trained_result,
):
    first = registry.register_model(
        trained_result,
        name="First model",
    )

    second = registry.register_model(
        trained_result,
        name="Second model",
    )

    registry.delete_model(first.model_id)

    entries = registry.list_models()

    assert len(entries) == 1
    assert entries[0].model_id == second.model_id


def test_get_entry_rejects_unknown_id(registry):
    with pytest.raises(KeyError, match="Model not found"):
        registry.get_entry("unknown-id")


def test_delete_model_rejects_unknown_id(registry):
    with pytest.raises(KeyError, match="Model not found"):
        registry.delete_model("unknown-id")


def test_register_model_rejects_empty_name(
    registry,
    trained_result,
):
    with pytest.raises(ValueError, match="name"):
        registry.register_model(
            trained_result,
            name=" ",
        )


def test_register_model_rejects_invalid_result(registry):
    with pytest.raises(TypeError, match="MLTrainingResult"):
        registry.register_model(
            object(),
            name="Invalid model",
        )


def test_register_model_rejects_invalid_tags(
    registry,
    trained_result,
):
    with pytest.raises(ValueError, match="Tags"):
        registry.register_model(
            trained_result,
            name="Price prediction",
            tags=["valid", ""],
        )


def test_registry_persists_between_instances(
    tmp_path,
    trained_result,
):
    directory = tmp_path / "registry"

    first_registry = ModelRegistry(directory)

    entry = first_registry.register_model(
        trained_result,
        name="Persistent model",
    )

    second_registry = ModelRegistry(directory)

    loaded_entry = second_registry.get_entry(entry.model_id)

    assert loaded_entry == entry


def test_registry_uses_valid_json(
    registry,
    trained_result,
):
    registry.register_model(
        trained_result,
        name="Price prediction",
    )

    with registry.registry_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    assert data["version"] == 1
    assert len(data["models"]) == 1


def test_registry_rejects_corrupted_json(registry):
    registry.registry_path.write_text(
        "{invalid json",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Could not read"):
        registry.list_models()
