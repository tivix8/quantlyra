from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
from typing import Any
from uuid import uuid4

from .model_storage import load_model, save_model
from .models import MLTrainingResult


REGISTRY_VERSION = 1


@dataclass
class ModelRegistryEntry:
    model_id: str
    name: str
    created_at: str
    task_type: str
    target_column: str
    feature_columns: list[str]
    algorithm: str
    metrics: dict[str, float]
    training_rows: int
    testing_rows: int
    artifact_file: str
    description: str = ""
    tags: list[str] | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelRegistryEntry":
        return cls(**data)


class ModelRegistry:
    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self.artifacts_directory = self.directory / "models"
        self.registry_path = self.directory / "registry.json"

        self.artifacts_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    def _read_registry(self) -> list[dict[str, Any]]:
        if not self.registry_path.exists():
            return []

        try:
            with self.registry_path.open(
                "r",
                encoding="utf-8",
            ) as file:
                data = json.load(file)
        except (json.JSONDecodeError, OSError) as error:
            raise ValueError("Could not read model registry") from error

        if not isinstance(data, dict):
            raise ValueError("Invalid model registry format")

        if data.get("version") != REGISTRY_VERSION:
            raise ValueError("Unsupported model registry version")

        models = data.get("models")

        if not isinstance(models, list):
            raise ValueError("Invalid models list in registry")

        return models

    def _write_registry(
        self,
        models: list[dict[str, Any]],
    ) -> None:
        self.directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary_path = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.directory,
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)

                json.dump(
                    {
                        "version": REGISTRY_VERSION,
                        "models": models,
                    },
                    temporary_file,
                    ensure_ascii=False,
                    indent=2,
                )

            temporary_path.replace(self.registry_path)

        except Exception:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

            raise

    @staticmethod
    def _validate_name(name: str) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Model name must be a non-empty string")

    @staticmethod
    def _validate_tags(tags: list[str] | None) -> None:
        if tags is None:
            return

        if not isinstance(tags, list):
            raise TypeError("Tags must be a list of strings")

        if any(
            not isinstance(tag, str) or not tag.strip()
            for tag in tags
        ):
            raise ValueError("Tags must contain non-empty strings")

    def register_model(
        self,
        training_result: MLTrainingResult,
        name: str,
        description: str = "",
        tags: list[str] | None = None,
    ) -> ModelRegistryEntry:
        self._validate_name(name)
        self._validate_tags(tags)

        if not isinstance(training_result, MLTrainingResult):
            raise TypeError("Expected an MLTrainingResult instance")

        if not isinstance(description, str):
            raise TypeError("Description must be a string")

        models = self._read_registry()

        model_id = str(uuid4())
        artifact_file = f"{model_id}.joblib"
        artifact_path = self.artifacts_directory / artifact_file

        save_model(
            training_result,
            artifact_path,
        )

        entry = ModelRegistryEntry(
            model_id=model_id,
            name=name.strip(),
            created_at=datetime.now(timezone.utc).isoformat(),
            task_type=training_result.task_type.value,
            target_column=training_result.target_column,
            feature_columns=list(training_result.feature_columns),
            algorithm=training_result.selected_algorithm,
            metrics={
                key: float(value)
                for key, value in training_result.metrics.items()
            },
            training_rows=training_result.training_rows,
            testing_rows=training_result.testing_rows,
            artifact_file=artifact_file,
            description=description,
            tags=list(tags) if tags is not None else [],
        )

        try:
            models.append(asdict(entry))
            self._write_registry(models)
        except Exception:
            artifact_path.unlink(missing_ok=True)
            raise

        return entry

    def list_models(self) -> list[ModelRegistryEntry]:
        models = self._read_registry()

        entries = [
            ModelRegistryEntry.from_dict(model)
            for model in models
        ]

        return sorted(
            entries,
            key=lambda entry: entry.created_at,
            reverse=True,
        )

    def get_entry(self, model_id: str) -> ModelRegistryEntry:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("Model ID must be a non-empty string")

        for model in self._read_registry():
            if model.get("model_id") == model_id:
                return ModelRegistryEntry.from_dict(model)

        raise KeyError(f"Model not found: {model_id}")

    def get_model(self, model_id: str) -> MLTrainingResult:
        entry = self.get_entry(model_id)

        artifact_name = Path(entry.artifact_file)

        if (
            artifact_name.name != entry.artifact_file
            or artifact_name.suffix != ".joblib"
        ):
            raise ValueError("Invalid artifact path in model registry")

        artifact_path = self.artifacts_directory / artifact_name

        return load_model(artifact_path)

    def delete_model(self, model_id: str) -> None:
        entry = self.get_entry(model_id)

        artifact_name = Path(entry.artifact_file)

        if (
            artifact_name.name != entry.artifact_file
            or artifact_name.suffix != ".joblib"
        ):
            raise ValueError("Invalid artifact path in model registry")

        models = [
            model
            for model in self._read_registry()
            if model.get("model_id") != model_id
        ]

        self._write_registry(models)

        artifact_path = self.artifacts_directory / artifact_name
        artifact_path.unlink(missing_ok=True)
