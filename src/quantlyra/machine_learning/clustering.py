from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline

from .preprocessing import build_preprocessor


@dataclass
class ClusteringResult:
    labels: pd.Series
    cluster_sizes: dict[int, int]
    method: str
    model: Pipeline
    silhouette_score: float | None
    details: dict[str, Any]

    @property
    def clusters_count(self) -> int:
        return sum(
            1
            for cluster_id in self.cluster_sizes
            if cluster_id != -1
        )

    @property
    def noise_count(self) -> int:
        return self.cluster_sizes.get(-1, 0)


def _validate_dataframe(dataframe: pd.DataFrame) -> None:
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame")

    if dataframe.empty:
        raise ValueError("DataFrame is empty")

    if len(dataframe) < 3:
        raise ValueError("At least 3 rows are required")

    if len(dataframe.columns) == 0:
        raise ValueError("DataFrame has no columns")

    if not dataframe.columns.is_unique:
        raise ValueError("DataFrame contains duplicate column names")

    if dataframe.columns.isna().any():
        raise ValueError("Column names cannot be missing")

    numeric_data = dataframe.select_dtypes(include="number")

    if np.isinf(numeric_data.to_numpy(dtype=float, na_value=np.nan)).any():
        raise ValueError("DataFrame contains infinite numeric values")


def _calculate_silhouette(
    transformed_data,
    labels: np.ndarray,
    method: str,
) -> float | None:
    valid_mask = labels != -1 if method == "dbscan" else np.ones(
        len(labels),
        dtype=bool,
    )

    valid_labels = labels[valid_mask]
    unique_labels = np.unique(valid_labels)

    if len(unique_labels) < 2:
        return None

    if len(unique_labels) >= len(valid_labels):
        return None

    valid_data = transformed_data[valid_mask]

    return float(
        silhouette_score(
            valid_data,
            valid_labels,
        )
    )


def cluster_data(
    dataframe: pd.DataFrame,
    method: str = "kmeans",
    n_clusters: int = 3,
    eps: float = 0.5,
    min_samples: int = 5,
    random_state: int = 42,
) -> ClusteringResult:
    _validate_dataframe(dataframe)

    if method not in {"kmeans", "dbscan"}:
        raise ValueError("Method must be 'kmeans' or 'dbscan'")

    if not isinstance(random_state, int) or isinstance(random_state, bool):
        raise TypeError("Random state must be an integer")

    if method == "kmeans":
        if not isinstance(n_clusters, int) or isinstance(n_clusters, bool):
            raise TypeError("Number of clusters must be an integer")

        if not 2 <= n_clusters < len(dataframe):
            raise ValueError(
                "Number of clusters must be at least 2 "
                "and less than the number of rows"
            )

        estimator = KMeans(
            n_clusters=n_clusters,
            random_state=random_state,
            n_init=10,
        )

    else:
        if not isinstance(eps, (int, float)) or isinstance(eps, bool):
            raise TypeError("Epsilon must be numeric")

        if not np.isfinite(eps) or eps <= 0:
            raise ValueError("Epsilon must be a positive finite number")

        if not isinstance(min_samples, int) or isinstance(min_samples, bool):
            raise TypeError("Minimum samples must be an integer")

        if min_samples < 1:
            raise ValueError("Minimum samples must be positive")

        estimator = DBSCAN(
            eps=eps,
            min_samples=min_samples,
        )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(dataframe)),
            ("model", estimator),
        ]
    )

    pipeline.fit(dataframe)

    if method == "kmeans":
        labels = pipeline.predict(dataframe)
    else:
        labels = pipeline.named_steps["model"].labels_

    labels = np.asarray(labels, dtype=int)

    label_series = pd.Series(
        labels,
        index=dataframe.index,
        name="cluster",
    )

    cluster_sizes = {
        int(cluster_id): int(count)
        for cluster_id, count in label_series.value_counts().items()
    }

    transformed_data = pipeline.named_steps[
        "preprocessor"
    ].transform(dataframe)

    score = _calculate_silhouette(
        transformed_data,
        labels,
        method,
    )

    details = {
        "rows_analyzed": len(dataframe),
        "features_used": list(dataframe.columns),
    }

    if method == "kmeans":
        details.update({
            "n_clusters": n_clusters,
            "inertia": float(
                pipeline.named_steps["model"].inertia_
            ),
        })
    else:
        details.update({
            "eps": eps,
            "min_samples": min_samples,
        })

    return ClusteringResult(
        labels=label_series,
        cluster_sizes=cluster_sizes,
        method=method,
        model=pipeline,
        silhouette_score=score,
        details=details,
    )
