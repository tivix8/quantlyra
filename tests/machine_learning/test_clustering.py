import numpy as np
import pandas as pd
import pytest

from sklearn.pipeline import Pipeline

from quantlyra.machine_learning import (
    ClusteringResult,
    cluster_data,
)


@pytest.fixture
def clustered_data():
    rng = np.random.default_rng(42)

    first_cluster = rng.normal(
        loc=[0, 0],
        scale=0.5,
        size=(30, 2),
    )

    second_cluster = rng.normal(
        loc=[10, 10],
        scale=0.5,
        size=(30, 2),
    )

    third_cluster = rng.normal(
        loc=[20, 0],
        scale=0.5,
        size=(30, 2),
    )

    data = np.vstack([
        first_cluster,
        second_cluster,
        third_cluster,
    ])

    return pd.DataFrame(
        data,
        columns=["feature_1", "feature_2"],
    )


def test_kmeans_clustering(clustered_data):
    result = cluster_data(
        clustered_data,
        method="kmeans",
        n_clusters=3,
    )

    assert isinstance(result, ClusteringResult)
    assert result.method == "kmeans"
    assert result.clusters_count == 3
    assert result.noise_count == 0
    assert len(result.labels) == len(clustered_data)
    assert isinstance(result.model, Pipeline)


def test_kmeans_returns_cluster_sizes(clustered_data):
    result = cluster_data(
        clustered_data,
        method="kmeans",
        n_clusters=3,
    )

    assert sum(result.cluster_sizes.values()) == len(clustered_data)
    assert len(result.cluster_sizes) == 3


def test_kmeans_calculates_silhouette_score(clustered_data):
    result = cluster_data(
        clustered_data,
        method="kmeans",
        n_clusters=3,
    )

    assert result.silhouette_score is not None
    assert -1 <= result.silhouette_score <= 1


def test_kmeans_is_reproducible(clustered_data):
    first = cluster_data(
        clustered_data,
        method="kmeans",
        n_clusters=3,
        random_state=42,
    )

    second = cluster_data(
        clustered_data,
        method="kmeans",
        n_clusters=3,
        random_state=42,
    )

    assert first.labels.equals(second.labels)


def test_kmeans_preserves_dataframe_index(clustered_data):
    dataframe = clustered_data.copy()
    dataframe.index = range(100, 100 + len(dataframe))

    result = cluster_data(dataframe)

    assert result.labels.index.tolist() == dataframe.index.tolist()


def test_kmeans_with_categorical_features():
    dataframe = pd.DataFrame({
        "city": ["Moscow"] * 20 + ["London"] * 20,
        "sales": list(range(20)) + list(range(100, 120)),
    })

    result = cluster_data(
        dataframe,
        method="kmeans",
        n_clusters=2,
    )

    assert len(result.labels) == len(dataframe)


def test_dbscan_clustering():
    rng = np.random.default_rng(42)

    first_cluster = rng.normal(
        loc=[0, 0],
        scale=0.2,
        size=(30, 2),
    )

    second_cluster = rng.normal(
        loc=[5, 5],
        scale=0.2,
        size=(30, 2),
    )

    data = np.vstack([first_cluster, second_cluster])

    dataframe = pd.DataFrame(
        data,
        columns=["feature_1", "feature_2"],
    )

    result = cluster_data(
        dataframe,
        method="dbscan",
        eps=0.5,
        min_samples=4,
    )

    assert result.method == "dbscan"
    assert result.clusters_count == 2
    assert len(result.labels) == len(dataframe)


def test_dbscan_detects_noise():
    rng = np.random.default_rng(42)

    cluster = rng.normal(
        loc=[0, 0],
        scale=0.2,
        size=(30, 2),
    )

    outlier = np.array([[10, 10]])

    dataframe = pd.DataFrame(
        np.vstack([cluster, outlier]),
        columns=["feature_1", "feature_2"],
    )

    result = cluster_data(
        dataframe,
        method="dbscan",
        eps=0.5,
        min_samples=4,
    )

    assert result.labels.iloc[-1] == -1
    assert result.noise_count >= 1


def test_dbscan_silhouette_excludes_noise():
    rng = np.random.default_rng(42)

    first_cluster = rng.normal(
        loc=[0, 0],
        scale=0.2,
        size=(30, 2),
    )

    second_cluster = rng.normal(
        loc=[5, 5],
        scale=0.2,
        size=(30, 2),
    )

    dataframe = pd.DataFrame(
        np.vstack([
            first_cluster,
            second_cluster,
            [[10, 10]],
        ]),
        columns=["feature_1", "feature_2"],
    )

    result = cluster_data(
        dataframe,
        method="dbscan",
        eps=0.5,
        min_samples=4,
    )

    assert result.silhouette_score is not None
    assert -1 <= result.silhouette_score <= 1


def test_dbscan_returns_none_silhouette_for_one_cluster():
    dataframe = pd.DataFrame({
        "feature": np.arange(10, dtype=float),
    })

    result = cluster_data(
        dataframe,
        method="dbscan",
        eps=100,
        min_samples=2,
    )

    assert result.clusters_count == 1
    assert result.silhouette_score is None


def test_invalid_method(clustered_data):
    with pytest.raises(ValueError, match="Method must be"):
        cluster_data(
            clustered_data,
            method="unknown",
        )


def test_invalid_number_of_clusters(clustered_data):
    with pytest.raises(ValueError, match="Number of clusters"):
        cluster_data(
            clustered_data,
            method="kmeans",
            n_clusters=1,
        )


def test_number_of_clusters_cannot_exceed_rows():
    dataframe = pd.DataFrame({
        "feature": [1, 2, 3],
    })

    with pytest.raises(ValueError, match="Number of clusters"):
        cluster_data(
            dataframe,
            method="kmeans",
            n_clusters=3,
        )


def test_invalid_dbscan_epsilon(clustered_data):
    with pytest.raises(ValueError, match="Epsilon"):
        cluster_data(
            clustered_data,
            method="dbscan",
            eps=0,
        )


def test_invalid_dbscan_min_samples(clustered_data):
    with pytest.raises(ValueError, match="Minimum samples"):
        cluster_data(
            clustered_data,
            method="dbscan",
            min_samples=0,
        )


def test_empty_dataframe():
    with pytest.raises(ValueError, match="DataFrame is empty"):
        cluster_data(pd.DataFrame())


def test_non_dataframe_input():
    with pytest.raises(TypeError, match="pandas DataFrame"):
        cluster_data([1, 2, 3, 4])


def test_small_dataframe():
    dataframe = pd.DataFrame({
        "feature": [1, 2],
    })

    with pytest.raises(ValueError, match="At least 3 rows"):
        cluster_data(dataframe)


def test_duplicate_columns():
    dataframe = pd.DataFrame(
        [[1, 2], [3, 4], [5, 6]],
        columns=["feature", "feature"],
    )

    with pytest.raises(ValueError, match="duplicate column names"):
        cluster_data(dataframe)


def test_infinite_values_are_rejected():
    dataframe = pd.DataFrame({
        "feature": [1, 2, 3, np.inf, 5],
    })

    with pytest.raises(ValueError, match="infinite numeric values"):
        cluster_data(dataframe)
