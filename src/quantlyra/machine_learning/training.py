import numpy as np
import pandas as pd

from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression

from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline

from .models import (
    MLModelConfig,
    MLTaskType,
    MLTrainingConfig,
    MLTrainingResult,
)
from .preprocessing import build_preprocessor
from .evaluation import (
    calculate_confusion_matrix,
    calculate_metrics,
)

def _validate_training_data(
    dataframe: pd.DataFrame,
    model_config: MLModelConfig,
) -> tuple[pd.DataFrame, pd.Series]:
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame")

    if dataframe.empty:
        raise ValueError("DataFrame is empty")

    if not dataframe.columns.is_unique:
        raise ValueError("DataFrame contains duplicate column names")

    if model_config.target_column not in dataframe.columns:
        raise ValueError(
            f"Target column '{model_config.target_column}' not found"
        )

    if model_config.feature_columns is None:
        feature_columns = [
            column
            for column in dataframe.columns
            if column != model_config.target_column
        ]
    else:
        feature_columns = model_config.feature_columns

    if not feature_columns:
        raise ValueError("No feature columns available")

    missing_columns = [
        column
        for column in feature_columns
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Feature columns not found: {missing_columns}"
        )

    if model_config.target_column in feature_columns:
        raise ValueError("Target column cannot be used as a feature")

    X = dataframe[feature_columns].copy()
    y = dataframe[model_config.target_column].copy()

    if y.isna().any():
        raise ValueError("Target column contains missing values")

    if y.nunique() < 2:
        raise ValueError(
            "Target column must contain at least two unique values"
        )

    if model_config.task_type == MLTaskType.REGRESSION:
        if not pd.api.types.is_numeric_dtype(y):
            raise TypeError("Regression target must be numeric")

        if not np.isfinite(y.to_numpy(dtype=float)).all():
            raise ValueError(
                "Regression target contains infinite values"
            )

    return X, y


def _build_candidates(
    task_type: MLTaskType,
    random_state: int,
) -> dict[str, object]:
    if task_type == MLTaskType.REGRESSION:
        return {
            "linear_regression": LinearRegression(),
            "random_forest": RandomForestRegressor(
                n_estimators=200,
                random_state=random_state,
                n_jobs=-1,
            ),
            "extra_trees": ExtraTreesRegressor(
                n_estimators=200,
                random_state=random_state,
                n_jobs=-1,
            ),
        }

    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            random_state=random_state,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            random_state=random_state,
            n_jobs=-1,
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=200,
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def _build_pipeline(
    X: pd.DataFrame,
    estimator: object,
) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(X)),
            ("model", estimator),
        ]
    )


def _get_cv(
    y_train: pd.Series,
    task_type: MLTaskType,
    training_config: MLTrainingConfig,
):
    if task_type == MLTaskType.CLASSIFICATION:
        class_counts = y_train.value_counts()

        if class_counts.min() < 2:
            raise ValueError(
                "Each class must have at least two training samples "
                "for cross-validation"
            )

        max_folds = int(class_counts.min())
        default_folds = min(5, max_folds)

        folds = (
            training_config.cross_validation
            if training_config.cross_validation
            else default_folds
        )

        if folds > max_folds:
            raise ValueError(
                "Cross-validation folds exceed the number of "
                "samples in the smallest class"
            )

        return StratifiedKFold(
            n_splits=folds,
            shuffle=training_config.shuffle,
            random_state=(
                training_config.random_state
                if training_config.shuffle
                else None
            ),
        )

    default_folds = min(5, len(y_train))

    folds = (
        training_config.cross_validation
        if training_config.cross_validation
        else default_folds
    )

    if folds > len(y_train):
        raise ValueError(
            "Cross-validation folds exceed the number of training rows"
        )

    return KFold(
        n_splits=folds,
        shuffle=training_config.shuffle,
        random_state=(
            training_config.random_state
            if training_config.shuffle
            else None
        ),
    )

def _get_feature_importance(
    pipeline: Pipeline,
) -> dict[str, float] | None:
    model = pipeline.named_steps["model"]
    preprocessor = pipeline.named_steps["preprocessor"]

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        coefficients = np.asarray(model.coef_)

        if coefficients.ndim == 1:
            importances = np.abs(coefficients)
        else:
            importances = np.mean(np.abs(coefficients), axis=0)
    else:
        return None

    feature_names = preprocessor.get_feature_names_out()

    if len(feature_names) != len(importances):
        return None

    return {
        str(name): float(importance)
        for name, importance in zip(feature_names, importances)
    }


def train_model(
    dataframe: pd.DataFrame,
    model_config: MLModelConfig,
    training_config: MLTrainingConfig | None = None,
) -> MLTrainingResult:
    if training_config is None:
        training_config = MLTrainingConfig()

    X, y = _validate_training_data(dataframe, model_config)

    if len(X) < 6:
        raise ValueError(
            "At least 6 rows are required for model training"
        )

    stratify = None

    if model_config.task_type == MLTaskType.CLASSIFICATION:
        class_counts = y.value_counts()

        if class_counts.min() < 2:
            raise ValueError(
                "Each class must contain at least two samples"
            )

        test_rows = int(np.ceil(len(X) * training_config.test_size))
        train_rows = len(X) - test_rows

        if (
            test_rows >= len(class_counts)
            and train_rows >= len(class_counts)
        ):
            stratify = y

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=training_config.test_size,
        random_state=(
            training_config.random_state
            if training_config.shuffle
            else None
        ),
        shuffle=training_config.shuffle,
        stratify=stratify,
    )

    if model_config.task_type == MLTaskType.REGRESSION:
        if len(y_test) < 2:
            raise ValueError(
                "At least two test samples are required for regression"
            )

    cv = _get_cv(
        y_train,
        model_config.task_type,
        training_config,
    )

    candidates = _build_candidates(
        model_config.task_type,
        training_config.random_state,
    )

    scoring = (
        "neg_root_mean_squared_error"
        if model_config.task_type == MLTaskType.REGRESSION
        else "f1_macro"
    )

    candidate_scores = {}

    for name, estimator in candidates.items():
        pipeline = _build_pipeline(X_train, estimator)

        scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            error_score="raise",
        )

        candidate_scores[name] = float(np.mean(scores))

    selected_algorithm = max(
        candidate_scores,
        key=candidate_scores.get,
    )

    best_estimator = candidates[selected_algorithm]
    final_pipeline = _build_pipeline(X_train, best_estimator)

    final_pipeline.fit(X_train, y_train)

    predictions = final_pipeline.predict(X_test)

    metrics = calculate_metrics(
        y_test,
        predictions,
        model_config.task_type,
    )

    details = {
        "candidate_scores": candidate_scores,
        "scoring": scoring,
        "cross_validation_folds": cv.n_splits,
    }

    if model_config.task_type == MLTaskType.CLASSIFICATION:
        details["confusion_matrix"] = calculate_confusion_matrix(
            y_test,
            predictions,
            model_config.task_type,
        )

    feature_importance = _get_feature_importance(final_pipeline)

    return MLTrainingResult(
        model=final_pipeline,
        task_type=model_config.task_type,
        target_column=model_config.target_column,
        feature_columns=list(X.columns),
        selected_algorithm=selected_algorithm,
        metrics=metrics,
        training_rows=len(X_train),
        testing_rows=len(X_test),
        predictions=pd.Series(
            predictions,
            index=y_test.index,
            name="prediction",
        ),
        feature_importance=feature_importance,
        details=details,
    )
