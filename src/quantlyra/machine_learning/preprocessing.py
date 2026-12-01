import pandas as pd

from pandas.api.types import (
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_scalar,
    is_numeric_dtype,
)

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.preprocessing import FunctionTransformer


def _to_string(data):
    return data.astype(str)


def _validate_dataframe(dataframe: pd.DataFrame) -> None:
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame")

    if dataframe.empty:
        raise ValueError("DataFrame is empty")

    if len(dataframe.columns) == 0:
        raise ValueError("DataFrame has no columns")

    if not dataframe.columns.is_unique:
        raise ValueError("DataFrame contains duplicate column names")

    if dataframe.columns.isna().any():
        raise ValueError("Column names cannot be missing")


def detect_feature_types(
    dataframe: pd.DataFrame,
) -> dict[str, list[str]]:
    _validate_dataframe(dataframe)

    numeric_columns = []
    categorical_columns = []

    for column in dataframe.columns:
        series = dataframe[column]

        if series.isna().all():
            raise ValueError(
                f"Column '{column}' contains only missing values"
            )

        if is_datetime64_any_dtype(series):
            raise ValueError(
                f"Datetime column '{column}' must be transformed "
                "before preprocessing"
            )

        if is_bool_dtype(series):
            categorical_columns.append(column)
        elif is_numeric_dtype(series):
            numeric_columns.append(column)
        elif (
            pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
            or isinstance(series.dtype, pd.CategoricalDtype)
        ):
            non_scalar_values = [
                value
                for value in series.dropna()
                if not is_scalar(value)
            ]

            if non_scalar_values:
                raise TypeError(
                    f"Column '{column}' contains non-scalar values"
                )

            categorical_columns.append(column)
        else:
            raise TypeError(
                f"Unsupported data type in column '{column}': "
                f"{series.dtype}"
            )

    return {
        "numeric": numeric_columns,
        "categorical": categorical_columns,
    }


def build_preprocessor(
    dataframe: pd.DataFrame,
    scale_numeric: bool = True,
) -> ColumnTransformer:
    feature_types = detect_feature_types(dataframe)

    numeric_columns = feature_types["numeric"]
    categorical_columns = feature_types["categorical"]

    transformers = []

    if numeric_columns:
        numeric_steps = [
            ("imputer", SimpleImputer(strategy="median")),
        ]

        if scale_numeric:
            numeric_steps.append(
                ("scaler", StandardScaler())
            )

        numeric_pipeline = Pipeline(steps=numeric_steps)

        transformers.append(
            ("numeric", numeric_pipeline, numeric_columns)
        )

    if categorical_columns:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "to_string",
                    FunctionTransformer(
                        _to_string,
                        feature_names_out="one-to-one",
                    ),
                ),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore"),
                ),
            ]
        )

        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    if not transformers:
        raise ValueError("No supported features found")

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )
