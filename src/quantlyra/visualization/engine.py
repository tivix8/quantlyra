from collections.abc import Sequence
import pandas as pd

from quantlyra.visualization.charts import build_chart
from quantlyra.visualization.models import ChartConfig, ChartResult


class VisualizationEngine:
    def build(
        self,
        dataframe: pd.DataFrame,
        config: ChartConfig,
    ) -> ChartResult:
        return build_chart(dataframe, config)

    def build_many(
        self,
        dataframe: pd.DataFrame,
        configs: Sequence[ChartConfig],
    ) -> list[ChartResult]:
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("dataframe must be a pandas DataFrame")

        if not isinstance(configs, Sequence):
            raise TypeError("configs must be a sequence")

        if isinstance(configs, (str, bytes)):
            raise TypeError("configs must contain ChartConfig objects")

        if not configs:
            raise ValueError("configs cannot be empty")

        results = []

        for config in configs:
            results.append(build_chart(dataframe, config))

        return results
