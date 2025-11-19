"""Loaders for the datasets used in the examples."""

from pathlib import Path
from typing import Union

import pandas as pd
from sktime.datasets import load_forecastingdata
from sktime.transformations.hierarchical.aggregate import Aggregator

DATASET_MODULE_PATH = Path(__file__).parent


def load_tourism(groupby: Union[list[str], str]='Region'):
    """
    Load the tourism dataset from Athanasopoulos et al. (2011).

    Parameters
    ----------
    groupby : list[str] or str, optional
        The columns to group by. Defaults to "Region".

    Returns
    -------
    pd.DataFrame
        The tourism dataset.

    See Also
    --------
    [1] Athanasopoulos, G., Hyndman, R. J., Song, H., & Wu, D. C. (2011).
    The tourism forecasting competition. International Journal of Forecasting,
    27(3), 822-844.
    """
    # Load the raw tourism data
    df = pd.read_csv(
        "https://robjhyndman.com/data/tourism.csv",
        index_col=0
    )
    
    # Convert index to period index (monthly frequency)
    df.index = pd.PeriodIndex(df.index, freq='M')
    
    # If groupby is specified, aggregate the data
    if groupby is not None:
        if isinstance(groupby, str):
            groupby = [groupby]
        df = Aggregator().transform(df, groupby=groupby)
    
    return df


def load_peyton_manning():
    """Load the Peyton Manning dataset (used in Prophet's documentation).

    Returns
    -------
    pd.DataFrame
        the Peyton Manning dataset.
    """
    df = pd.read_csv(
        "https://raw.githubusercontent.com/facebook/prophet/main/"
        "examples/example_wp_log_peyton_manning.csv"
    )
    df["ds"] = pd.to_datetime(df["ds"]).dt.to_period("D")
    return df.set_index("ds")


def load_tensorflow_github_stars():
    """Load the TensorFlow GitHub stars dataset.

    Returns
    -------
    pd.DataFrame
        The TensorFlow GitHub stars dataset.
    """
    df = pd.read_csv(
        DATASET_MODULE_PATH / "raw/tensorflow_tensorflow-stars-history.csv"
    )
    df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y").dt.to_period("D")
    df = df.set_index("date")
    df = df.sort_index()
    y = df[["day-stars"]]

    return y


def load_pedestrian_count():
    """Load the pedestrian count dataset.

    Returns
    -------
    pd.DataFrame
        The pedestrian count dataset.
    """

    def _parse_data(df):

        dfs = []
        # iterrows
        for _, row in df.iterrows():

            _df = pd.DataFrame(
                data={
                    "pedestrian_count": row["series_value"],
                    "timestamp": pd.period_range(
                        row["start_timestamp"],
                        periods=len(row["series_value"]),
                        freq="H",
                    ),
                },
            )
            _df["series_name"] = row["series_name"]
            dfs.append(_df)

        return pd.concat(dfs).set_index(["series_name", "timestamp"])

    df, _ = load_forecastingdata("pedestrian_counts_dataset")
    return _parse_data(df)
