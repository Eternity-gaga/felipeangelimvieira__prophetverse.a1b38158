"""Utility to obtain the seasonal transformer for sktime."""

import pandas as pd
from sktime.transformations.series.fourier import FourierFeatures

from prophetverse.utils.deprecation import deprecation_warning


# TODO(felipeangelimvieira): Remove this function in version 0.6.0
def seasonal_transformer(freq='D', yearly_seasonality=False,
    weekly_seasonality=False) ->pd.DataFrame:
    """
    Transform the seasonality parameters into a pandas DataFrame.

    Parameters
    ----------
    freq : str, optional
        The frequency of the time series. Defaults to "D".
    yearly_seasonality : bool or int, optional
        Whether to include yearly seasonality. If bool, the number of Fourier terms is
        set to 10. If int, the number of Fourier terms is set to the specified value.
        Defaults to False.
    weekly_seasonality : bool or int, optional
        Whether to include weekly seasonality. If bool, the number of Fourier terms
        is set to 3. If int, the number of Fourier terms is set to the specified value.
        Defaults to False.

    Returns
    -------
    pd.DataFrame
        A pandas DataFrame containing the seasonality parameters.

    Raises
    ------
    ValueError
        If yearly_seasonality or weekly_seasonality is not a boolean or an integer.
    """
    # Validate input types
    if not isinstance(yearly_seasonality, (bool, int)):
        raise ValueError("yearly_seasonality must be a boolean or integer")
    if not isinstance(weekly_seasonality, (bool, int)):
        raise ValueError("weekly_seasonality must be a boolean or integer")

    # Process yearly seasonality
    yearly_terms = 0
    if isinstance(yearly_seasonality, bool):
        yearly_terms = 10 if yearly_seasonality else 0
    else:
        yearly_terms = max(0, yearly_seasonality)

    # Process weekly seasonality
    weekly_terms = 0
    if isinstance(weekly_seasonality, bool):
        weekly_terms = 3 if weekly_seasonality else 0
    else:
        weekly_terms = max(0, weekly_seasonality)

    # Create and return DataFrame
    return pd.DataFrame({
        'freq': [freq],
        'yearly_seasonality': [yearly_terms > 0],
        'yearly_terms': [yearly_terms],
        'weekly_seasonality': [weekly_terms > 0],
        'weekly_terms': [weekly_terms]
    })
