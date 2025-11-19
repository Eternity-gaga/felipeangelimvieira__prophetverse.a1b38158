"""Fourier effects for time series forecasting with seasonality."""

from typing import Dict, List, Union

import jax.numpy as jnp
import numpyro.distributions as dist
import pandas as pd
from sktime.transformations.series.fourier import FourierFeatures

from prophetverse.effects.base import EFFECT_APPLICATION_TYPE, BaseEffect
from prophetverse.effects.linear import LinearEffect
from prophetverse.sktime._expand_column_per_level import ExpandColumnPerLevel

__all__ = ["LinearFourierSeasonality"]


class LinearFourierSeasonality(BaseEffect):
    """Linear Fourier Seasonality effect.

    Compute the linear seasonality using Fourier features.

    Parameters
    ----------
    sp_list : List[float]
        List of seasonal periods.
    fourier_terms_list : List[int]
        List of number of Fourier terms to use for each seasonal period.
    freq : str
        Frequency of the time series. Example: "D" for daily, "W" for weekly, etc.
    prior_scale : float, optional
        Scale of the prior distribution for the effect, by default 1.0.
    effect_mode : str, optional
        Either "multiplicative" or "additive" by default "additive".
    """
    _tags = {'supports_multivariate': True, 'skip_predict_if_no_match': False}

    def __init__(self, sp_list: List[float], fourier_terms_list: List[int],
        freq: Union[str, None], prior_scale: float=1.0, effect_mode:
        EFFECT_APPLICATION_TYPE='additive'):
        self.sp_list = sp_list
        self.fourier_terms_list = fourier_terms_list
        self.freq = freq
        self.prior_scale = prior_scale
        self.effect_mode = effect_mode
        self.fourier_transformer = None
        self.linear_effect = None

    def _fit(self, y: pd.DataFrame, X: pd.DataFrame, scale: float=1.0):
        # Create Fourier features transformer
        self.fourier_transformer = FourierFeatures(
            sp_list=self.sp_list,
            fourier_terms_list=self.fourier_terms_list,
            freq=self.freq
        )
        
        # Fit the transformer
        fourier_features = self.fourier_transformer.fit_transform(X.index.to_series())
        
        # Initialize linear effect
        self.linear_effect = LinearEffect(
            effect_name="fourier_seasonality",
            prior_scale=self.prior_scale,
            effect_mode=self.effect_mode
        )
        
        # Fit the linear effect
        self.linear_effect._fit(y, fourier_features, scale)

    def _transform(self, X: pd.DataFrame, fh: pd.Index) -> jnp.ndarray:
        if self.fourier_transformer is None:
            raise RuntimeError("The effect must be fitted before transformation")
            
        # Generate Fourier features for the given time index
        time_index = fh if fh is not None else X.index
        fourier_features = self.fourier_transformer.transform(time_index.to_series())
        
        # Convert to jax array
        return jnp.array(fourier_features.values)

    def _predict(self, data: Dict, predicted_effects: Dict[str, jnp.ndarray]
        ) -> jnp.ndarray:
        if self.linear_effect is None:
            raise RuntimeError("The effect must be fitted before prediction")
            
        # Apply the linear effect to the Fourier features
        return self.linear_effect._predict(
            {"fourier_seasonality": data},
            predicted_effects
        )
