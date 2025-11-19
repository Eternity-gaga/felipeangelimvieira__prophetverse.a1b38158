"""Contains the implementation of the HierarchicalProphet forecaster."""

from typing import Any, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sktime.forecasting.base import ForecastingHorizon
from sktime.transformations.base import BaseTransformer
from sktime.transformations.hierarchical.aggregate import Aggregator

from prophetverse.models import multivariate_model
from prophetverse.sktime.base import BaseEffect, BaseProphetForecaster
from prophetverse.utils import loc_bottom_series, reindex_time_series, series_to_tensor

from ._expand_column_per_level import ExpandColumnPerLevel


class HierarchicalProphet(BaseProphetForecaster):
    """Implementation of HierarchicalProphet class as described in the docstring."""
    
    _tags = {
        'authors': 'felipeangelimvieira',
        'maintainers': 'felipeangelimvieira',
        'python_dependencies': 'prophetverse',
        'scitype:y': 'univariate',
        'ignores-exogeneous-X': False,
        'handles-missing-data': False,
        'y_inner_mtype': ['pd.DataFrame', 'pd-multiindex', 'pd_multiindex_hier'],
        'X_inner_mtype': ['pd.DataFrame', 'pd-multiindex', 'pd_multiindex_hier'],
        'requires-fh-in-fit': False,
        'X-y-must-have-same-index': False,
        'fit_is_empty': False,
        'capability:pred_int': True,
        'capability:pred_int:insample': True
    }

    def __init__(
        self,
        trend: Union[BaseEffect, str] = 'linear',
        changepoint_interval: int = 25,
        changepoint_range: Union[float, int] = 0.8,
        changepoint_prior_scale: float = 0.001,
        offset_prior_scale: float = 0.1,
        capacity_prior_scale=0.2,
        capacity_prior_loc=1.1,
        feature_transformer: BaseTransformer = None,
        exogenous_effects=None,
        default_effect=None,
        shared_features=None,
        mcmc_samples=2000,
        mcmc_warmup=200,
        mcmc_chains=4,
        inference_method='map',
        optimizer_name='Adam',
        optimizer_kwargs=None,
        optimizer_steps=100000,
        noise_scale=0.05,
        correlation_matrix_concentration=1.0,
        rng_key=None,
        inference_engine=None
    ):
        super().__init__()
        
        self.trend = trend
        self.changepoint_interval = changepoint_interval
        self.changepoint_range = changepoint_range
        self.changepoint_prior_scale = changepoint_prior_scale
        self.offset_prior_scale = offset_prior_scale
        self.capacity_prior_scale = capacity_prior_scale
        self.capacity_prior_loc = capacity_prior_loc
        self.feature_transformer = feature_transformer
        self.exogenous_effects = exogenous_effects if exogenous_effects is not None else []
        self.default_effect = default_effect
        self.shared_features = shared_features if shared_features is not None else []
        self.mcmc_samples = mcmc_samples
        self.mcmc_warmup = mcmc_warmup
        self.mcmc_chains = mcmc_chains
        self.inference_method = inference_method
        self.optimizer_name = optimizer_name
        self.optimizer_kwargs = optimizer_kwargs if optimizer_kwargs is not None else {'step_size': 1e-4}
        self.optimizer_steps = optimizer_steps
        self.noise_scale = noise_scale
        self.correlation_matrix_concentration = correlation_matrix_concentration
        self.rng_key = rng_key
        self.inference_engine = inference_engine
        
        self._validate_hyperparams()

    def _validate_hyperparams(self):
        if not isinstance(self.changepoint_interval, int) or self.changepoint_interval <= 0:
            raise ValueError("changepoint_interval must be a positive integer")
            
        if isinstance(self.changepoint_range, float):
            if not 0 <= self.changepoint_range <= 1:
                raise ValueError("If float, changepoint_range must be between 0 and 1")
        elif isinstance(self.changepoint_range, int):
            pass  # Actual validation against data length happens during fit
        else:
            raise ValueError("changepoint_range must be float or int")
            
        if self.changepoint_prior_scale <= 0:
            raise ValueError("changepoint_prior_scale must be positive")
            
        if self.offset_prior_scale <= 0:
            raise ValueError("offset_prior_scale must be positive")
            
        if self.capacity_prior_scale <= 0:
            raise ValueError("capacity_prior_scale must be positive")

    def _get_fit_data(self, y, X, fh):
        y_bottom = loc_bottom_series(y)
        X_bottom = loc_bottom_series(X) if X is not None else None
        
        y_tensor = series_to_tensor(y_bottom)
        X_tensor = series_to_tensor(X_bottom) if X_bottom is not None else None
        
        return {
            'y': y_tensor,
            'X': X_tensor,
            'fh': fh.to_relative(self.cutoff) if hasattr(self, 'cutoff') else fh
        }

    def _get_predict_data(self, X: pd.DataFrame, fh: ForecastingHorizon) -> np.ndarray:
        X_bottom = loc_bottom_series(X) if X is not None else None
        X_tensor = series_to_tensor(X_bottom) if X_bottom is not None else None
        
        return X_tensor

    def predict_samples(self, fh: ForecastingHorizon, X: Optional[pd.DataFrame] = None) -> np.ndarray:
        predict_data = self._get_predict_data(X, fh)
        samples = multivariate_model.predict(
            self.model_,
            predict_data,
            fh.to_relative(self.cutoff),
            self.rng_key
        )
        return samples

    def _filter_series_tuples(self, levels: List[Tuple]) -> List[Tuple]:
        return [level for level in levels if len(level) == max(len(l) for l in levels)]

    @property
    def n_series(self):
        if hasattr(self, 'y_train'):
            return len(loc_bottom_series(self.y_train).index.droplevel(-1).unique())
        return 0

    def _postprocess_output(self, y: pd.DataFrame) -> pd.DataFrame:
        aggregator = Aggregator()
        return aggregator.fit_transform(y)

    @classmethod
    def get_test_params(cls, parameter_set='default') -> List[dict[str, Any]]:
        return [
            {
                'trend': 'linear',
                'changepoint_interval': 10,
                'changepoint_range': 0.5,
                'noise_scale': 0.1
            },
            {
                'trend': 'logistic',
                'changepoint_prior_scale': 0.01,
                'capacity_prior_scale': 0.5,
                'optimizer_steps': 1000
            }
        ]
