"""Composition of effects (Effects that wrap other effects)."""

from typing import Any, Dict, List

import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
import pandas as pd

from prophetverse.utils.frame_to_array import series_to_tensor_or_array

from .base import BaseEffect

__all__ = ["LiftExperimentLikelihood"]


class LiftExperimentLikelihood(BaseEffect):
    """Wrap an effect and applies a normal likelihood to its output.

    This class uses an input as a reference for the effect, and applies a normal
    likelihood to the output of the effect.

    Parameters
    ----------
    effect : BaseEffect
        The effect to wrap.
    lift_test_results : pd.DataFrame
        A dataframe with the lift test results. Should be in sktime format, and must
        have the same index as the input data.
    prior_scale : float
        The scale of the prior distribution for the likelihood.
    """
    _tags = {'skip_predict_if_no_match': False, 'supports_multivariate': False}

    def __init__(self, effect: BaseEffect, lift_test_results: pd.DataFrame,
        prior_scale: float):
        self.effect = effect
        self.lift_test_results = lift_test_results
        self.prior_scale = prior_scale
        self._input_feature_column_names = None

    def fit(self, y: pd.DataFrame, X: pd.DataFrame, scale: float=1):
        self.effect.fit(y, X, scale)
        self._input_feature_column_names = self.effect.input_feature_column_names

    def _transform(self, X: pd.DataFrame, fh: pd.Index) -> Dict[str, Any]:
        effect_data = self.effect._transform(X, fh)
        lift_data = series_to_tensor_or_array(
            self.lift_test_results.loc[X.index].iloc[:, 0]
        )
        return {
            'effect_data': effect_data,
            'lift_data': lift_data
        }

    def _predict(self, data: Dict, predicted_effects: Dict[str, jnp.ndarray]
        ) -> jnp.ndarray:
        effect_output = self.effect._predict(
            data['effect_data'], predicted_effects)
        lift_data = data['lift_data']
        
        numpyro.factor(
            "lift_likelihood",
            dist.Normal(effect_output, self.prior_scale).log_prob(lift_data)
        )
        return effect_output

    @property
    def input_feature_column_names(self) -> List[str]:
        return self._input_feature_column_names
