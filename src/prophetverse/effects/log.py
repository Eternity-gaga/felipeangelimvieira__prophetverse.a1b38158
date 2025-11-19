"""Definition of Log Effect class."""

from typing import Dict, Optional

import jax.numpy as jnp
import numpyro
from numpyro import distributions as dist
from numpyro.distributions import Distribution

from prophetverse.effects.base import (
    EFFECT_APPLICATION_TYPE,
    BaseAdditiveOrMultiplicativeEffect,
)

__all__ = ["LogEffect"]


class LogEffect(BaseAdditiveOrMultiplicativeEffect):
    """Represents a log effect as effect = scale * log(rate * data + 1).

    Parameters
    ----------
    scale_prior : Optional[Distribution], optional
        The prior distribution for the scale parameter., by default Gamma
    rate_prior : Optional[Distribution], optional
        The prior distribution for the rate parameter., by default Gamma
    effect_mode : effects_application, optional
        Either "additive" or "multiplicative", by default "multiplicative"
    """

    def __init__(self, effect_mode: EFFECT_APPLICATION_TYPE=
        'multiplicative', scale_prior: Optional[Distribution]=None,
        rate_prior: Optional[Distribution]=None):
        """Initialize the LogEffect with given parameters and priors."""
        if scale_prior is None:
            scale_prior = dist.Gamma(1, 1)
        if rate_prior is None:
            rate_prior = dist.Gamma(1, 1)
            
        super().__init__(effect_mode=effect_mode)
        self.scale_prior = scale_prior
        self.rate_prior = rate_prior

    def _predict(self, data: jnp.ndarray, predicted_effects: Optional[Dict[
        str, jnp.ndarray]]=None) -> jnp.ndarray:
        """Apply and return the effect values.

        Parameters
        ----------
        data : Any
            Data obtained from the transformed method.

        predicted_effects : Dict[str, jnp.ndarray], optional
            A dictionary containing the predicted effects, by default None.

        Returns
        -------
        jnp.ndarray
            An array with shape (T,1) for univariate timeseries, or (N, T, 1) for
            multivariate timeseries, where T is the number of timepoints and N is the
            number of series.
        """
        if predicted_effects is None:
            predicted_effects = {}
            
        scale = predicted_effects.get('scale', 1.0)
        rate = predicted_effects.get('rate', 1.0)
        
        effect = scale * jnp.log(rate * data + 1)
        return effect
