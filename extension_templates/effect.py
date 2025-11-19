"""Extension template for creating a new effect."""

from typing import Any, Dict

import jax.numpy as jnp
import pandas as pd

from prophetverse.effects.base import BaseEffect
from prophetverse.utils.frame_to_array import series_to_tensor_or_array


class MyEffectName(BaseEffect):
    """Base class for effects."""
    _tags = {'supports_multivariate': False, 'skip_predict_if_no_match': 
        True, 'filter_indexes_with_forecating_horizon_at_transform': True}

    def __init__(self, param1: Any, param2: Any):
        """Initialize the effect with given parameters."""
        self.param1 = param1
        self.param2 = param2

    def _fit(self, y: pd.DataFrame, X: pd.DataFrame, scale: float=1.0):
        """Store the scale parameter for later use."""
        self.scale_ = scale

    def _transform(self, X: pd.DataFrame, fh: pd.Index) -> Any:
        """Convert input DataFrame to tensor/array format."""
        return series_to_tensor_or_array(X)

    def predict(self, data: Dict, predicted_effects: Dict[str, jnp.ndarray]
        ) -> jnp.ndarray:
        """Return zero effect (neutral) by default."""
        if isinstance(data, dict):
            # If data is a dictionary, use the first value to determine shape
            first_value = next(iter(data.values()))
            return jnp.zeros_like(first_value)
        else:
            # Otherwise create zeros array matching input shape
            return jnp.zeros_like(data)
