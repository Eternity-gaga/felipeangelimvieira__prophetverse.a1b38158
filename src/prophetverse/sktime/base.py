"""Base classes for sktime forecasters in prophetverse."""

import itertools
import warnings
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from sktime.base import _HeterogenousMetaEstimator
from sktime.forecasting.base import BaseForecaster, ForecastingHorizon

from prophetverse.effects.base import BaseEffect
from prophetverse.effects.linear import LinearEffect
from prophetverse.effects.trend import (
    FlatTrend,
    PiecewiseLinearTrend,
    PiecewiseLogisticTrend,
)
from prophetverse.engine import (
    BaseInferenceEngine,
    MAPInferenceEngine,
    MCMCInferenceEngine,
)
from prophetverse.engine.optimizer import (
    CosineScheduleAdamOptimizer,
    _LegacyNumpyroOptimizer,
)
from prophetverse.utils import get_multiindex_loc
from prophetverse.utils.deprecation import deprecation_warning


class BaseBayesianForecaster(BaseForecaster):
    _tags = {'capability:pred_int': True, 'capability:pred_int:insample': 
        True, 'enforce_index_type': [pd.Period, pd.DatetimeIndex]}

    def __init__(
        self,
        rng_key: jax.typing.ArrayLike = None,
        inference_method: str = "map",
        mcmc_samples: int = 2000,
        mcmc_warmup: int = 200,
        mcmc_chains: int = 4,
        optimizer_steps: int = 100000,
        optimizer_name: str = "Adam",
        optimizer_kwargs: Optional[dict] = None,
        scale=None,
        inference_engine: Optional[BaseInferenceEngine] = None,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.rng_key = rng_key if rng_key is not None else jax.random.PRNGKey(0)
        self.inference_method = inference_method
        self.mcmc_samples = mcmc_samples
        self.mcmc_warmup = mcmc_warmup
        self.mcmc_chains = mcmc_chains
        self.optimizer_steps = optimizer_steps
        self.optimizer_name = optimizer_name
        self.optimizer_kwargs = optimizer_kwargs or {}
        self.scale = scale
        self.inference_engine = inference_engine
        self._scale = None
        self._posterior_samples = None
        self._mcmc = None
        self._optim_result = None

    def _get_inference_engine(self):
        if self.inference_engine is not None:
            return self.inference_engine

        if self.inference_method == "mcmc":
            return MCMCInferenceEngine(
                num_samples=self.mcmc_samples,
                num_warmup=self.mcmc_warmup,
                num_chains=self.mcmc_chains,
                rng_key=self.rng_key,
            )
        elif self.inference_method == "map":
            return MAPInferenceEngine(
                optimizer=self._optimizer(),
                num_steps=self.optimizer_steps,
                rng_key=self.rng_key,
            )
        else:
            raise ValueError(
                f"Invalid inference method: {self.inference_method}. "
                "Must be either 'mcmc' or 'map'"
            )

    @property
    def _likelihood_is_discrete(self):
        return False

    def _optimizer(self) -> numpyro.optim._NumPyroOptim:
        if self.optimizer_name == "optax":
            return CosineScheduleAdamOptimizer(**self.optimizer_kwargs)
        else:
            optimizer_cls = getattr(numpyro.optim, self.optimizer_name)
            return _LegacyNumpyroOptimizer(optimizer_cls(**self.optimizer_kwargs))

    def _get_fit_data(self, y: pd.DataFrame, X: pd.DataFrame, fh: ForecastingHorizon) -> Dict[str, Any]:
        raise NotImplementedError

    def _get_predict_data(self, X: pd.DataFrame, fh: ForecastingHorizon):
        raise NotImplementedError

    def model(self, *args, **kwargs):
        raise NotImplementedError

    def _fit(self, y, X, fh):
        self._set_y_scales(y)
        y_scaled = self._scale_y(y)
        
        data = self._get_fit_data(y_scaled, X, fh)
        inference_engine = self._get_inference_engine()
        
        if isinstance(inference_engine, MCMCInferenceEngine):
            self._mcmc = inference_engine.run(self.model, **data)
            self._posterior_samples = self._mcmc.get_samples()
        else:
            self._optim_result = inference_engine.run(self.model, **data)
            self._posterior_samples = self._optim_result.params
            
        return self

    def _predict(self, fh, X):
        predictive_samples = self.predict_samples(fh, X)
        return predictive_samples.mean(axis=0)

    def predict_all_sites(self, fh: ForecastingHorizon, X: pd.DataFrame = None):
        samples = self.predict_all_sites_samples(fh, X)
        return samples.mean(axis=0)

    def predict_components(self, fh: ForecastingHorizon, X: pd.DataFrame = None):
        samples = self.predict_component_samples(fh, X)
        return samples.mean(axis=0)

    def _postprocess_output(self, y: pd.DataFrame) -> pd.DataFrame:
        return y

    def _get_predictive_samples_dict(self, fh: ForecastingHorizon, X: Optional[pd.DataFrame] = None) -> dict[str, jnp.ndarray]:
        raise NotImplementedError

    def predict_all_sites_samples(self, fh, X=None):
        samples_dict = self._get_predictive_samples_dict(fh, X)
        return self._postprocess_output(pd.DataFrame(samples_dict))

    def predict_component_samples(self, fh, X=None):
        raise NotImplementedError

    def predict_samples(self, fh: ForecastingHorizon, X: Optional[pd.DataFrame] = None):
        samples_dict = self._get_predictive_samples_dict(fh, X)
        return self._postprocess_output(pd.DataFrame(samples_dict))

    def _set_y_scales(self, y: pd.DataFrame):
        if self.scale is not None:
            self._scale = self.scale
            return

        if isinstance(y.index, pd.MultiIndex):
            levels = list(y.index.names[:-1])
            if len(levels) == 0:
                self._scale = y.abs().max().max()
            else:
                self._scale = y.groupby(level=levels).apply(lambda x: x.abs().max().max())
        else:
            self._scale = y.abs().max().max()

    def _scale_y(self, y: pd.DataFrame) -> pd.DataFrame:
        if self._likelihood_is_discrete or self._scale is None:
            return y
        return y / self._scale

    def _inv_scale_y(self, y: pd.DataFrame) -> pd.DataFrame:
        if self._likelihood_is_discrete or self._scale is None:
            return y
        return y * self._scale

    def _predict_quantiles(self, fh: ForecastingHorizon, X: Optional[pd.DataFrame], alpha: Union[float, List[float]]):
        samples = self.predict_samples(fh, X)
        if isinstance(alpha, float):
            alpha = [alpha]
            
        quantiles = samples.quantile(alpha, axis=0)
        return quantiles

    def periodindex_to_multiindex(self, periodindex: pd.PeriodIndex) -> pd.MultiIndex:
        return pd.MultiIndex.from_tuples(
            [(p.year, p.month, p.day, p.hour, p.minute, p.second) for p in periodindex],
            names=["year", "month", "day", "hour", "minute", "second"],
        )

    def _filter_series_tuples(self, levels: List[Tuple]) -> List[Tuple]:
        return levels

    def fh_to_index(self, fh: ForecastingHorizon, y: pd.DataFrame = None):
        if y is None:
            y = self._y
        return fh.to_absolute(self.cutoff).to_pandas()

    @property
    def var_names(self):
        if self._posterior_samples is None:
            return []
        return list(self._posterior_samples.keys())

    def plot_trace(self, *, figsize=(15, 25), compact=True, var_names=None, **kwargs):
        if self._mcmc is None:
            raise ValueError("No MCMC samples available. Call fit() first.")
        
        import arviz as az
        return az.plot_trace(
            self._mcmc,
            figsize=figsize,
            compact=compact,
            var_names=var_names,
            **kwargs,
        )

    @property
    def site_names(self) -> list[Any]:
        return self.var_names

    def _vectorize_predict_method(self, methodname: str, X: pd.DataFrame, fh: ForecastingHorizon):
        if not isinstance(X.index, pd.MultiIndex):
            return getattr(self, methodname)(fh, X)
            
        levels = list(X.index.names[:-1])
        unique_levels = X.index.droplevel(-1).unique()
        
        results = []
        for level in unique_levels:
            idx = get_multiindex_loc(X.index, level)
            X_subset = X.loc[idx]
            result = getattr(self, methodname)(fh, X_subset)
            results.append(result)
            
        return pd.concat(results)


class BaseProphetForecaster(_HeterogenousMetaEstimator, BaseBayesianForecaster):
    """Base class for Bayesian estimators with Effects objects.

    Parameters
    ----------
    trend : Union[str, BaseEffect], optional
        One of "linear" (default), "linear1" or "logistic". Type of trend to use.
        Can also be a custom effect object.

    changepoint_interval : int, optional, default=25
        Number of potential changepoints to sample in the history.

    changepoint_range : float or int, optional, default=0.8
        Proportion of the history in which trend changepoints will be estimated.

        * if float, must be between 0 and 1.
          The range will be that proportion of the training history.

        * if int, can be positive or negative.
          Absolute value must be less than number of training points.
          The range will be that number of points.
          A negative int indicates number of points
          counting from the end of the history, a positive int from the beginning.

    changepoint_prior_scale : float, optional, default=0.001
        Regularization parameter controlling the flexibility
        of the automatic changepoint selection.

    offset_prior_scale : float, optional, default=0.1
        Scale parameter for the prior distribution of the offset.
        The offset is the constant term in the piecewise trend equation.

    capacity_prior_scale : float, optional, default=0.2
        Scale parameter for the prior distribution of the capacity.

    capacity_prior_loc : float, optional, default=1.1
        Location parameter for the prior distribution of the capacity.

    exogenous_effects : List[Tuple[str, BaseEffect, str]]
        List of exogenous effects to apply to the data. Each item of the list
        is a tuple with the name of the effect, the effect object, and the regex
        pattern to match the columns of the dataframe.

    default_effect : Optional[BaseEffect]
        Default effect to apply to the columns that do not match any regex pattern.
        If None, a LinearEffect is used.
    """

    _steps_attr = "_exogenous_effects"
    _steps_fitted_attr = "exogenous_effects_"

    def __init__(
        self,
        trend: Union[BaseEffect, str] = "linear",
        changepoint_interval: int = 25,
        changepoint_range: Union[float, int] = 0.8,
        changepoint_prior_scale: float = 0.001,
        offset_prior_scale: float = 0.1,
        capacity_prior_scale=0.2,
        capacity_prior_loc=1.1,
        exogenous_effects: Optional[List[BaseEffect]] = None,
        default_effect: Optional[BaseEffect] = None,
        rng_key: jax.typing.ArrayLike = None,
        inference_method: str = "map",
        mcmc_samples: int = 2000,
        mcmc_warmup: int = 200,
        mcmc_chains: int = 4,
        optimizer_steps: int = 100_000,
        optimizer_name: str = "Adam",
        optimizer_kwargs: Optional[dict] = None,
        inference_engine: Optional[BaseInferenceEngine] = None,
        scale=None,
    ):

        # Trend related hyperparams
        self.trend = trend
        self.changepoint_interval = changepoint_interval
        self.changepoint_range = changepoint_range
        self.changepoint_prior_scale = changepoint_prior_scale
        self.offset_prior_scale = offset_prior_scale
        self.capacity_prior_scale = capacity_prior_scale
        self.capacity_prior_loc = capacity_prior_loc

        # Exogenous variables related hyperparams
        self.exogenous_effects = exogenous_effects
        self.default_effect = default_effect
        super().__init__(
            rng_key=rng_key,
            inference_method=inference_method,
            mcmc_samples=mcmc_samples,
            mcmc_warmup=mcmc_warmup,
            mcmc_chains=mcmc_chains,
            optimizer_steps=optimizer_steps,
            optimizer_name=optimizer_name,
            optimizer_kwargs=optimizer_kwargs,
            scale=scale,
            inference_engine=inference_engine,
        )

    @property
    def _trend(self):
        """Return trend.

        This property is for compatibility with _HeterogenousMetaEstimator.
        """
        return self._get_trend_model()

    @property
    def _exogenous_effects(self):
        """Return exogenous effects.

        This property is for compatibility with _HeterogenousMetaEstimator.
        """
        if self.exogenous_effects is None:
            return []
        return [(name, effect) for name, effect, _ in self.exogenous_effects]

    @_exogenous_effects.setter
    def _exogenous_effects(self, value):
        """Set exogenous effects.

        This property is for compatibility with _HeterogenousMetaEstimator.
        """
        # Ensure that user is passing list of (name, effect) or
        # (name, effect, regex) tuples
        assert len(value[0]) in [2, 3], "Invalid value for exogenous_effects"
        len_values = np.all([len(x) == len(value[0]) for x in value])
        assert len_values, "All tuples must have the same length"

        self.exogenous_effects = [
            (name, effect, regex)
            for ((name, effect), (_, _, regex)) in zip(value, self.exogenous_effects)
        ]

    def _fit_effects(
        self, X: Union[None, pd.DataFrame], y: Optional[pd.DataFrame] = None
    ):
        """
        Set custom effects for the features.

        Parameters
        ----------
        feature_names : pd.Index
            List of feature names (obtained with X.columns)
        """
        fitted_effects_list_: List[Tuple[str, BaseEffect, List[str]]] = []
        columns_with_effects: set[str] = set()
        exogenous_effects: Union[List[Tuple[str, BaseEffect, str]], List] = (
            self.exogenous_effects or []
        )

        for effect_name, effect, regex in exogenous_effects:

            if X is not None:
                columns = self._match_columns(X.columns, regex)
                X_columns = X[columns]
            else:
                X_columns = None

            effect = effect.clone()

            effect.fit(  # type: ignore[attr-defined]
                X=X_columns, y=y, scale=self._scale
            )

            if columns_with_effects.intersection(columns):
                msg = "Columns {} are already set".format(
                    columns_with_effects.intersection(columns)
                )

                warnings.warn(msg, UserWarning, stacklevel=2)

            if not len(columns):
                msg = f"No columns match the regex {regex}"
                warnings.warn(msg, UserWarning, stacklevel=2)

            columns_with_effects = columns_with_effects.union(columns)
            fitted_effects_list_.append((effect_name, effect, columns))

        if X is not None:

            features_without_effects: List[str] = X.columns.difference(
                columns_with_effects
            ).tolist()

            if len(features_without_effects) > 0:
                X_columns = X[features_without_effects]

                if self.default_effect is None:
                    default_effect = LinearEffect(
                        prior=dist.Normal(0, 1),
                        effect_mode="additive",
                    )
                else:
                    default_effect = self.default_effect

                default_effect = default_effect.clone()
                default_effect.fit(
                    X=X[features_without_effects],
                    y=y,
                    scale=self._scale,  # type: ignore[attr-defined]
                )
                fitted_effects_list_.append(
                    (
                        "exogenous_variables_effect",
                        default_effect,
                        features_without_effects,
                    )
                )

        self.exogenous_effects_ = fitted_effects_list_

    def _transform_effects(self, X: pd.DataFrame, fh: pd.Index) -> OrderedDict:
        """
        Get exogenous data array.

        Parameters
        ----------
        X : pd.DataFrame
            Input data.
        fh : pd.Index
            Forecasting horizon as an index.

        Returns
        -------
        dict
            Dictionary of exogenous data arrays.
        """
        out = OrderedDict()
        for effect_name, effect, columns in self.exogenous_effects_:
            # If no columns are found, skip
            if effect.should_skip_predict:
                continue

            data: Dict[str, jnp.ndarray] = effect.transform(X[columns], fh=fh)
            out[effect_name] = data

        return out

    @property
    def non_skipped_exogenous_effect(self) -> dict[str, BaseEffect]:
        """
        Return exogenous effect dictionary.

        Returns
        -------
        dict
            Dictionary of exogenous effects.
        """
        return {
            effect_name: effect
            for effect_name, effect, _ in self.exogenous_effects_
            if not effect.should_skip_predict
        }

    def _get_trend_model(self):
        """
        Return the trend model based on the specified trend parameter.

        Returns
        -------
        BaseEffect
            The trend model based on the specified trend parameter.

        Raises
        ------
        ValueError
            If the trend parameter is not one of 'linear', 'logistic', 'flat'
            or a BaseEffect instance.
        """
        if isinstance(self.trend, str):
            deprecation_warning(
                "trend (str)",
                "0.5.0",
                "Pass a BaseEffect instance instead.",
            )
        # Changepoints and trend
        if self.trend == "linear":
            return PiecewiseLinearTrend(
                changepoint_interval=self.changepoint_interval,
                changepoint_range=self.changepoint_range,
                changepoint_prior_scale=self.changepoint_prior_scale,
                offset_prior_scale=self.offset_prior_scale,
            )

        elif self.trend == "linear_raw":
            return PiecewiseLinearTrend(
                changepoint_interval=self.changepoint_interval,
                changepoint_range=self.changepoint_range,
                changepoint_prior_scale=self.changepoint_prior_scale,
                offset_prior_scale=self.offset_prior_scale,
                remove_seasonality_before_suggesting_initial_vals=False,
            )

        elif self.trend == "logistic":
            return PiecewiseLogisticTrend(
                changepoint_interval=self.changepoint_interval,
                changepoint_range=self.changepoint_range,
                changepoint_prior_scale=self.changepoint_prior_scale,
                offset_prior_scale=self.offset_prior_scale,
                capacity_prior=dist.TransformedDistribution(
                    dist.HalfNormal(self.capacity_prior_scale),
                    dist.transforms.AffineTransform(
                        loc=self.capacity_prior_loc, scale=1
                    ),
                ),
            )
        elif self.trend == "flat":
            return FlatTrend(changepoint_prior_scale=self.changepoint_prior_scale)

        elif isinstance(self.trend, BaseEffect):
            return self.trend

        raise ValueError(
            "trend must be either 'linear', 'logistic' or a BaseEffect instance."
        )

    def _validate_hyperparams(self):
        """Validate the hyperparameters."""
        if self.changepoint_interval <= 0:
            raise ValueError("changepoint_interval must be greater than 0.")
        if self.changepoint_prior_scale <= 0:
            raise ValueError("changepoint_prior_scale must be greater than 0.")
        if self.capacity_prior_scale <= 0:
            raise ValueError("capacity_prior_scale must be greater than 0.")
        if self.capacity_prior_loc <= 0:
            raise ValueError("capacity_prior_loc must be greater than 0.")
        if self.offset_prior_scale <= 0:
            raise ValueError("offset_prior_scale must be greater than 0.")
        if self.trend not in [
            "linear",
            "linear_raw",
            "logistic",
            "flat",
        ] and not isinstance(self.trend, BaseEffect):
            raise ValueError('trend must be either "linear" or "logistic".')

    def _match_columns(
        self, columns: Union[pd.Index, List[str]], regex: Union[str, None]
    ) -> pd.Index:
        """Match the columns of the DataFrame with the regex pattern.

        Parameters
        ----------
        columns : pd.Index
            Columns of the dataframe.

        Returns
        -------
        pd.Index
            The columns that match the regex pattern.

        Raises
        ------
        ValueError
            Indicates the abscence of required regex pattern.
        """
        if isinstance(columns, List):
            columns = pd.Index(columns)

        if regex is None:
            return []

        columns = columns.astype(str)
        return columns[columns.str.match(regex)]

    def __rshift__(self, other):
        """Right shift operator.

        This method allows to chain effects and inference engines using the right shift

        Paremeters
        ----------
        other : BaseEffect, tuple, list or BaseInferenceEngine
            The object to chain with the current object.

        Returns
        -------
        BaseProphetForecaster
            A new instance of the class with the specified effect or inference engine.

        Raises
        ------
        ValueError
            If the type of the object is not valid.
        """
        exogenous_effects = (
            [] if self.exogenous_effects is None else self.exogenous_effects
        )
        if isinstance(other, BaseEffect):
            new_obj = self.clone()
            return new_obj.set_params(trend=other)
        if isinstance(other, tuple):

            assert len(other) == 3
            assert isinstance(other[1], BaseEffect)

            new_obj = self.clone()
            return new_obj.set_params(exogenous_effects=[*exogenous_effects, other])

        if isinstance(other, list):
            new_obj = self.clone()
            return new_obj.set_params(exogenous_effects=[*exogenous_effects, *other])

        if isinstance(other, BaseInferenceEngine):
            new_obj = self.clone()
            return new_obj.set_params(inference_engine=other)

        raise ValueError("Invalid type for right shift operator")
