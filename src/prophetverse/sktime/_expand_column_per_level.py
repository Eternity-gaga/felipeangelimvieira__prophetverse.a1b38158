import re
from typing import Optional

import numpy as np
import pandas as pd
from sktime.transformations.base import BaseTransformer


class ExpandColumnPerLevel(BaseTransformer):
    """
    Expand columns based on a regular expression pattern per level of a multi-level idx.

    If there are M columns matching the pattern and N distinct multi-level indexes, then
    the transformer will create M * N new columns, setting the value to zero to each of
    M * (N-1) columns for a given index j if the current index i /= j.

    Parameters
    ----------
    columns_regex : list
        A list of regular expression patterns to match the columns to be expanded.

    Attributes
    ----------
    matched_columns_ : set
        A set of columns that match the regular expression patterns.
    new_columns_ : dict
        A dictionary mapping the new column names to the original column names.

    Methods
    -------
    fit(X, y=None)
        Fit the transformer to the input data.
    transform(X, y=None)
        Transform the input data by expanding the columns.
    """

    def __init__(self, columns_regex: list[str]):
        self.columns_regex = columns_regex
        self.matched_columns_ = set()
        self.new_columns_ = {}
        self.identifiers_ = set()

    def fit(self, X: pd.DataFrame, y: Optional[pd.DataFrame]=None):
        # Find all columns that match any of the regex patterns
        matched = set()
        for pattern in self.columns_regex:
            matched.update([col for col in X.columns if re.fullmatch(pattern, col)])
        
        self.matched_columns_ = matched
        
        # Get all unique identifiers from the multi-index
        if isinstance(X.index, pd.MultiIndex):
            self.identifiers_ = set(X.index)
        else:
            self.identifiers_ = {tuple([idx]) for idx in X.index}
            
        return self

    @classmethod
    def get_col_name(cls, column: str, identifier: tuple) -> str:
        # Create new column name by combining original name and identifier
        identifier_str = "_".join(str(i) for i in identifier)
        return f"{column}_for_{identifier_str}"

    def transform(self, X: pd.DataFrame, y: Optional[pd.DataFrame]=None):
        if not self.matched_columns_:
            return X.copy()
            
        # Create a copy of the dataframe to avoid modifying the original
        X_transformed = X.copy()
        
        # Get identifiers if not already set (in case transform is called without fit)
        if not hasattr(self, 'identifiers_') or not self.identifiers_:
            if isinstance(X.index, pd.MultiIndex):
                self.identifiers_ = set(X.index)
            else:
                self.identifiers_ = {tuple([idx]) for idx in X.index}
        
        # For each matched column and each identifier, create new columns
        for column in self.matched_columns_:
            for identifier in self.identifiers_:
                new_col = self.get_col_name(column, identifier)
                self.new_columns_[new_col] = column
                
                # Initialize new column with zeros
                X_transformed[new_col] = 0
                
                # Set values for rows with matching identifier
                mask = X.index == identifier if len(identifier) == 1 else \
                       (X.index.get_level_values(i) == identifier[i] for i in range(len(identifier)))
                if len(identifier) > 1:
                    mask = np.all(mask, axis=0)
                X_transformed.loc[mask, new_col] = X.loc[mask, column]
        
        return X_transformed
