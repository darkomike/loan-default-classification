# Import numpy for efficient numeric array operations.
import numpy as np
# Import pandas for tabular DataFrame handling.
import pandas as pd
# Import ColumnTransformer to apply different transforms per column type.
from sklearn.compose import ColumnTransformer
# Import imputer to fill missing values robustly.
from sklearn.impute import SimpleImputer
# Import pipeline to chain preprocessing steps cleanly.
from sklearn.pipeline import Pipeline
# Import one-hot encoder and scaler for feature engineering.
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Define a reusable preprocessor for mixed numeric + categorical tabular data.
class GenericTabularPreprocessor:
    # Initialize with no fitted transformer yet.
    def __init__(self):
        # Placeholder that will store the sklearn ColumnTransformer after fit.
        self.transformer = None

    # Build the preprocessing graph dynamically from DataFrame dtypes.
    def _build_transformer(self, x_df: pd.DataFrame) -> ColumnTransformer:
        # Select numeric columns (int/float/bool-like) for numeric preprocessing.
        numeric_columns = x_df.select_dtypes(include=["number", "bool"]).columns.tolist()
        # Treat all remaining columns as categorical/text columns.
        categorical_columns = [col for col in x_df.columns if col not in numeric_columns]

        # Numeric pipeline: impute missing values, then standardize scale.
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

        # Categorical pipeline: impute missing values, then one-hot encode safely.
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=True),
                ),
            ]
        )

        # Combine both pipelines and keep sparse output when beneficial.
        return ColumnTransformer(
            transformers=[
                ("num", numeric_pipeline, numeric_columns),
                ("cat", categorical_pipeline, categorical_columns),
            ],
            remainder="drop",
            sparse_threshold=0.3,
        )

    # Fit preprocessing rules from training features.
    def fit(self, x_df: pd.DataFrame):
        # Build transformer using the current column types.
        self.transformer = self._build_transformer(x_df)
        # Learn imputation statistics, scaling params, and category vocabularies.
        self.transformer.fit(x_df)
        # Return self to support fluent usage.
        return self

    # Apply fitted preprocessing to any compatible feature DataFrame.
    def transform(self, x_df: pd.DataFrame) -> np.ndarray:
        # Ensure the transformer is fitted before transforming data.
        if self.transformer is None:
            raise ValueError("Preprocessor is not fitted. Call fit() before transform().")

        # Transform raw features into model-ready numeric matrix.
        x_processed = self.transformer.transform(x_df)
        # Convert sparse matrix to dense only when required for tensor creation.
        if hasattr(x_processed, "toarray"):
            x_processed = x_processed.toarray()
        # Return float32 for PyTorch memory/performance efficiency.
        return x_processed.astype(np.float32)

    # Fit and transform in one step for convenience on training data.
    def fit_transform(self, x_df: pd.DataFrame) -> np.ndarray:
        # Learn preprocessing rules and transform the same dataset.
        self.fit(x_df)
        # Return processed feature matrix.
        return self.transform(x_df)
