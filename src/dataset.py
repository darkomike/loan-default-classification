# Import PyTorch to create tensors used by the model.
import torch
# Import Dataset base class so we can build a custom PyTorch dataset.
from torch.utils.data import Dataset
# Import pandas to read and manipulate tabular CSV data.
import pandas as pd
# Import numpy for robust numeric conversions.
import numpy as np

# Import reusable preprocessing pipeline for mixed-type tabular data.
from src.preprocess import GenericTabularPreprocessor


# Encode target labels consistently across train/validation/inference flows.
class TargetLabelEncoder:
    # Initialize with empty mapping metadata.
    def __init__(self):
        # Map from original label value to numeric id.
        self.label_to_id = {}
        # Reverse map from numeric id to original label value.
        self.id_to_label = {}
        # Track whether fit has already been called.
        self.is_fitted = False

    # Fit label mappings from a target series.
    def fit(self, y_series: pd.Series):
        # Drop missing values before determining unique classes.
        clean = y_series.dropna()
        # Collect sorted unique labels as strings for stable persistence.
        unique_labels = sorted(clean.astype(str).unique().tolist())
        # Binary classifier expects exactly two target classes.
        if len(unique_labels) != 2:
            raise ValueError(
                "Binary classification requires exactly 2 target classes, "
                f"but found {len(unique_labels)} in target column."
            )

        # Build forward mapping label -> id.
        self.label_to_id = {label: idx for idx, label in enumerate(unique_labels)}
        # Build reverse mapping id -> label.
        self.id_to_label = {idx: label for label, idx in self.label_to_id.items()}
        # Mark encoder as fitted.
        self.is_fitted = True
        # Return self for fluent usage.
        return self

    # Transform raw labels to numeric ids.
    def transform(self, y_series: pd.Series) -> np.ndarray:
        # Ensure encoder was fitted before transform.
        if not self.is_fitted:
            raise ValueError("TargetLabelEncoder is not fitted. Call fit() before transform().")

        # Convert labels to strings so mapping matches persisted keys.
        y_str = y_series.astype(str)
        # Ensure there are no unseen labels at transform time.
        unseen = sorted(set(y_str.unique()) - set(self.label_to_id.keys()))
        if unseen:
            raise ValueError(f"Found unseen target labels during transform: {unseen}")
        # Map labels to ids and cast to float32 for BCE loss.
        return y_str.map(self.label_to_id).astype(np.float32).to_numpy()

    # Fit and transform in one call.
    def fit_transform(self, y_series: pd.Series) -> np.ndarray:
        # Learn label mapping.
        self.fit(y_series)
        # Return mapped ids.
        return self.transform(y_series)

    # Export metadata for persistence.
    def to_metadata(self) -> dict:
        # Return mapping dictionaries in JSON-serializable format.
        return {
            "label_to_id": self.label_to_id,
            "id_to_label": {str(k): v for k, v in self.id_to_label.items()},
        }

    # Restore encoder from saved metadata.
    @classmethod
    def from_metadata(cls, metadata: dict):
        # Create a new encoder instance.
        encoder = cls()
        # Restore label -> id mapping with integer ids.
        encoder.label_to_id = {k: int(v) for k, v in metadata["label_to_id"].items()}
        # Restore id -> label mapping with integer keys.
        encoder.id_to_label = {int(k): v for k, v in metadata["id_to_label"].items()}
        # Mark as fitted.
        encoder.is_fitted = True
        # Return reconstructed encoder.
        return encoder


# Create a dataset class that PyTorch DataLoader can iterate over.
class TabularDataset(Dataset):
    # Initialize dataset by reading file and preparing tensors.
    def __init__(
        self,
        path=None,
        dataframe=None,
        target_column=None,
        drop_columns=None,
        preprocessor=None,
        fit_preprocessor=True,
        label_encoder=None,
        fit_label_encoder=True,
    ):
        # Load data from provided DataFrame or fallback CSV path.
        if dataframe is not None:
            df = dataframe.copy()
        elif path is not None:
            df = pd.read_csv(path)
        else:
            raise ValueError("Provide either path or dataframe to TabularDataset.")

        # Select target column: use provided one, else prefer "Status", else fallback to last column.
        if target_column is not None and target_column in df.columns:
            self.target_column = target_column
        elif "Status" in df.columns:
            self.target_column = "Status"
        else:
            self.target_column = df.columns[-1]

        # Normalize optional dropped columns and keep only columns that actually exist.
        drop_columns = drop_columns or []
        safe_drop_columns = [col for col in drop_columns if col in df.columns and col != self.target_column]

        # Build feature DataFrame by dropping target and optional ignored columns.
        x_df = df.drop(columns=[self.target_column] + safe_drop_columns)
        # Extract raw target series.
        y_series = df[self.target_column]

        # Use provided preprocessor or create a generic one.
        self.preprocessor = preprocessor or GenericTabularPreprocessor()
        # Fit the preprocessor on this data when requested (training scenario).
        if fit_preprocessor:
            x_np = self.preprocessor.fit_transform(x_df)
        else:
            # Reuse a fitted preprocessor (inference/validation scenario).
            x_np = self.preprocessor.transform(x_df)

        # Use provided label encoder or create a new one.
        self.label_encoder = label_encoder or TargetLabelEncoder()
        # Fit encoder on training labels when requested.
        if fit_label_encoder:
            y_np = self.label_encoder.fit_transform(y_series)
        else:
            # Reuse fitted target mapping for validation/inference consistency.
            y_np = self.label_encoder.transform(y_series)

        # Convert preprocessed features into float32 tensor for PyTorch model input.
        self.X = torch.tensor(x_np, dtype=torch.float32)
        # Convert target labels into float32 tensor and reshape to (N, 1).
        self.y = torch.tensor(y_np, dtype=torch.float32).unsqueeze(1)
        # Expose feature count so model input size can be configured dynamically.
        self.num_features = self.X.shape[1]

    # Return total number of samples in the dataset.
    def __len__(self):
        # DataLoader uses this value to know dataset size.
        return len(self.X)

    # Return one sample (features, label) by index.
    def __getitem__(self, idx):
        # Provide a single row of X and y for training or evaluation.
        return self.X[idx], self.y[idx]