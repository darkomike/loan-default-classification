# Import pandas to read inference input CSV files.
import pandas as pd
# Import numpy for vectorized thresholding and type conversion.
import numpy as np
# Import torch for tensor operations and model inference.
import torch

# Import project configuration values.
from src.config import Config
# Import model architecture definition.
from src.model import SimpleNN
# Import target encoder class for metadata-based label decoding.
from src.dataset import TargetLabelEncoder
# Import utility helpers to load artifacts and save outputs.
from src.utils import (
    load_model,
    load_preprocessor,
    load_label_metadata,
)


# Run inference on a CSV file using saved preprocessing and model artifacts.
def main():
    # Load config values.
    cfg = Config()

    # Choose compute device similarly to training.
    device = torch.device(cfg.DEVICE if torch.cuda.is_available() else "cpu")

    # Read input CSV for prediction.
    df = pd.read_csv(cfg.INFERENCE_DATA_PATH)

    # Resolve target column if present in inference file; if absent, only predict.
    target_column = cfg.TARGET_COLUMN if cfg.TARGET_COLUMN in df.columns else None
    # Resolve dropped feature columns that exist in this file.
    safe_drop_columns = [col for col in cfg.DROP_COLUMNS if col in df.columns]

    # Build feature frame by dropping target and optional ignored columns.
    if target_column is not None:
        x_df = df.drop(columns=[target_column] + safe_drop_columns)
    else:
        x_df = df.drop(columns=safe_drop_columns)

    # Load fitted preprocessor from training artifacts.
    preprocessor = load_preprocessor(cfg.PREPROCESSOR_PATH)
    # Transform raw features into model-ready numeric matrix.
    x_np = preprocessor.transform(x_df).astype(np.float32)

    # Build model with dynamic input size from transformed features.
    model = SimpleNN(x_np.shape[1], cfg.HIDDEN_DIM, cfg.OUTPUT_DIM).to(device)
    # Load trained model weights.
    model = load_model(model, cfg.MODEL_PATH)
    # Set model to evaluation mode.
    model.eval()

    # Convert numpy features to torch tensor on selected device.
    x_tensor = torch.tensor(x_np, dtype=torch.float32, device=device)

    # Disable gradients for faster inference.
    with torch.no_grad():
        # Predict default probabilities.
        probs = model(x_tensor).squeeze(1).detach().cpu().numpy()

    # Convert probabilities to binary class ids.
    pred_ids = (probs >= 0.5).astype(int)

    # Load saved label metadata and reconstruct target encoder for decoding.
    metadata = load_label_metadata(cfg.LABEL_METADATA_PATH)
    label_encoder = TargetLabelEncoder.from_metadata(metadata)

    # Decode numeric class ids into original label strings.
    pred_labels = [label_encoder.id_to_label[int(idx)] for idx in pred_ids]

    # Prepare output DataFrame with probabilities and decoded labels.
    output_df = pd.DataFrame(
        {
            "predicted_probability": probs,
            "predicted_class_id": pred_ids,
            "predicted_label": pred_labels,
        }
    )

    # If true target exists in inference input, include it for quick comparison.
    if target_column is not None:
        output_df["actual_label"] = df[target_column].astype(str).values

    # Save predictions to configured CSV path.
    output_df.to_csv(cfg.PREDICTIONS_PATH, index=False)

    # Print a concise completion message and output location.
    print(f"Saved predictions to: {cfg.PREDICTIONS_PATH}")


# Execute inference only when this file is run directly.
if __name__ == "__main__":
    # Start inference pipeline.
    main()
