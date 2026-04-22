# Import the main PyTorch package for tensors, devices, and neural network utilities.
import torch
# Import pandas to read CSV before splitting data.
import pandas as pd
# Import DataLoader to iterate through the dataset in mini-batches.
from torch.utils.data import DataLoader
# Import helper to split data into train and validation sets.
from sklearn.model_selection import train_test_split

# Import the configuration class that stores all hyperparameters and file paths.
from src.config import Config
# Import our custom dataset class that reads CSV data and returns tensors.
from src.dataset import TabularDataset, TargetLabelEncoder
# Import generic preprocessing pipeline for mixed tabular data.
from src.preprocess import GenericTabularPreprocessor
# Import the neural network architecture used for loan default prediction.
from src.model import SimpleNN
# Import the training function that performs one full epoch of learning.
from src.train import train
# Import the evaluation function that computes prediction accuracy.
from src.evaluate import evaluate
# Import utility function that saves trained model weights to disk.
from src.utils import save_model, save_preprocessor, save_label_metadata

# Define the main workflow function for the whole training pipeline.
def main():
    # Create a config object so we can access all settings from one place.
    cfg = Config()

    # Choose the device from config when available; otherwise fall back to CPU.
    device = torch.device(cfg.DEVICE if torch.cuda.is_available() else "cpu")

    # Load the raw CSV once so we can split before fitting preprocessors.
    df = pd.read_csv(cfg.DATA_PATH)
    # Use requested target column if present, otherwise fallback to the last column.
    target_column = cfg.TARGET_COLUMN if cfg.TARGET_COLUMN in df.columns else df.columns[-1]
    # Build optional stratification vector to preserve class ratio across split.
    stratify_values = df[target_column] if cfg.STRATIFY_SPLIT else None
    # Split raw data into train and validation partitions.
    train_df, val_df = train_test_split(
        df,
        test_size=cfg.VAL_SIZE,
        random_state=cfg.RANDOM_STATE,
        shuffle=True,
        stratify=stratify_values,
    )

    # Build a reusable preprocessor that handles numeric/categorical/missing values.
    preprocessor = GenericTabularPreprocessor()
    # Build reusable target encoder so label mapping is identical for train/validation.
    label_encoder = TargetLabelEncoder()

    # Build train dataset and fit both preprocessor and target encoder on train split only.
    train_dataset = TabularDataset(
        dataframe=train_df,
        target_column=cfg.TARGET_COLUMN,
        drop_columns=cfg.DROP_COLUMNS,
        preprocessor=preprocessor,
        fit_preprocessor=True,
        label_encoder=label_encoder,
        fit_label_encoder=True,
    )

    # Build validation dataset using fitted preprocessor and fitted label mapping.
    val_dataset = TabularDataset(
        dataframe=val_df,
        target_column=cfg.TARGET_COLUMN,
        drop_columns=cfg.DROP_COLUMNS,
        preprocessor=preprocessor,
        fit_preprocessor=False,
        label_encoder=label_encoder,
        fit_label_encoder=False,
    )
    # DataLoader for shuffled train batches.
    train_dataloader = DataLoader(train_dataset, batch_size=cfg.BATCH_SIZE, shuffle=True, num_workers=0)
    # DataLoader for deterministic validation batches.
    val_dataloader = DataLoader(val_dataset, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=0)

    # Create model with dynamic input size based on processed feature count.
    model = SimpleNN(train_dataset.num_features, cfg.HIDDEN_DIM, cfg.OUTPUT_DIM).to(device)

    # Use Binary Cross Entropy loss because this is a binary classification problem.
    criterion = torch.nn.BCELoss()
    # Use Adam optimizer to update model parameters with the configured learning rate.
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.LR, weight_decay = cfg.WEIGHT_DECAY)

    # Repeat training and evaluation for the configured number of epochs.
    for epoch in range(cfg.EPOCHS):
        # Train for one epoch and get average training loss.
        loss = train(model, train_dataloader, criterion, optimizer, device)
        # Evaluate model performance on the validation split.
        val_acc = evaluate(model, val_dataloader, device)

        # Print epoch metrics so we can monitor train loss and validation generalization.
        print(f"Epoch {epoch+1}: TrainLoss={loss:.4f}, ValAcc={val_acc:.4f}")

    # Save learned model weights to the configured model path.
    save_model(model, cfg.MODEL_PATH)
    # Save fitted preprocessor so future inference can use identical feature transforms.
    save_preprocessor(preprocessor, cfg.PREPROCESSOR_PATH)
    # Save label mapping metadata so inference can decode predicted ids back to labels.
    save_label_metadata(label_encoder.to_metadata(), cfg.LABEL_METADATA_PATH)


# Run main() only when this file is executed directly, not when imported.
if __name__ == "__main__":
    # Start the full training script.
    main()