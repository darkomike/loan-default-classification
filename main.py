# Import the main PyTorch package for tensors, devices, and neural network utilities.
import torch
# Import DataLoader to iterate through the dataset in mini-batches.
from torch.utils.data import DataLoader

# Import the configuration class that stores all hyperparameters and file paths.
from src.config import Config
# Import our custom dataset class that reads CSV data and returns tensors.
from src.dataset import TabularDataset
# Import the neural network architecture used for loan default prediction.
from src.model import SimpleNN
# Import the training function that performs one full epoch of learning.
from src.train import train
# Import the evaluation function that computes prediction accuracy.
from src.evaluate import evaluate
# Import utility function that saves trained model weights to disk.
from src.utils import save_model

# Define the main workflow function for the whole training pipeline.
def main():
    # Create a config object so we can access all settings from one place.
    cfg = Config()

    # Choose the device from config when available; otherwise fall back to CPU.
    device = torch.device(cfg.DEVICE if torch.cuda.is_available() else "cpu")

    # Build the dataset object from the CSV path in the config.
    dataset = TabularDataset(cfg.DATA_PATH)
    # Wrap the dataset in a DataLoader to load shuffled mini-batches during training.
    dataloader = DataLoader(dataset, batch_size=cfg.BATCH_SIZE, shuffle=True)

    # Create the neural network with input/hidden/output sizes and move it to selected device.
    model = SimpleNN(cfg.INPUT_DIM, cfg.HIDDEN_DIM, cfg.OUTPUT_DIM).to(device)

    # Use Binary Cross Entropy loss because this is a binary classification problem.
    criterion = torch.nn.BCELoss()
    # Use Adam optimizer to update model parameters with the configured learning rate.
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.LR)

    # Repeat training and evaluation for the configured number of epochs.
    for epoch in range(cfg.EPOCHS):
        # Train for one epoch and get average training loss.
        loss = train(model, dataloader, criterion, optimizer, device)
        # Evaluate model performance on the data loader and get accuracy.
        acc = evaluate(model, dataloader, device)

        # Print epoch number, loss, and accuracy so we can monitor learning progress.
        print(f"Epoch {epoch+1}: Loss={loss:.4f}, Acc={acc:.4f}")

    # Save learned model weights to the configured model path.
    save_model(model, cfg.MODEL_PATH)


# Run main() only when this file is executed directly, not when imported.
if __name__ == "__main__":
    # Start the full training script.
    main()