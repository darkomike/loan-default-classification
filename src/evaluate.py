# Import torch for inference helper context managers and tensor operations.
import torch

# Evaluate the model and return classification accuracy.
def evaluate(model, dataloader, device):
    # Set model to evaluation mode (disables training-specific behavior like dropout if present).
    model.eval()
    # Count how many predictions are correct.
    correct = 0
    # Count total number of evaluated samples.
    total = 0

    # Disable gradient computation to speed up inference and reduce memory usage.
    with torch.no_grad():
        # Loop through mini-batches from the data loader.
        for X, y in dataloader:
            # Move features and labels to the same device as the model.
            X, y = X.to(device), y.to(device)
            # Get predicted probabilities from the model.
            outputs = model(X)

            # Convert probabilities to binary class predictions using threshold 0.5.
            preds = (outputs > 0.5).float()
            # Add number of correct predictions in this batch.
            correct += (preds == y).sum().item()
            # Add number of samples in this batch.
            total += y.size(0)

    # Return accuracy as correct predictions divided by total samples.
    return correct / total