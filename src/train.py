# Import torch for tensor/device operations used during training.
import torch

# Train the model for one epoch and return average loss.
def train(model, dataloader, criterion, optimizer, device):
    # Set model to training mode (enables training-specific behavior like dropout if present).
    model.train()
    # Accumulate batch losses so we can compute epoch average loss.
    total_loss = 0

    # Loop over each mini-batch of features X and labels y.
    for X, y in dataloader:
        # Move both features and labels to the selected compute device.
        X, y = X.to(device), y.to(device)

        # Clear previous gradients before computing new ones.
        optimizer.zero_grad()
        # Run a forward pass to get predictions for current batch.
        outputs = model(X)
        # Compute loss by comparing predictions to true labels.
        loss = criterion(outputs, y)

        # Backpropagate to compute gradients of loss w.r.t. model parameters.
        loss.backward()
        # Update model parameters using the optimizer and computed gradients.
        optimizer.step()

        # Add numeric loss value (Python float) to running total.
        total_loss += loss.item()

    # Return mean loss across all batches in this epoch.
    return total_loss / len(dataloader)