# Import torch for saving and loading model parameters.
import torch

# Save only the model parameters (state_dict) to a file.
def save_model(model, path):
    # Write model weights to disk at the given path.
    torch.save(model.state_dict(), path)

# Load model parameters from file into an existing model instance.
def load_model(model, path):
    # Read saved weights from disk and apply them to the model.
    model.load_state_dict(torch.load(path))
    # Return the model so caller can chain or reassign if desired.
    return model