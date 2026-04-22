# Import torch for saving and loading model parameters.
import torch
# Import os for creating destination directories safely.
import os
# Import pickle to persist sklearn preprocessing objects.
import pickle
# Import json to save/load lightweight metadata files.
import json

# Save only the model parameters (state_dict) to a file.
def save_model(model, path):
    # Ensure destination folder exists before writing model file.
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Write model weights to disk at the given path.
    torch.save(model.state_dict(), path)

# Load model parameters from file into an existing model instance.
def load_model(model, path):
    # Read saved weights from disk and apply them to the model.
    model.load_state_dict(torch.load(path, map_location="cpu"))
    # Return the model so caller can chain or reassign if desired.
    return model


# Save fitted preprocessing pipeline so training and inference use same transforms.
def save_preprocessor(preprocessor, path):
    # Ensure destination folder exists before writing pipeline file.
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Serialize fitted preprocessor object to disk.
    with open(path, "wb") as f:
        pickle.dump(preprocessor, f)


# Load preprocessing pipeline from disk.
def load_preprocessor(path):
    # Deserialize preprocessor object from file.
    with open(path, "rb") as f:
        return pickle.load(f)


# Save target-label metadata for consistent decoding at inference time.
def save_label_metadata(metadata, path):
    # Ensure destination folder exists before writing metadata file.
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Write metadata dictionary as pretty JSON.
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


# Load target-label metadata from JSON file.
def load_label_metadata(path):
    # Read metadata dictionary from disk.
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)