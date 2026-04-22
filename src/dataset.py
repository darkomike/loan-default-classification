# Import PyTorch to create tensors used by the model.
import torch
# Import Dataset base class so we can build a custom PyTorch dataset.
from torch.utils.data import Dataset
# Import pandas to read and manipulate tabular CSV data.
import pandas as pd

# Create a dataset class that PyTorch DataLoader can iterate over.
class TabularDataset(Dataset):
    # Initialize dataset by reading file and preparing tensors.
    def __init__(self, path):
        # Load the CSV file into a pandas DataFrame.
        df = pd.read_csv(path)

        # Convert all columns except the last one into float32 feature tensor X.
        self.X = torch.tensor(df.iloc[:, :-1].values, dtype=torch.float32)
        # Convert the last column into float32 label tensor y and make it shape (N, 1).
        self.y = torch.tensor(df.iloc[:, -1].values, dtype=torch.float32).unsqueeze(1)

    # Return total number of samples in the dataset.
    def __len__(self):
        # DataLoader uses this value to know dataset size.
        return len(self.X)

    # Return one sample (features, label) by index.
    def __getitem__(self, idx):
        # Provide a single row of X and y for training or evaluation.
        return self.X[idx], self.y[idx]