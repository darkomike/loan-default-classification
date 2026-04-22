# Import PyTorch neural network building blocks as nn.
import torch.nn as nn

# Define a simple feed-forward neural network for binary classification.
class SimpleNN(nn.Module):
    # Build the model with configurable input, hidden, and output sizes.
    def __init__(self, input_dim, hidden_dim, output_dim):
        # Initialize the parent nn.Module class.
        super().__init__()

        # Create a stack of layers executed in order.
        self.net = nn.Sequential(
            # First fully connected layer maps input features to hidden neurons.
            nn.Linear(input_dim, hidden_dim),
            # ReLU introduces non-linearity so the model can learn complex patterns.
            nn.ReLU(),
            # Second hidden linear layer for deeper representation learning.
            nn.Linear(hidden_dim, hidden_dim),
            # Another ReLU activation after second hidden layer.
            nn.ReLU(),
            # Final linear layer maps hidden representation to output dimension.
            nn.Linear(hidden_dim, output_dim),
            # Sigmoid converts output to probability between 0 and 1.
            nn.Sigmoid()
        )

    # Define how input data flows through the network.
    def forward(self, x):
        # Pass input tensor through the sequential layer stack and return prediction.
        return self.net(x)