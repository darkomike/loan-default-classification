# Define a simple class used as a container for project settings.
class Config:
    # Path to the CSV file containing training features and labels.
    DATA_PATH = "data/Loan_Default.csv"
    # Number of samples processed together in one mini-batch.
    BATCH_SIZE = 32

    # Number of input features expected by the model.
    INPUT_DIM = 20
    # Number of neurons in hidden layers of the neural network.
    HIDDEN_DIM = 64
    # Number of output values; 1 is used for binary classification.
    OUTPUT_DIM = 1

    # Learning rate controlling how large each optimization step is.
    LR = 1e-3
    # Number of full passes over the training dataset.
    EPOCHS = 10
    # Preferred compute device on Mac (mps) or use cpu if needed.
    DEVICE = "mps"  # or "cpu"

    # File path where trained model weights will be saved.
    MODEL_PATH = "models/model.pt"