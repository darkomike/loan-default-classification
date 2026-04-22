# Define a simple class used as a container for project settings.
class Config:
    # Path to the CSV file containing training features and labels.
    DATA_PATH = "data/Loan_Default.csv"
    # Number of samples processed together in one mini-batch.
    BATCH_SIZE = 32

    # Number of neurons in hidden layers of the neural network.
    HIDDEN_DIM = 64
    # Number of output values; 1 is used for binary classification.
    OUTPUT_DIM = 1

    # Name of target label column to predict from the CSV.
    TARGET_COLUMN = "Status"
    # Optional columns to drop from features (for example row IDs).
    DROP_COLUMNS = ["ID"]

    # Fraction of samples held out for validation.
    VAL_SIZE = 0.2
    # Random seed to make split reproducible.
    RANDOM_STATE = 42
    # Use stratified split so class balance is preserved in train/validation.
    STRATIFY_SPLIT = True

    # Learning rate controlling how large each optimization step is.
    LR = 1e-3
    # Number of full passes over the training dataset.
    EPOCHS = 10
    # Preferred compute device on Mac (mps) or use cpu if needed.
    DEVICE = "mps"  # or "cpu"

    # File path where trained model weights will be saved.
    MODEL_PATH = "models/model.pt"
    # File path where fitted preprocessing pipeline will be saved.
    PREPROCESSOR_PATH = "models/preprocessor.pkl"
    # File path where target label mapping metadata will be saved.
    LABEL_METADATA_PATH = "models/label_metadata.json"

    # Input CSV path for inference mode.
    INFERENCE_DATA_PATH = "data/Loan_Default.csv"
    # Output CSV path where predictions will be written.
    PREDICTIONS_PATH = "models/predictions.csv"

    # Weight decay (L2 regularization) factor to prevent overfitting by penalizing large weights.
    WEIGHT_DECAY = 1e-5