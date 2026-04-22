# Loan Default Prediction

A small PyTorch project for binary classification on the loan default dataset. The model learns from a mixed tabular dataset that contains both numeric and categorical columns, so the project includes a generic preprocessing pipeline that handles missing values, scaling, and one-hot encoding automatically.

## Dataset

Source: [Kaggle Loan Default Dataset](https://www.kaggle.com/datasets/yasserh/loan-default-dataset/data)

The repository expects the CSV to be available at `data/Loan_Default.csv`.

## What This Project Does

- Trains a simple feed-forward neural network for loan default prediction
- Splits the dataset into train and validation sets before fitting preprocessing
- Handles mixed data types with a reusable preprocessing pipeline
- Saves the trained model, fitted preprocessor, and target-label metadata
- Runs inference and exports predictions to a CSV file

## Project Structure

- `main.py` - training entrypoint
- `infer.py` - inference entrypoint
- `src/config.py` - project settings and file paths
- `src/dataset.py` - dataset wrapper and target-label encoder
- `src/preprocess.py` - generic preprocessing pipeline
- `src/model.py` - neural network definition
- `src/train.py` - one-epoch training loop
- `src/evaluate.py` - accuracy evaluation helper
- `src/utils.py` - save/load helpers for model and preprocessing artifacts
- `data/Loan_Default.csv` - input dataset
- `models/` - saved model artifacts and predictions

## Requirements

Install the Python dependencies with:

```bash
pip install -r requirements.txt
```

Required packages:

- `torch`
- `pandas`
- `numpy`
- `scikit-learn`

## Training

Run training with:

```bash
python3 main.py
```

This will:

- load the CSV dataset
- split into train and validation sets
- fit preprocessing only on the training split
- train the neural network
- save artifacts into `models/`

Saved artifacts:

- `models/model.pt`
- `models/preprocessor.pkl`
- `models/label_metadata.json`

## Inference

Run inference with:

```bash
python3 infer.py
```

This will:

- load the saved model
- load the fitted preprocessing pipeline
- load the saved label metadata
- generate predictions for the configured input CSV
- write results to `models/predictions.csv`

## Notes

- The target column is `Status`.
- The `ID` column is dropped from features.
- The preprocessing pipeline is generic and can handle new categorical values at inference time.
- Validation accuracy is reported during training using a true holdout split.

## Example Output

The predictions file includes:

- `predicted_probability`
- `predicted_class_id`
- `predicted_label`
- `actual_label` when the target column is present in the input CSV

## Quick Start

```bash
python3 main.py
python3 infer.py
```
