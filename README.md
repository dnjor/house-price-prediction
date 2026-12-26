# House Price Prediction — Linear Regression from Scratch

## Overview

A machine learning project that predicts house prices using Linear Regression implemented from scratch, without relying on Scikit-learn.

The main objective is to understand the mathematics and training process behind machine learning models rather than simply using existing algorithms.

## Technologies

- Python
- NumPy — mathematical operations and arrays.
- Pandas — data loading and processing.
- Matplotlib — data and training loss visualization.

## Dataset

The project uses the King County house sales dataset.

We selected 100 records and divided them into:

- Training data: 80 houses.
- Testing data: 20 houses.

### Input Features

| Feature | Description |
|---|---|
| `sqft_living` | Living area |
| `bedrooms` | Number of bedrooms |
| `bathrooms` | Number of bathrooms |

**Target:** House price.

## Mathematics

### 1. Prediction

Initially, the model used Simple Linear Regression:

`ŷ = wx + b`

It was later extended to Multiple Linear Regression:

`ŷ = w₁x₁ + w₂x₂ + w₃x₃ + b`

Each feature has its own weight, while the model shares one bias.

### 2. Loss Function

Mean Squared Error (MSE):

`L = (1/n) × Σ(ŷ − y)²`

Measures the difference between predicted and actual prices.

### 3. Gradient Calculation

`dw = (2/n) × Xᵀ @ (ŷ − y)`

`db = 2 × mean(ŷ − y)`

Gradients measure how sensitive the loss is to changes in each parameter.

### 4. Gradient Descent

`w = w − learning_rate × dw`

`b = b − learning_rate × db`

Updates the parameters in the direction that aims to reduce the loss.

### 5. Standardization

`z = (x − mean) / standard_deviation`

Scaling helps numerical stability during training. For multiple features, each feature should be standardized independently using training statistics.

## Training Process

1. Initialize weights and bias.
2. Generate predictions.
3. Calculate prediction errors and gradients.
4. Update weights and bias.
5. Record the training loss.
6. Repeat for the specified number of epochs.
7. Evaluate using unseen testing data.

The learned parameters are retained in memory during execution.

## Project Structure

| File | Responsibility |
|---|---|
| `utils.py` | CSV operations and data validation |
| `inspect_data.py` | Inspect the raw dataset |
| `prepare_data.py` | Clean and prepare selected records |
| `analyze_data.py` | Explore and analyze the dataset |
| `split_data.py` | Create training and testing datasets |
| `linear_regression.py` | Implement the mathematical model |
| `train_model.py` | Scale data and train the model |
| `evaluate_model.py` | Evaluate predictions and visualize training loss |

## Experimental Results

| Model | Epochs | MAE | RMSE |
|---|---:|---:|---:|
| Simple Linear Regression | 1,000 | $127,135 | $155,121 |
| Simple Linear Regression | 200 | $126,249 | $154,058 |
| Multiple Linear Regression | 1,000 | $127,093 | $155,080 |
| Multiple Linear Regression | 200 | $128,267 | $154,022 |

These experiments demonstrate that increasing epochs or adding features does not necessarily improve prediction accuracy.

## Getting Started

Install dependencies:

```bash
pip install -r requirements.txt
```

Prepare the dataset:

```bash
python -m src.prepare_data
```

Train the model:

```bash
python -m src.train_model
```

Evaluate the model:

```bash
python -m src.evaluate_model
```

## Key Concepts Learned

- Simple and Multiple Linear Regression.
- Weights and bias.
- Loss functions and gradients.
- Gradient Descent.
- Matrix multiplication.
- Feature scaling.
- Epochs and convergence.
- Generalization and model evaluation.

## Future Improvements

- Increase the dataset size.
- Investigate additional features.
- Verify independent feature standardization.
- Introduce a separate validation dataset.
- Save and load trained model parameters.

## Project Objective

Build a strong mathematical and practical foundation in machine learning before progressing to more advanced neural network architectures.