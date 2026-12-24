# Purpose: Train the Linear Regression model.
# Load training data and apply feature scaling.
# Call the model's fit() method to learn its parameters.

import numpy as np

from src.split_data import load_and_split_data
from src.linear_regression import LinearRegression


def train_model():

    # Load training and testing datasets
    training_features, testing_features, training_prices, testing_prices = (
        load_and_split_data()
    )

    # Calculate scaling values from training data
    features_mean = training_features.mean()
    features_std = training_features.std()

    prices_mean = training_prices.mean()
    prices_std = training_prices.std()

    # Standardize training data
    scaled_training_features = (
        training_features - features_mean
    ) / features_std

    scaled_training_prices = (
        training_prices - prices_mean
    ) / prices_std

    # Initialize model
    model = LinearRegression()

    # Training configuration
    learning_rate = 0.01
    epochs = 1000

    # Train model
    loss_history = model.fit(
        scaled_training_features,
        scaled_training_prices,
        learning_rate,
        epochs
    )

    # Return model and scaling information
    return (
        model,
        features_mean,
        features_std,
        prices_mean,
        prices_std,
        loss_history,
        testing_features,
        testing_prices
    )


if __name__ == "__main__":

    results = train_model()

    model = results[0]
    loss_history = results[5]

    print("Training completed!")
    print("Initial loss:", loss_history[0])
    print("Final loss:", loss_history[-1])
    print("Learned weight:", model.weight)
    print("Learned bias:", model.bias)
