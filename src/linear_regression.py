# Purpose: Implement Multiple Linear Regression from scratch.
# Define prediction, loss, gradients, and parameter updates.
# Train the model using Gradient Descent.

import numpy as np


class LinearRegression:

    def __init__(self):
        # Initialize weights and bias
        self.weights = None
        self.bias = 0.0

    def predict(self, house_features):
        # Convert input into a NumPy array
        house_features = np.asarray(house_features)

        # Ensure input has two dimensions
        if house_features.ndim == 1:
            house_features = house_features.reshape(1, -1)

        # Prediction formula: y_hat = X @ weights + bias
        predicted_prices = (
            house_features @ self.weights + self.bias
        )

        return predicted_prices

    def calculate_loss(self, actual_prices, predicted_prices):
        # Error formula: predicted price - actual price
        prediction_errors = predicted_prices - actual_prices

        # Squared error
        squared_errors = prediction_errors ** 2

        # Mean Squared Error
        mean_squared_error = squared_errors.mean()

        return mean_squared_error

    def calculate_gradients(self, house_features, actual_prices):
        # Ensure inputs are NumPy arrays
        house_features = np.asarray(house_features)
        actual_prices = np.asarray(actual_prices).reshape(-1)

        # Generate predictions
        predicted_prices = self.predict(house_features)

        # Calculate prediction errors
        prediction_errors = predicted_prices - actual_prices

        # Calculate gradient for every weight
        weight_gradients = (
            2 / len(actual_prices)
        ) * (house_features.T @ prediction_errors)

        # Calculate gradient for the shared bias
        bias_gradient = 2 * prediction_errors.mean()

        return weight_gradients, bias_gradient

    def update_parameters(
        self, weight_gradients, bias_gradient, learning_rate
    ):

        # Update all weights
        self.weights -= learning_rate * weight_gradients

        # Update shared bias
        self.bias -= learning_rate * bias_gradient

    def fit(self, house_features, actual_prices, learning_rate, epochs):

        # Convert inputs into NumPy arrays
        house_features = np.asarray(house_features)
        actual_prices = np.asarray(actual_prices).reshape(-1)

        # Initialize one weight for each feature
        if self.weights is None:
            self.weights = np.zeros(house_features.shape[1])

        # Store loss after each epoch
        loss_history = []

        for epoch in range(epochs):

            # Calculate gradients for all weights and bias
            weight_gradients, bias_gradient = self.calculate_gradients(
                house_features, actual_prices
            )

            # Update model parameters
            self.update_parameters(
                weight_gradients,
                bias_gradient,
                learning_rate
            )

            # Generate updated predictions
            predicted_prices = self.predict(house_features)

            # Calculate updated loss
            loss = self.calculate_loss(
                actual_prices, predicted_prices
            )

            # Record loss
            loss_history.append(loss)

        return loss_history
