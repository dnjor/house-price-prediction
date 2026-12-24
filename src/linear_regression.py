
class LinearRegression:

    def __init__(self):
        # Initialize model parameters
        self.weight = 0.0
        self.bias = 0.0

    def predict(self, house_features):
        # Flatten input into a 1D array
        house_features = house_features.reshape(-1)

        # Prediction formula: y_hat = (weight * x) + bias
        predicted_prices = (
            self.weight * house_features + self.bias
        )

        return predicted_prices

    def calculate_loss(self, actual_prices, predicted_prices):
        # Error formula: predicted price - actual price
        prediction_errors = predicted_prices - actual_prices

        # Squared error formula: error^2
        squared_errors = prediction_errors ** 2

        # MSE formula: sum of squared errors / number of samples
        mean_squared_error = squared_errors.mean()

        return mean_squared_error

    def calculate_gradients(self, house_features, actual_prices):
        # Ensure inputs are 1D arrays
        house_features = house_features.reshape(-1)
        actual_prices = actual_prices.reshape(-1)

        # Generate predictions: y_hat = wx + b
        predicted_prices = self.predict(house_features)

        # Error formula: y_hat - y
        prediction_errors = predicted_prices - actual_prices

        # Weight gradient: (2/n) * sum(x * (y_hat - y))
        weight_gradient = (
            2 * (house_features * prediction_errors).mean()
        )

        # Bias gradient: (2/n) * sum(y_hat - y)
        bias_gradient = 2 * prediction_errors.mean()

        return weight_gradient, bias_gradient
