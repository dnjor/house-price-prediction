
class LinearRegression:

    def __init__(self):
        self.weight = 0.0
        self.bias = 0.0

    def predict(self, house_features):
        predicted_prices = (
            self.weight * house_features + self.bias
        )

        return predicted_prices


    def calculate_loss(self, actual_prices, predicted_prices):

        prediction_errors = predicted_prices - actual_prices

        squared_errors = prediction_errors ** 2

        mean_squared_error = squared_errors.mean()

        return mean_squared_error
