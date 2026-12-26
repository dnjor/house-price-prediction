# Purpose: Evaluate the trained model.
# Generate predictions using unseen testing data.
# Calculate MAE, MSE, and RMSE to measure performance.

import numpy as np

from src.train_model import train_model


# 1. Retrieve trained model and testing data
(
    model,
    features_mean,
    features_std,
    prices_mean,
    prices_std,
    loss_history,
    testing_features,
    testing_prices
) = train_model()


# 2. Standardize testing features
# Use the training mean and standard deviation
scaled_testing_features = (
    testing_features - features_mean
) / features_std


# 3. Generate predictions
scaled_predictions = model.predict(scaled_testing_features)


# 4. Convert predictions back to actual prices
predicted_prices = (
    scaled_predictions * prices_std + prices_mean
)


# 5. Calculate evaluation metrics

# MAE: Average absolute prediction error
mae = np.abs(predicted_prices - testing_prices).mean()

# MSE: Average squared prediction error
mse = ((predicted_prices - testing_prices) ** 2).mean()

# RMSE: Square root of MSE
rmse = np.sqrt(mse)


# 6. Display evaluation results
print("\nModel Evaluation Results")

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)

print("Initial Training Loss:", loss_history[0])
print("Final Training Loss:", loss_history[-1])

print("Learned Weights:", model.weights)
print("Learned Bias:", model.bias)


# 7. Compare actual and predicted prices
print("\nActual vs Predicted Prices")

for actual, predicted in zip(testing_prices[:10], predicted_prices[:10]):

    print(
        f"Actual: ${actual:,.2f} | "
        f"Predicted: ${predicted:,.2f}"
    )

import matplotlib.pyplot as plt

plt.plot(loss_history)

plt.xlabel("Epochs")
plt.ylabel("Training Loss")
plt.title("Training Loss Over Time")

plt.grid(True)
plt.show()