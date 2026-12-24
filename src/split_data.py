# Purpose: Divide the prepared dataset.
# Separate input features (X) from target prices (y).
# Create training (80%) and testing (20%) datasets.

import numpy as np
import pandas as pd


def load_and_split_data():

    # Load processed house dataset
    house_data = pd.read_csv("data/processed/house_prices_100.csv")

    # Separate input features (X) and target prices (y)
    house_features = house_data[["sqft_living"]].values
    house_prices = house_data["price"].values

    # Randomize row positions (reproducible split)
    np.random.seed(42)
    shuffled_indices = np.random.permutation(len(house_data))

    # Calculate training set size (80%)
    training_set_size = int(len(house_data) * 0.8)

    # Divide indices into training and testing
    training_indices = shuffled_indices[:training_set_size]
    testing_indices = shuffled_indices[training_set_size:]

    # Create training and testing datasets
    training_features = house_features[training_indices]
    testing_features = house_features[testing_indices]

    training_prices = house_prices[training_indices]
    testing_prices = house_prices[testing_indices]

    # Return all four datasets
    return (
        training_features,
        testing_features,
        training_prices,
        testing_prices
    )


if __name__ == "__main__":

    # Load and split dataset
    training_features, testing_features, training_prices, testing_prices = load_and_split_data()

    # Display dataset dimensions
    print("Training features:", training_features.shape)
    print("Testing features:", testing_features.shape)
    print("Training prices:", training_prices.shape)
    print("Testing prices:", testing_prices.shape)
