# house_price_prediction.py
# A complete script to load California housing data, explore, train a linear regression model,
# evaluate its performance, save it to disk, and predict on new user data.

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import pickle
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ------------------------
# 1. Load the Dataset
# ------------------------
# We fetch the built-in California housing dataset from scikit-learn.
housing = fetch_california_housing()
# Feature names
print("Features:", housing.feature_names)
# Convert to DataFrame for easier analysis
df = pd.DataFrame(housing.data, columns=housing.feature_names)
# Add target (house prices) as a new column
df['Price'] = housing.target

# ------------------------
# 2. Exploratory Data Analysis (EDA)
# ------------------------
# Quick view of the first few rows
print(df.head())
# Summary statistics
print(df.describe())
# Check for missing values
print("Missing values per column:\n", df.isnull().sum())
# Correlation matrix (for understanding relationships)
print(df.corr())
# Pairplot (scatterplots and histograms)
sns.pairplot(df)
plt.tight_layout()
plt.show()
# Boxplot of all features to inspect distributions and outliers
fig, ax = plt.subplots(figsize=(12, 8))
sns.boxplot(data=df, ax=ax)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("boxplot_all_features.png")

# ------------------------
# 3. Prepare Features and Target
# ------------------------
# Separate into X (features) and y (target)
X = df.drop(columns=['Price'])
y = df['Price']

# Split into training and test sets (70% train, 30% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=65
)

# ------------------------
# 4. Feature Scaling
# ------------------------
# Standardize features to mean=0, std=1 for linear regression
scaler = StandardScaler()
# Fit on training data, then transform
X_train_scaled = scaler.fit_transform(X_train)
# Only transform test data
X_test_scaled = scaler.transform(X_test)

# Visualize scaled distributions
fig, ax = plt.subplots(figsize=(12, 6))
sns.boxplot(data=X_train_scaled, ax=ax)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("boxplot_train_scaled.png")

# ------------------------
# 5. Model Training
# ------------------------
# Initialize and fit a Linear Regression model
model = LinearRegression()
model.fit(X_train_scaled, y_train)
# Print learned coefficients and intercept
print("Coefficients:", model.coef_)
print("Intercept:", model.intercept_)

# ------------------------
# 6. Model Evaluation
# ------------------------
# Predict on test set
y_pred = model.predict(X_test_scaled)
# Calculate and report metrics
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
adj_r2 = 1 - (1 - r2) * (len(y_test) - 1) / (len(y_test) - X_test_scaled.shape[1] - 1)

print(f"MSE: {mse:.4f}")
print(f"MAE: {mae:.4f}")
print(f"R2: {r2:.4f}")
print(f"Adjusted R2: {adj_r2:.4f}")

# Visualize residuals distribution
def plot_residuals(residuals):
    sns.displot(residuals, kind="kde")
    plt.title("Residuals Distribution")
    plt.show()

plot_residuals(y_test - y_pred)

# ------------------------
# 7. Save the Model
# ------------------------
# Serialize the trained model (and scaler) for later use
with open('model.pkl', 'wb') as f:
    pickle.dump({'model': model, 'scaler': scaler}, f)
print("Model and scaler saved to model.pkl")

# ------------------------
# 8. Prediction Functionality
# ------------------------
def load_model(path='model.pkl'):
    """Load the saved model and scaler from disk."""
    with open(path, 'rb') as f:
        data = pickle.load(f)
    return data['model'], data['scaler']


def predict_new(features: np.ndarray, model, scaler) -> np.ndarray:
    """
    Take a 2D array of raw feature values, scale them, and return predictions.
    features: shape (n_samples, n_features)
    """
    # Scale using loaded scaler
    features_scaled = scaler.transform(features)
    # Predict
    return model.predict(features_scaled)

# Example usage for prediction:
if __name__ == '__main__':
    # Load model
    loaded_model, loaded_scaler = load_model()
    # Example: predict for a single sample
    sample = np.array([[8.3252, 41.0, 6.984127, 1.023810, 322.0, 2.555556, 37.88, -122.23]])
    pred_price = predict_new(sample, loaded_model, loaded_scaler)
    print(f"Predicted house price: ${pred_price[0]*100000:.2f}")
