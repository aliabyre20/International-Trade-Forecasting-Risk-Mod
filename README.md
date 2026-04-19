# International-Trade-Forecasting-Risk-Mod
# =====================================================
# International Trade Forecasting & Risk Modeling
# Enhanced Machine Learning Pipeline
# =====================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    accuracy_score,
    classification_report,
    confusion_matrix
)

import joblib

# =====================================================
# 1. Generate Synthetic Trade Dataset
# =====================================================

def generate_data(n_samples=300):

    np.random.seed(42)

    imports_data = np.random.randint(1000, 6000, n_samples)

    gdp_data = imports_data * 11 + np.random.randint(-8000, 8000, n_samples)

    exports_data = imports_data * 0.82 + np.random.randint(-400, 400, n_samples)

    risk_data = [
        "High" if (i - e) > 900 else "Low"
        for i, e in zip(imports_data, exports_data)
    ]

    df = pd.DataFrame({
        "imports": imports_data,
        "gdp": gdp_data,
        "exports": exports_data,
        "risk_score": risk_data
    })

    return df


# =====================================================
# 2. Regression Model (Export Forecasting)
# =====================================================

def train_regression_model(df):

    X = df[["imports", "gdp"]]
    y = df["exports"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mse = mean_squared_error(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print("\n=== Regression Results ===")
    print(f"MSE : {mse:.2f}")
    print(f"MAE : {mae:.2f}")
    print(f"R2 Score : {r2:.2f}")

    plot_regression_results(y_test, predictions)

    return model


# =====================================================
# Regression Visualization
# =====================================================

def plot_regression_results(y_test, predictions):

    plt.figure(figsize=(8, 5))

    plt.scatter(y_test, predictions, alpha=0.7)

    min_val = min(y_test.min(), predictions.min())
    max_val = max(y_test.max(), predictions.max())

    plt.plot(
        [min_val, max_val],
        [min_val, max_val],
        linestyle="--"
    )

    plt.xlabel("Actual Exports")
    plt.ylabel("Predicted Exports")
    plt.title("Trade Forecasting: Actual vs Predicted")

    plt.show()


# =====================================================
# 3. Classification Model (Risk Assessment)
# =====================================================

def train_classification_model(df):

    X = df[["exports", "imports", "gdp"]]
    y = df["risk_score"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("\n=== Classification Results ===")
    print(f"Accuracy : {accuracy * 100:.2f}%")

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    plot_feature_importance(model, X.columns)

    return model


# =====================================================
# Feature Importance Visualization
# =====================================================

def plot_feature_importance(model, feature_names):

    importance = model.feature_importances_

    plt.figure(figsize=(8, 5))

    plt.bar(feature_names, importance)

    plt.title("Feature Importance (Risk Model)")
    plt.xlabel("Features")
    plt.ylabel("Importance")

    plt.show()


# =====================================================
# 4. Predict New Country Risk
# =====================================================

def predict_new_country(model):

    new_data = pd.DataFrame({
        "exports": [2600],
        "imports": [2900],
        "gdp": [32000]
    })

    prediction = model.predict(new_data)

    print("\n=== New Country Prediction ===")
    print(new_data)

    print(f"\nPredicted Risk Level: {prediction[0]}")


# =====================================================
# 5. Save Models
# =====================================================

def save_models(reg_model, clf_model):

    joblib.dump(reg_model, "export_regression_model.pkl")
    joblib.dump(clf_model, "risk_classification_model.pkl")

    print("\nModels saved successfully.")


# =====================================================
# Main Execution Pipeline
# =====================================================

def main():

    print("Generating dataset...")

    df = generate_data()

    print("\nDataset Preview:")
    print(df.head())

    reg_model = train_regression_model(df)

    clf_model = train_classification_model(df)

    predict_new_country(clf_model)

    save_models(reg_model, clf_model)


if __name__ == "__main__":
    main()
