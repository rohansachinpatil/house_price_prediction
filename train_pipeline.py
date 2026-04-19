import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib

# Create necessary directories
os.makedirs('outputs', exist_ok=True)
os.makedirs('models', exist_ok=True)

def load_data():
    """Loads the Ames House Prices dataset."""
    print("Loading dataset from OpenML...")
    housing = fetch_openml(name="house_prices", version=1, as_frame=True, parser="auto")
    df = housing.frame
    
    # Selecting a subset of features for demonstration to keep the web app and visualizations manageable
    features = [
        'GrLivArea', 'TotalBsmtSF', 'GarageArea', 'YearBuilt', 
        'OverallQual', 'LotFrontage',  # Numerical
        'Neighborhood', 'HouseStyle', 'ExterQual' # Categorical
    ]
    target = 'SalePrice'
    
    # Reduce dataset to our feature subset
    X = df[features]
    y = df[target]
    
    return X, y

def perform_eda(X, y):
    """Generates and saves exploratory data analysis plots."""
    print("Performing Exploratory Data Analysis...")
    df_plot = X.copy()
    df_plot['SalePrice'] = y
    
    # 1. Correlation Heatmap (Numerical features only)
    plt.figure(figsize=(10, 8))
    numeric_features = df_plot.select_dtypes(include=['int64', 'float64']).columns
    correlation_matrix = df_plot[numeric_features].corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Feature Correlation Heatmap')
    plt.tight_layout()
    plt.savefig('outputs/correlation_heatmap.png')
    plt.close()
    
    # 2. Feature vs Price (GrLivArea vs SalePrice)
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x='GrLivArea', y='SalePrice', data=df_plot, alpha=0.6)
    plt.title('Above Grade Living Area vs Sale Price')
    plt.xlabel('Above Grade Living Area (sq ft)')
    plt.ylabel('Sale Price ($)')
    plt.tight_layout()
    plt.savefig('outputs/feature_vs_price.png')
    plt.close()
    
    print("EDA plots saved in 'outputs/' directory.")

def build_preprocessing_pipeline():
    """Builds the Scikit-Learn data preprocessing pipeline."""
    # Define feature types
    numeric_features = ['GrLivArea', 'TotalBsmtSF', 'GarageArea', 'YearBuilt', 'OverallQual', 'LotFrontage']
    categorical_features = ['Neighborhood', 'HouseStyle', 'ExterQual']
    
    # Preprocessing for numerical data: 
    # Impute missing values with the median and scale features
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # Preprocessing for categorical data:
    # Impute missing values with 'missing' and apply one-hot encoding
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    # Combine preprocessing steps
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])
    
    return preprocessor

def evaluate_model(model_name, y_true, y_pred):
    """Calculates and prints model evaluation metrics."""
    mse = mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"--- {model_name} Performance ---")
    print(f"Mean Squared Error: {mse:,.2f}")
    print(f"R² Score: {r2:.4f}\n")
    return mse, r2

def main():
    # 1. Load Data
    X, y = load_data()
    
    # 2. Exploratory Data Analysis
    perform_eda(X, y)
    
    # 3. Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 4. Data Preprocessing Setup
    preprocessor = build_preprocessing_pipeline()
    
    # ==========================================
    # 5. Model 1: Linear Regression (Baseline)
    # ==========================================
    print("Training Linear Regression model...")
    lr_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', LinearRegression())
    ])
    lr_pipeline.fit(X_train, y_train)
    lr_preds = lr_pipeline.predict(X_test)
    evaluate_model("Linear Regression", y_test, lr_preds)
    
    # Save Actual vs Predicted for Linear Regression
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, lr_preds, alpha=0.5)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel("Actual Sale Price")
    plt.ylabel("Predicted Sale Price")
    plt.title("Actual vs Predicted - Linear Regression")
    plt.tight_layout()
    plt.savefig('outputs/actual_vs_predicted_lr.png')
    plt.close()

    # ==========================================
    # 6. Model 2: Random Forest (Advanced)
    # ==========================================
    print("Training Random Forest model (this might take a few moments)...")
    rf_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', RandomForestRegressor(random_state=42))
    ])
    
    # 7. Hyperparameter Tuning using GridSearchCV
    param_grid = {
        'model__n_estimators': [50, 100],
        'model__max_depth': [None, 10, 20]
    }
    
    # Use 3-fold cross validation; n_jobs=1 avoids multiprocessing issues on Windows
    grid_search = GridSearchCV(rf_pipeline, param_grid, cv=3, scoring='neg_mean_squared_error', n_jobs=1)
    grid_search.fit(X_train, y_train)
    
    print(f"Best Configuration: {grid_search.best_params_}")
    
    best_rf_model = grid_search.best_estimator_
    rf_preds = best_rf_model.predict(X_test)
    evaluate_model("Random Forest (Tuned)", y_test, rf_preds)
    
    # Save Actual vs Predicted for Random Forest
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, rf_preds, alpha=0.5, color='green')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel("Actual Sale Price")
    plt.ylabel("Predicted Sale Price")
    plt.title("Actual vs Predicted - Random Forest")
    plt.tight_layout()
    plt.savefig('outputs/actual_vs_predicted_rf.png')
    plt.close()
    
    # ==========================================
    # 8. Save the best model
    # ==========================================
    print("Saving the best model to disk...")
    # Usually RF performs better on this dataset
    joblib.dump(best_rf_model, 'models/house_price_model.joblib')
    print("Model saved to 'models/house_price_model.joblib'.")
    print("Pipeline complete!")

    # 9. Example Prediction
    print("\n--- Example Prediction ---")
    sample_house = X_test.iloc[0:1] # Take one row
    actual_price = y_test.iloc[0]
    predicted_price = best_rf_model.predict(sample_house)[0]
    print(f"House Features:\n{sample_house.to_dict(orient='records')[0]}")
    print(f"\nPredicted Price: ${predicted_price:,.2f}")
    print(f"Actual Price: ${actual_price:,.2f}")

if __name__ == "__main__":
    main()
