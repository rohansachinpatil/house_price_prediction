# House Price Prediction - End-to-End ML Project

🚀 **Live Demo:** [https://house-price-prediction-1xox.onrender.com](https://house-price-prediction-1xox.onrender.com)

This is a comprehensive, end-to-end Machine Learning project demonstrating how to build a predictive model for house prices. We use the famous Ames Housing dataset (similar to the Kaggle "House Prices" competition).

## Project Structure

- `train_pipeline.py` - The core ML script containing data loading, preprocessing, model training, and evaluation.
- `app.py` - A FastAPI web application that serves the trained machine learning model.
- `requirements.txt` - Required python packages.
- `templates/` - Contains our frontend UI forms.
- `models/` - Directory where our trained models are saved.
- `outputs/` - Contains Exploratory Data Analysis (EDA) visualizations generated during training.

## How It Works (Step-by-Step)

### 1. Data Collection
We pull the dataset automatically from OpenML (`fetch_openml`) using Scikit-Learn. The dataset contains 80 variables reflecting various aspects of residential homes. For learning purposes and performance, we subset this down to crucial numerical features (like `GrLivArea`, `YearBuilt`) and categorical features (like `Neighborhood`, `HouseStyle`).

### 2. Exploratory Data Analysis (EDA)
EDA helps us understand the data before feeding it to our models. The script automatically plots:
- A correlation heatmap to see how numerical features correlate with `SalePrice`.
- A scatter plot showing `Above Grade Living Area` versus `Sale Price`.
Plots are saved in the `outputs/` directory.

### 3. Data Preprocessing
Machine learning models need clean, numerical input. We build a Scikit-Learn `ColumnTransformer` with two pipelines:
- **Numerical Pipeline:** Imputes any missing values with the median, then applies `StandardScaler` to ensure all features are on the same magnitude (essential for distance-based or gradient descent models, though trees are robust to it, standardizing is a best practice).
- **Categorical Pipeline:** Fills missing metadata with 'missing' and converts the text categories into binary columns using `OneHotEncoder`.

### 4. Model Training & Evaluation
We split the data locally: 80% for training and 20% for testing.
- **Baseline Model:** We train a simple `LinearRegression` model first.
- **Advanced Model:** We train a robust `RandomForestRegressor`. We also use **Hyperparameter Tuning** via `GridSearchCV` to optimize the Random Forest (e.g., number of trees, tree depth) to prevent overfitting.
- **Metrics:** We measure performance using Mean Squared Error (MSE) and R-squared (R²), saving actual versus predicted graphs to `outputs/`.

### 5. Deployment
The winner (our Tuned Random Forest) is serialized to disk (`models/house_price_model.joblib`). The `app.py` script boots up a FastAPI backend that dynamically loads this model and predicts house prices via a responsive frontend layout built with Bootstrap.

## Setup Instructions

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the Model:**
   Execute the pipeline to perform EDA, train the selected models, and export the `.joblib` file:
   ```bash
   python train_pipeline.py
   ```

3. **Start the Web Application:**
   Run the FastAPI application via Uvicorn:
   ```bash
   uvicorn app:app --reload
   ```

4. Open your browser and navigate to `http://127.0.0.1:8000` to interact with your new prediction system!
