# Skillcraft Internship Task 1 - House Price Prediction

## Overview
This project is part of the **Skillcraft Internship Task 1**, where the objective is to predict house prices using a machine learning model. A **Linear Regression** model is trained on housing data to estimate the `SalePrice` based on selected features.

## Dataset Description
The repository contains the following datasets:

- **train.csv**: Training dataset containing house features and the target variable `SalePrice`.
- **test.csv**: Test dataset containing house features without the target variable.

### Features Used
- `GrLivArea` – Above ground living area (in square feet)
- `BedroomAbvGr` – Number of bedrooms above ground
- `FullBath` – Number of full bathrooms
- `HalfBath` – Number of half bathrooms

### Target Variable
- `SalePrice` – Sale price of the house

## Project Files
├── main.py
├── train.csv
├── test.csv
└── README.md


## Requirements
Make sure you have **Python 3.x** installed along with the following libraries:

- pandas
- scikit-learn

Install the dependencies using:
pip install pandas scikit-learn


How the Code Works

1.Loads the training and testing datasets using pandas
2.Selects relevant features for training the model.
3.Splits the training data into training and validation sets.
4.Trains a Linear Regression model.
5.Evaluates the model using Mean Squared Error (MSE).
6.Predicts house prices for the test dataset.

Code Snippet :

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Load datasets
train_data = pd.read_csv('train.csv')
test_data = pd.read_csv('test.csv')

# Features and target
features = ['GrLivArea', 'BedroomAbvGr', 'FullBath', 'HalfBath']
target = 'SalePrice'

X = train_data[features]
y = train_data[target]

# Split data
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_val)
mse = mean_squared_error(y_val, y_pred)
print(f"Mean Squared Error: {mse}")

# Predict on test data
X_test = test_data[features]
test_predictions = model.predict(X_test)

print("First few predictions:")
print(test_predictions[:5])


How to Run the Project

1.Clone the repository:
git clone https://github.com/your-username/skillcraft-internship-task1.git

2.Navigate to the project folder:
cd skillcraft-internship-task1

3.Run the script:
python main.py


Output:
-Displays Mean Squared Error (MSE) for the validation dataset.
-Prints the first few predicted house prices from the test dataset.

Future Improvements:
-Use additional features from the dataset
-Try advanced models like Random Forest or XGBoost
-Perform feature engineering and hyperparameter tuning
