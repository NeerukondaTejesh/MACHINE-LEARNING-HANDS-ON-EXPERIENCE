# Model Selection for Regression

## Overview

Model Selection for Regression is an important step in Machine Learning that involves evaluating and comparing different regression algorithms to identify the most suitable model for a given dataset.

Different regression algorithms learn relationships between input features and target variables in different ways. Therefore, their predictive performances may vary depending on the dataset.

In this project, five different regression algorithms are implemented and evaluated using the same dataset. Their performance is compared using the **R² (R-squared) score** to understand which model provides the best predictions.

## Objective

The main objective of this project is to compare multiple regression algorithms on the same dataset and identify the model that performs best based on its predictive performance.

The five regression algorithms implemented are:

1. Support Vector Regression (SVR)
2. Random Forest Regression
3. Polynomial Regression
4. Multiple Linear Regression
5. Decision Tree Regression

All five models use the same dataset and the same training and testing split to make the comparison consistent.

## Dataset

The dataset used in this project is:

`Data.csv`

The dataset contains multiple independent features and a dependent target variable.

The independent variables and dependent variable are extracted using:

```python
dataset = pd.read_csv('Data.csv')

X = dataset.iloc[:, :-1].values
y = dataset.iloc[:, -1].values
```

- **Independent variables (X):** All columns except the last column.
- **Dependent variable (y):** The last column of the dataset.

The same dataset is used across all five regression implementations.

## Common Data Preparation

### 1. Importing the Libraries

The following libraries are used across the regression notebooks:

- NumPy
- Pandas
- Matplotlib
- Scikit-learn

### 2. Importing the Dataset

The dataset is loaded using Pandas.

The independent variables are stored in `X`, while the dependent variable is stored in `y`.

### 3. Splitting the Dataset

The dataset is divided into training and test sets using `train_test_split`.

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0
)
```

The following settings are used:

- **Training data:** 80%
- **Testing data:** 20%
- **Random state:** 0

The training set is used to train the regression models, while the test set is used to evaluate their predictions on unseen observations.

The same splitting configuration is used across all five models.

# Regression Models Implemented

## 1. Support Vector Regression (SVR)

Support Vector Regression is a supervised learning algorithm that uses Support Vector Machine principles to predict continuous numerical values.

In this project, SVR is implemented using the **RBF (Radial Basis Function) kernel**.

### Implementation

The target variable is reshaped into a two-dimensional array before applying feature scaling.

```python
y = y.reshape(len(y), 1)
```

Feature scaling is applied using `StandardScaler`.

```python
from sklearn.preprocessing import StandardScaler

sc_X = StandardScaler()
sc_y = StandardScaler()

X_train = sc_X.fit_transform(X_train)
y_train = sc_y.fit_transform(y_train)
```

An SVR model is then created and trained:

```python
from sklearn.svm import SVR

regressor = SVR(kernel='rbf')
regressor.fit(X_train, y_train)
```

### Prediction

The test features are transformed using the input scaler before prediction.

The predicted target values are converted back to their original scale using the target scaler.

```python
y_pred = sc_y.inverse_transform(
    regressor.predict(sc_X.transform(X_test)).reshape(-1, 1)
)
```

### Evaluation

The model performance is evaluated using the R² score.

```python
from sklearn.metrics import r2_score

r2_score(y_test, y_pred)
```

### Important Point

Feature scaling is particularly important for SVR because the algorithm's behavior is sensitive to the scale of the input features and target values.

The scalers are fitted using the training data and then applied to the test data.

## 2. Random Forest Regression

Random Forest Regression is an ensemble learning algorithm that combines multiple Decision Trees to predict continuous numerical values.

### Implementation

The model is imported from the `ensemble` module of Scikit-learn.

```python
from sklearn.ensemble import RandomForestRegressor

regressor = RandomForestRegressor(
    n_estimators=10,
    random_state=0
)

regressor.fit(X_train, y_train)
```

The important parameters are:

- **n_estimators = 10:** Specifies the number of Decision Trees used in the ensemble.
- **random_state = 0:** Helps make the results reproducible.

### Prediction

The trained model predicts the target values for the test dataset.

```python
y_pred = regressor.predict(X_test)
```

### Evaluation

The R² score is calculated to evaluate the model's predictive performance.

```python
r2_score(y_test, y_pred)
```

### Important Point

Random Forest Regression combines predictions from multiple Decision Trees.

Feature scaling is generally not required because the model uses decision-tree splitting rather than scale-sensitive distance calculations.

## 3. Polynomial Regression

Polynomial Regression is a supervised learning technique that transforms input features into polynomial features to model non-linear relationships.

### Implementation

Polynomial features are generated using `PolynomialFeatures`.

A polynomial degree of 4 is selected.

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

poly_reg = PolynomialFeatures(degree=4)

X_poly = poly_reg.fit_transform(X_train)
```

A Linear Regression model is trained using the transformed features.

```python
regressor = LinearRegression()
regressor.fit(X_poly, y_train)
```

### Prediction

The test features are transformed using the previously fitted polynomial transformation.

```python
y_pred = regressor.predict(poly_reg.transform(X_test))
```

### Evaluation

The R² score is calculated to evaluate the model.

```python
r2_score(y_test, y_pred)
```

### Important Point

Polynomial Regression can capture non-linear relationships by introducing polynomial combinations of the original features.

The polynomial degree controls the complexity of the transformed feature representation.

In this implementation, degree 4 is used.

## 4. Multiple Linear Regression

Multiple Linear Regression is a supervised learning algorithm that models the relationship between a dependent variable and multiple independent variables.

### Implementation

The `LinearRegression` class is imported from Scikit-learn.

```python
from sklearn.linear_model import LinearRegression

regressor = LinearRegression()
regressor.fit(X_train, y_train)
```

### Prediction

The trained model predicts the target values using the test dataset.

```python
y_pred = regressor.predict(X_test)
```

### Evaluation

The R² score is calculated to measure the model's predictive performance.

```python
r2_score(y_test, y_pred)
```

### Important Point

Multiple Linear Regression models the relationship between multiple independent variables and one dependent variable.

It provides a linear baseline against which the other regression algorithms can be compared.

## 5. Decision Tree Regression

Decision Tree Regression is a supervised learning algorithm that predicts continuous numerical values using successive decision-based splits.

### Implementation

The `DecisionTreeRegressor` class is imported from the tree module of Scikit-learn.

```python
from sklearn.tree import DecisionTreeRegressor

regressor = DecisionTreeRegressor(random_state=0)
regressor.fit(X_train, y_train)
```

### Prediction

The trained Decision Tree Regression model predicts the target values for the test dataset.

```python
y_pred = regressor.predict(X_test)
```

### Evaluation

The model's performance is evaluated using the R² score.

```python
r2_score(y_test, y_pred)
```

### Important Point

Decision Tree Regression makes predictions through successive splits of the dataset.

Feature scaling is generally not required because the model uses feature-based splitting rather than distance calculations.

# Model Performance Evaluation

## R² Score (Coefficient of Determination)

The R² score is used to measure how well a regression model explains the variation in the actual target values.

It compares the model's predictions with the actual values from the test dataset.

The R² score is calculated using:

```python
from sklearn.metrics import r2_score

r2_score(y_test, y_pred)
```

### Interpretation of R² Score

- **R² = 1:** Perfect predictions on the evaluated data.
- **R² = 0:** The model performs like a baseline that predicts the mean of the actual target values.
- **R² < 0:** The model performs worse than that mean-prediction baseline.

A higher R² score generally indicates better predictive performance on the same test dataset.

## Performance Comparison

All five regression models are evaluated using the same dataset and the same 80:20 train-test split with `random_state = 0`.

The following table is used to compare their R² scores.

| Regression Model | Important Configuration | R² Score |
|---|---|---|
| Support Vector Regression | RBF kernel, StandardScaler | To be filled |
| Random Forest Regression | 10 estimators | To be filled |
| Polynomial Regression | Degree = 4 | To be filled |
| Multiple Linear Regression | Linear model | To be filled |
| Decision Tree Regression | random_state = 0 | To be filled |

### Performance Analysis

After executing all five notebooks, their R² scores are compared to identify:

1. Which regression model achieves the highest R² score.
2. Which model provides the lowest R² score.
3. How different regression algorithms perform on the same dataset.
4. Whether a non-linear regression algorithm performs better than a linear regression algorithm for this dataset.
5. Which model is the most suitable candidate based on the evaluated results.

### Selecting the Best Regression Model

The model with the highest R² score on the common test dataset can be considered the best-performing candidate among these five implementations.

However, model selection should not rely exclusively on one R² result. Further evaluation using cross-validation and additional regression metrics can provide a more reliable assessment of model generalization.

**Note:** The final best-performing model will be identified after recording the actual R² scores from all five notebooks.

# Overall Workflow

The project follows this workflow:

```text
Import Libraries
       |
       v
Import Data.csv
       |
       v
Separate Independent and Dependent Variables
       |
       v
Split Dataset (80% Training, 20% Testing)
       |
       v
+-------------------------------+
|                               |
v                               |
Support Vector Regression       |
Random Forest Regression        |
Polynomial Regression           |
Multiple Linear Regression      |
Decision Tree Regression        |
|                               |
+-------------------------------+
       |
       v
Predict Test Set Results
       |
       v
Calculate R² Scores
       |
       v
Compare Model Performances
       |
       v
Identify the Best-Performing Candidate
```

# Files

| File | Description |
|---|---|
| `support_vector_regression.ipynb` | SVR implementation and evaluation |
| `random_forest_regression.ipynb` | Random Forest implementation and evaluation |
| `polynomial_regression.ipynb` | Polynomial Regression implementation and evaluation |
| `multiple_linear_regression.ipynb` | Multiple Linear Regression implementation and evaluation |
| `decision_tree_regression.ipynb` | Decision Tree implementation and evaluation |
| `Data.csv` | Dataset shared by all five regression models |
| `README.md` | Documentation and performance comparison |

# Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Google Colab
- Jupyter Notebook

# Learning Outcomes

Through this project, I practiced:

- Understanding the importance of model selection in Machine Learning.
- Implementing multiple regression algorithms on the same dataset.
- Splitting a dataset into training and test sets.
- Applying feature scaling for Support Vector Regression.
- Generating polynomial features using `PolynomialFeatures`.
- Training ensemble models using Random Forest Regression.
- Understanding Decision Tree Regression.
- Training Multiple Linear Regression models.
- Making predictions on unseen test observations.
- Comparing predicted values with actual values.
- Evaluating regression models using the R² score.
- Understanding how different algorithms perform on the same dataset.
- Identifying the best-performing regression model based on evaluation results.

# Conclusion

This project demonstrates the importance of evaluating and comparing different regression algorithms before selecting a model for a machine learning problem.

Five regression algorithms — Support Vector Regression, Random Forest Regression, Polynomial Regression, Multiple Linear Regression, and Decision Tree Regression — were implemented using the same dataset and training-testing split.

Their predictive performances are evaluated using the R² score, providing a common basis for comparison.

This practical implementation helps develop an understanding of how different regression algorithms behave on the same dataset and how model selection can be used to identify a suitable regression model.

The final model selection is based on the actual evaluation results rather than assuming that one algorithm is always better than the others.
