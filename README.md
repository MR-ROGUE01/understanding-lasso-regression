# 📉 Understanding Lasso Regression

![Python](https://img.shields.io/badge/Python-3.x-blue)
![NumPy](https://img.shields.io/badge/NumPy-Matrix%20Operations-orange)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Regularization-green)
![MLxtend](https://img.shields.io/badge/MLxtend-Bias%20Variance-red)

A complete exploration of **Lasso Regression** using:

✔️ Linear Regression Comparison  
✔️ Polynomial Regression  
✔️ Coefficient Shrinkage Analysis  
✔️ Feature Selection  
✔️ Bias-Variance Tradeoff  
✔️ Loss Function Visualization  

---

## 🧠 What is Lasso Regression?

Lasso Regression is an extension of Linear Regression that adds **L1 Regularization** to reduce overfitting and perform automatic feature selection.

### Cost Function

$$
J(\theta)=||y-X\theta||^2+\alpha\sum_{j=1}^{n}|\theta_j|
$$

Where:

```text
α = Regularization Strength
θ = Model Parameters
X = Feature Matrix
y = Target Variable
```

Unlike Ridge Regression, Lasso can shrink coefficients all the way to zero, effectively removing unimportant features.

---

## 🚀 Linear Regression vs Lasso

```python
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Lasso

lr = LinearRegression()
lasso = Lasso(alpha=1)
```

Study how increasing alpha changes the fitted regression line.

---

## ⚡ Polynomial Regression + Lasso

```python
Pipeline([
    ('poly_feats', PolynomialFeatures(degree=16)),
    ('lasso', Lasso(alpha=alpha))
])
```

Lasso helps control overfitting in high-degree polynomial models.

---

## 📊 Coefficient Shrinkage Analysis

Using the Diabetes Dataset:

```python
from sklearn.datasets import load_diabetes
```

Visualize how coefficients change as alpha increases.

```text
Alpha ↑
   ↓
Coefficients Shrink
   ↓
Some Become Zero
   ↓
Feature Selection
```

---

## 🎯 Feature Selection Property

One of the biggest advantages of Lasso:

```text
Small Alpha
      ↓
Most Features Remain

Large Alpha
      ↓
Weak Features Removed
      ↓
Sparse Model
```

---

## 📈 Bias-Variance Tradeoff

Using:

```python
from mlxtend.evaluate import bias_variance_decomp
```

Analyze:

- Expected Loss
- Bias
- Variance

for different alpha values.

Expected Trend:

```text
Alpha ↑

Bias      ↑
Variance  ↓
```

---

## 🔥 Effect of Regularization on Loss Function

```python
Loss = RSS + α|m|
```

Visualize how increasing alpha changes the optimization landscape.

---

## 📊 Visualization

Different values of α shrink coefficients differently.

```python
alpha = 0
alpha = 0.1
alpha = 1
alpha = 10
```

Result:

```text
Higher Alpha
      ↓
Smaller Coefficients
      ↓
More Feature Elimination
      ↓
Lower Variance
      ↓
Less Overfitting
```

---

## 🔍 Comparison With Linear Regression

### Linear Regression

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train,y_train)
```

### Lasso Regression

```python
from sklearn.linear_model import Lasso

model = Lasso(alpha=1)
model.fit(X_train,y_train)
```

### Key Difference

```text
Linear Regression
        ↓
Uses All Features

Lasso Regression
        ↓
Can Remove Features
        ↓
Feature Selection
```

---

## 🛠️ Tech Stack

```text
Python
NumPy
Pandas
Matplotlib
Scikit-Learn
MLxtend
Jupyter Notebook
```

---

## 🎯 Learning Outcomes

✅ Lasso Regression Mathematics

✅ L1 Regularization

✅ Feature Selection

✅ Coefficient Shrinkage

✅ Bias-Variance Tradeoff

✅ Hyperparameter Tuning

✅ Polynomial Regression Regularization

✅ Loss Function Analysis

---

## 👨‍💻 Author

Raj (MR-ROGUE01)

B.Tech CSE (AI & ML)

GitHub:
https://github.com/MR-ROGUE01
