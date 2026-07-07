import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LinearRegression

from sklearn.metrics import mean_squared_error,r2_score

# Load Dataset
housing = fetch_california_housing()

X = pd.DataFrame(housing.data,columns=housing.feature_names)

y = housing.target

print(X.head())

# Histogram
X.hist(figsize=(12,8))
plt.show()

# Split
X_train,X_test,y_train,y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train
model = LinearRegression()

model.fit(X_train,y_train)

# Prediction
y_pred = model.predict(X_test)

print("Mean Squared Error:",mean_squared_error(y_test,y_pred))

print("R2 Score:",r2_score(y_test,y_pred))

# Predict New House
sample = X.iloc[0]

sample = scaler.transform([sample])

price = model.predict(sample)

print("Predicted House Price:",price[0])