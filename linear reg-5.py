from sklearn.linear_model import LinearRegression

# Input data
X = [[1], [2], [3], [4], [5]]

# Output data (2 times table)
y = [2, 4, 6, 8, 10]

# Create model
model = LinearRegression()

# Train model
model.fit(X, y)

# Find slope and intercept
m = model.coef_[0]
c = model.intercept_

print("Slope:", m)
print("Intercept:", c)

# Predict 2 x 10
prediction = model.predict([[10]])

print("Predicted Answer:", prediction[0])