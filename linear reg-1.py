from sklearn.linear_model import LinearRegression
X = [[1], [2], [3], [4], [5]]
y = [20, 30, 40, 50, 60]
model = LinearRegression()
model.fit(X, y)
m = model.coef_[0]
c = model.intercept_
print("Slope:", m)
print("Intercept:", c)
prediction = model.predict([[6]])
print("Predicted Marks:", prediction[0])