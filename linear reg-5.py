from sklearn.linear_model import LinearRegression
X = [[1], [2], [3], [4], [5]]
y = [2, 4, 6, 8, 10]
model = LinearRegression()
model.fit(X, y)
m = model.coef_[0]
c = model.intercept_
print("Slope:", m)
print("Intercept:", c)
prediction = model.predict([[10]])
print("Predicted Answer:", prediction[0])