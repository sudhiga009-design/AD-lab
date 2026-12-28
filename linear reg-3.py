
from sklearn.linear_model import LinearRegression
X = [[1000], [2000], [3000], [4000], [5000]]
y = [10000, 20000, 30000, 40000, 50000]
model = LinearRegression()
model.fit(X, y)
m = model.coef_[0]
c = model.intercept_
print("Slope:", m)
print("Intercept:", c)
prediction = model.predict([[6000]])
print("Predicted Sales:", prediction[0])
