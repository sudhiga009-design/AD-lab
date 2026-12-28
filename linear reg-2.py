
from sklearn.linear_model import LinearRegression
X = [[500], [600], [700], [800], [900]]
y = [10, 12, 14, 16, 18]
model = LinearRegression()
model.fit(X, y)
m = model.coef_[0]
c = model.intercept_
print("Slope:", m)
print("Intercept:", c)
prediction = model.predict([[1000]])
print("Predicted House Price:", prediction[0], "Lakhs")
