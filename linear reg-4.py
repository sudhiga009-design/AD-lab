
from sklearn.linear_model import LinearRegression
X = [[20], [25], [30], [35], [40]]
y = [100, 120, 150, 180, 220]
model = LinearRegression()
model.fit(X, y)
m = model.coef_[0]
c = model.intercept_
print("Slope:", m)
print("Intercept:", c)
prediction = model.predict([[45]])
print("Predicted Electricity Consumption:", prediction[0], "Units")
