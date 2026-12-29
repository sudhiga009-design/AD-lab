
from sklearn.linear_model import LogisticRegression
X = [[10], [15], [20], [25], [30],
     [35], [40], [45], [50], [55],
     [12], [22], [38], [48], [28]]
y = [1, 1, 1, 1, 0,
     0, 0, 0, 0, 0,
     1, 1, 0, 0, 1]
model = LogisticRegression()
model.fit(X, y)
prediction = model.predict([[20]])
if prediction[0] == 1:
    print("Customer will Leave")
else:
    print("Customer will Stay")
