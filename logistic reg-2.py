
from sklearn.linear_model import LogisticRegression
X = [[1], [2], [3], [4], [5],
     [6], [7], [8], [9], [10],
     [2], [4], [7], [8], [5]]
y = [0, 0, 0, 0, 0,
     1, 1, 1, 1, 1,
     0, 0, 1, 1, 0]
model = LogisticRegression()
model.fit(X, y)
prediction = model.predict([[7]])
if prediction[0] == 1:
    print("Email is Spam")
else:
    print("Email is Not Spam")
