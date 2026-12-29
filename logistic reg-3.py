
from sklearn.linear_model import LogisticRegression
X = [[100], [200], [300], [400], [500],
     [600], [700], [800], [900], [1000],
     [150], [350], [750], [850], [550]]
y = [0, 0, 0, 0, 0,
     0, 1, 1, 1, 1,
     0, 0, 1, 1, 0]
model = LogisticRegression()
model.fit(X, y)
prediction = model.predict([[800]])
if prediction[0] == 1:
    print("Transaction is Fraud")
else:
    print("Transaction is Genuine")
