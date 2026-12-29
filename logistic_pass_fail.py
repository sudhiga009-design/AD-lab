
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
data = {
    'Study_Hours': [1, 2, 3, 4],
    'Attendance': [40, 50, 85, 65],
    'Result': [0, 0, 0, 1]
}
df = pd.DataFrame(data)
print("Student Dataset:")
print(df)
X = df[['Study_Hours', 'Attendance']]
y = df['Result']
model = LogisticRegression()
model.fit(X, y)
new_student = pd.DataFrame({
    'Study_Hours': [3],
    'Attendance': [70]
})
prediction = model.predict(new_student)
if prediction[0] == 1:
    print("\nStudent Result: PASS")
else:
    print("\nStudent Result: FAIL")
y_pred = model.predict(X)
accuracy = accuracy_score(y, y_pred)
print("\nAccuracy:", accuracy * 100, "%")
cm = confusion_matrix(y, y_pred)
print("\nConfusion Matrix:")
print(cm)
