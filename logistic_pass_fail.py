
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# 1. Create Student Dataset
data = {
    'Study_Hours': [1, 2, 3, 4],
    'Attendance': [40, 50, 85, 65],
    'Result': [0, 0, 0, 1]
}

df = pd.DataFrame(data)

print("Student Dataset:")
print(df)

# 2. Separate Input and Output
X = df[['Study_Hours', 'Attendance']]
y = df['Result']

# 3. Train Logistic Regression Model
model = LogisticRegression()
model.fit(X, y)

print("\nModel Training Completed!")

# 4. Predict Result for a New Student
new_student = pd.DataFrame({
    'Study_Hours': [3],
    'Attendance': [70]
})

prediction = model.predict(new_student)

print("\nStudent Prediction:")

if prediction[0] == 1:
    print("Student Result: PASS")
else:
    print("Student Result: FAIL")

# 5. Display Prediction Probability
probability = model.predict_proba(new_student)

print("\nPrediction Probability:")
print("Fail Probability:", probability[0][0] * 100, "%")
print("Pass Probability:", probability[0][1] * 100, "%")

# 6. Calculate Accuracy
y_pred = model.predict(X)

accuracy = accuracy_score(y, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")

# 7. Display Confusion Matrix
cm = confusion_matrix(y, y_pred)

print("\nConfusion Matrix:")
print(cm)
