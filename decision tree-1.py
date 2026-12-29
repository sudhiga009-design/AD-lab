import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import plot_tree
from sklearn.metrics import accuracy_score
data = {
    'Study_Hours': [2, 4, 6, 8],
    'Attendance': [45, 65, 80, 95],
    'Result': ['Fail', 'Pass', 'Pass', 'Pass']
}
df = pd.DataFrame(data)
print("Original Dataset:")
print(df)
df['Result'] = df['Result'].map({
    'Fail': 0,
    'Pass': 1
})
print("\nDataset after Label Encoding:")
print(df)
X = df[['Study_Hours', 'Attendance']]
y = df['Result']
model = DecisionTreeClassifier(random_state=42)
model.fit(X, y)
print("\nDecision Tree Model Trained Successfully!")
new_student = pd.DataFrame({
    'Study_Hours': [5],
    'Attendance': [85]
})
prediction = model.predict(new_student)
if prediction[0] == 1:
    print("\nPredicted Result: Pass")
else:
    print("\nPredicted Result: Fail")
y_pred = model.predict(X)
accuracy = accuracy_score(y, y_pred)
print("\nAccuracy:", accuracy * 100, "%")
plt.figure(figsize=(12, 6))
plot_tree(
    model,
    feature_names=['Study Hours', 'Attendance'],
    class_names=['Fail', 'Pass'],
    filled=True,
    rounded=True
)
plt.title("Student Pass or Fail - Decision Tree")
plt.show()