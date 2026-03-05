import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score
)
from sklearn.model_selection import GridSearchCV

# اقرأ الملف
data = pd.read_csv(r'C:\Users\PC\Desktop\Data\MalignantORBenign\dataa.csv')

print(data.head())
X = data.drop(columns=['diagnosis'])
y = data['diagnosis'].map({'M': 1, 'B': 0})  # تحويل M إلى 1 و B إلى 0      M = Malignant (خبيث) و B = Benign (حميد)

# حذف الأعمدة غير المهمة
data = data.drop(columns=["id"], errors="ignore")


# لو فيه عمود Unnamed: 32 نحذفه
data = data.drop(columns=["Unnamed: 32"], errors="ignore")

print(X.shape)
print(y.value_counts())


# تقسيم البيانات إلى تدريب واختبار
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)
print("Training set size:", X_train.shape[0])
print("Test set size:", X_test.shape[0])


# scaling البيانات
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# print("Data scaled successfully.")

# #تدريب النموذج
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=5000)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Predictions on test set:", y_pred[:10])



# تقييم النموذج
from sklearn.metrics import confusion_matrix, classification_report

print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
# 1 is maen malignant and 0 is benign 



# # ROC + AUC

from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt

y_probs = model.predict_proba(X_test)[:, 1]

fpr, tpr, thresholds = roc_curve(y_test, y_probs)

# the plot of the ROC curve
plt.plot([0,1], [0,1], 'k--')
plt.plot(fpr, tpr)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.show()

print("ROC AUC:", roc_auc_score(y_test, y_probs))

print(roc_auc_score(y_test, y_probs))


new_person = np.array([[17.5 , 10.2  , 120.0  , 980.0 , 0.11,
                        0.25 , 0.28  , 0.14   , 0.23  , 0.07,
                        1.0  , 0.9   , 8.0    , 150.0 , 0.006,
                        0.045, 0.05  , 0.015  , 0.03  , 0.006,
                        25.0 , 17.0  , 180.0  , 2000.0, 0.16,
                        0.65 , 0.70  , 0.26   , 0.45  , 0.11  , 0.2  ]])
new_person_scaled = scaler.transform(new_person)

prediction = model.predict(new_person_scaled)
probability = model.predict_proba(new_person_scaled)

print("Prediction:", prediction)
print("Probability:", probability)
print(model.decision_function(new_person_scaled))