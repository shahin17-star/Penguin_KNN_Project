
import seaborn as sns
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# 1. Load Dataset
df = sns.load_dataset("penguins")

# 2. Select Features and Target
X = df[[
    "bill_length_mm",
    "bill_depth_mm",
    "flipper_length_mm",
    "body_mass_g"
]]

y = df["species"]

# 3. Handle Missing Values
data = pd.concat([X, y], axis=1)
data = data.dropna()

X = data.drop("species", axis=1)
y = data["species"]

print("Dataset Shape:", data.shape)
print("Missing Values:\n", data.isnull().sum())

# 4. Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 5. Feature Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 6. Test Different K Values
for k in [3, 5, 7, 9]:

    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, pred)

    print("K =", k, "Accuracy =", accuracy)

# 7. Train Final Model
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

# 8. Final Prediction
y_pred = knn.predict(X_test)

# 9. Model Evaluation
print("\nFinal Accuracy:")
print(accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 10. Save Model and Scaler
joblib.dump(knn, "knn_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\nModel Saved Successfully!")
print("Scaler Saved Successfully!")
