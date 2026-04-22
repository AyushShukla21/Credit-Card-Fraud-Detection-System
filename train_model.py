import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier


# -----------------------------
# 1️⃣ Load Dataset
# -----------------------------
print("Loading dataset...")
df = pd.read_csv("creditcard.csv")

print("Dataset shape:", df.shape)


# -----------------------------
# 2️⃣ Separate Features & Target
# -----------------------------
print("Separating features and target...")

X = df.drop("Class", axis=1)
y = df["Class"]


# -----------------------------
# 3️⃣ Handle Imbalanced Data (SMOTE)
# -----------------------------
print("Applying SMOTE...")

smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)


# -----------------------------
# 4️⃣ Train-Test Split
# -----------------------------
print("Splitting data...")

X_train, X_test, y_train, y_test = train_test_split(
    X_resampled, y_resampled,
    test_size=0.2,
    random_state=42
)


# -----------------------------
# 5️⃣ Train Model (XGBoost)
# -----------------------------
print("Training model...")

model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric='logloss'
)

model.fit(X_train, y_train)


# -----------------------------
# 6️⃣ Evaluation
# -----------------------------
print("\nEvaluating model...")

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))


# -----------------------------
# 7️⃣ Save Model
# -----------------------------
print("\nSaving model...")

pickle.dump(model, open("model.pkl", "wb"))

print("✅ Model saved as model.pkl")
print("\n🎉 Training Complete!")