from pathlib import Path
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

BASE = Path(__file__).resolve().parent
df = pd.read_csv(BASE / "data" / "credit_stress_dataset.csv")
features = [c for c in df.columns if c != "financial_stress"]
X_train, X_test, y_train, y_test = train_test_split(
    df[features], df["financial_stress"], test_size=0.2,
    random_state=42, stratify=df["financial_stress"]
)
model = RandomForestClassifier(n_estimators=250, max_depth=8,
    min_samples_leaf=3, class_weight="balanced", random_state=42)
model.fit(X_train, y_train)
pred = model.predict(X_test)
(BASE / "models").mkdir(exist_ok=True)
joblib.dump(model, BASE / "models" / "credit_stress_model.pkl")
print("Model saved successfully.")
print("Test accuracy:", round(accuracy_score(y_test, pred), 3))
print(classification_report(y_test, pred, zero_division=0))
print("Confusion matrix:\\n", confusion_matrix(y_test, pred))
