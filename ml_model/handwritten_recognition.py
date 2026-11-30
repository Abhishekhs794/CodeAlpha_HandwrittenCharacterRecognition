from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)

# 1. Load handwritten digits dataset (8x8 grayscale pixel matrices, classes 0-9)
digits = load_digits()
X, y = digits.data, digits.target

# 2. Split and normalize pixel intensity features
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Train Neural Network (MLP) and Random Forest classifiers
models = {
    "Multi-Layer Perceptron (Neural Network)": MLPClassifier(
        hidden_layer_sizes=(128, 64), max_iter=300, random_state=42
    ),
    "Random Forest Classifier": RandomForestClassifier(
        n_estimators=100, random_state=42
    ),
}

print("=== Handwritten Character & Digit Recognition Evaluation ===\n")
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)

    print(f"Model: {name}")
    print(f"  Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print(f"  Precision: {precision_score(y_test, y_pred, average='weighted'):.4f}")
    print(f"  Recall   : {recall_score(y_test, y_pred, average='weighted'):.4f}")
    print(f"  F1-Score : {f1_score(y_test, y_pred, average='weighted'):.4f}\n")

print("=== Detailed Classification Report (Neural Network) ===")
mlp_preds = models["Multi-Layer Perceptron (Neural Network)"].predict(X_test_scaled)
print(classification_report(y_test, mlp_preds))