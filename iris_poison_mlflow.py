import numpy as np
import mlflow
from mlflow.models import infer_signature
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from sklearn.ensemble import RandomForestClassifier


# ----------------------------------------------------------
# 1. FUNCTION: Poison training data by adding random noise
# ----------------------------------------------------------
def poison_data(X, percent):
    if percent == 0:
        return X  # no poisoning

    X_poisoned = X.copy()
    n_samples, n_features = X.shape
    n_poison = int((percent / 100.0) * n_samples)

    # Choose random indices in training data to corrupt
    idx = np.random.choice(n_samples, n_poison, replace=False)

    # Add strong random noise (poisoning)
    noise = np.random.normal(loc=0, scale=2.0, size=(n_poison, n_features))
    X_poisoned[idx] += noise

    return X_poisoned


# ----------------------------------------------------------
# 2. LOAD IRIS DATA AND TRAIN/VAL SPLIT
# ----------------------------------------------------------
iris = load_iris()
X = iris.data
y = iris.target

# keep validation set CLEAN always
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

poison_levels = [0, 1, 2.5, 5, 7.5, 10, 50]

# point MLflow to your local server
mlflow.set_tracking_uri("http://127.0.0.1:8100")
mlflow.set_experiment("iris_data_poisoning_experiment")


# ----------------------------------------------------------
# 3. TRAIN AND LOG RESULTS FOR EACH POISON LEVEL
# ----------------------------------------------------------
for p in poison_levels:
    with mlflow.start_run(run_name=f"poison_{p}_percent"):

        # poison a COPY of the training set
        X_train_poison = poison_data(X_train, p)

        # model
        clf = RandomForestClassifier(n_estimators=100, random_state=42)
        clf.fit(X_train_poison, y_train)

        # evaluate on clean validation set
        y_pred = clf.predict(X_val)
        acc = accuracy_score(y_val, y_pred)
        f1 = f1_score(y_val, y_pred, average="macro")

        # MLflow logging
        mlflow.log_param("poison_percent", p)
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_macro", f1)
        input_example = X_train_poison[:5]
        signature = infer_signature(X_train_poison, clf.predict(X_train_poison))
        mlflow.sklearn.log_model(clf, name="model", signature=signature, input_example=input_example)

        # optional: save poisoned sample for debugging
        np.save("X_train_poison.npy", X_train_poison)
        mlflow.log_artifact("X_train_poison.npy")

        print(f"Poisoning {p}% -> Accuracy: {acc:.4f}, F1: {f1:.4f}")

print("All experiments completed.")

