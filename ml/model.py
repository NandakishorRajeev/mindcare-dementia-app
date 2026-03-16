import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import joblib, os

FEATURE_NAMES = [
    "avg_typing_speed", "mouse_touch_speed", "idle_ratio",
    "task_switch_rate", "response_latency_ms", "session_time_consistency",
    "task_abandonment_rate", "repetitive_nav_count",
    "path_complexity_ratio", "longitudinal_drift_z"
]

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trained_model.pkl")


def build_model():
    return StackingClassifier(
        estimators=[
            ("rf", RandomForestClassifier(
                n_estimators=200, max_depth=8,
                min_samples_leaf=5, class_weight="balanced", random_state=42)),
            ("gb", GradientBoostingClassifier(
                n_estimators=150, learning_rate=0.05,
                max_depth=4, subsample=0.8, random_state=42)),
            ("lr", LogisticRegression(
                C=1.0, class_weight="balanced",
                max_iter=1000, random_state=42))
        ],
        final_estimator=LogisticRegression(C=0.5, max_iter=1000, random_state=42),
        cv=5, stack_method="predict_proba", n_jobs=-1
    )


def build_pipeline():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  RobustScaler())
    ])


def generate_training_data(n=500, seed=42):
    np.random.seed(seed)
    n_risk = int(n * 0.25)

    def make(n, risk):
        if risk:
            vals = [
                np.random.normal(2.1, 0.8, n),
                np.random.normal(180, 60, n),
                np.random.normal(0.45, 0.15, n),
                np.random.normal(8.2, 3.5, n),
                np.random.normal(4800, 1200, n),
                np.random.normal(3.8, 1.5, n),
                np.random.normal(0.42, 0.18, n),
                np.random.normal(4.5, 2.1, n),
                np.random.normal(2.1, 0.7, n),
                np.random.normal(2.3, 0.9, n)
            ]
        else:
            vals = [
                np.random.normal(4.2, 0.6, n),
                np.random.normal(320, 50, n),
                np.random.normal(0.18, 0.08, n),
                np.random.normal(3.1, 1.2, n),
                np.random.normal(1800, 400, n),
                np.random.normal(1.1, 0.5, n),
                np.random.normal(0.12, 0.07, n),
                np.random.normal(0.8, 0.6, n),
                np.random.normal(1.1, 0.2, n),
                np.random.normal(0.3, 0.4, n)
            ]
        return np.column_stack(vals)

    X = np.vstack([make(n_risk, True), make(n - n_risk, False)])
    y = np.array([1] * n_risk + [0] * (n - n_risk))

    clips = [
        (0.5, 8), (50, 600), (0, 0.95), (0, 20),
        (500, 10000), (0, 10), (0, 1), (0, 15), (0.5, 5), (-3, 6)
    ]
    for i, (lo, hi) in enumerate(clips):
        X[:, i] = np.clip(X[:, i], lo, hi)

    idx = np.random.permutation(len(y))
    return X[idx], y[idx]


def train_and_save():
    print("Training model... please wait")
    X, y  = generate_training_data()
    pipe  = build_pipeline()
    model = build_model()
    Xs    = pipe.fit_transform(X, y)
    model.fit(Xs, y)
    joblib.dump({"model": model, "pipe": pipe}, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")
    return model, pipe


def load_model():
    if not os.path.exists(MODEL_PATH):
        return train_and_save()
    data = joblib.load(MODEL_PATH)
    return data["model"], data["pipe"]


def predict_risk(features: dict) -> dict:
    model, pipe = load_model()
    vec = np.array([
        np.nan if features.get(f) is None else float(features[f])
        for f in FEATURE_NAMES
    ]).reshape(1, -1)
    Xs    = pipe.transform(vec)
    score = float(model.predict_proba(Xs)[0][1])
    if score < 0.40:
        level  = "LOW"
        action = "Continue normal monitoring."
    elif score < 0.65:
        level  = "MODERATE"
        action = "Monitor more closely."
    elif score < 0.80:
        level  = "ELEVATED"
        action = "Recommend GP consultation."
    else:
        level  = "HIGH"
        action = "Urgent: clinical assessment needed."
    return {"score": round(score, 4), "level": level, "action": action}


if __name__ == "__main__":
    train_and_save()
    test = {f: None for f in FEATURE_NAMES}
    test.update({
        "response_latency_ms": 5000,
        "longitudinal_drift_z": 2.5,
        "avg_typing_speed": 1.8,
        "idle_ratio": 0.5
    })
    print("Test prediction:", predict_risk(test))
