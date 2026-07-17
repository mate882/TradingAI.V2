import pandas as pd

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

df = pd.read_csv(
    "data/processed/ml_dataset.csv"
)

X = df.drop(
    columns=[
        "timestamp",
        "target"
    ]
)

y = df["target"]

split = int(len(df) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

model = XGBClassifier(
    objective="binary:logistic",

    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,

    eval_metric="logloss",

    random_state=42
)

model.fit(
    X_train,
    y_train
)

probabilities = model.predict_proba(
    X_test
)[:,1]

predictions = (
    probabilities > 0.5
).astype(int)

print("\nAccuracy:")
print(
    accuracy_score(
        y_test,
        predictions
    )
)

print("\nConfusion Matrix:")
print(
    confusion_matrix(
        y_test,
        predictions
    )
)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions
    )
)

confidence = probabilities

high_confidence = confidence > 0.65

print("\nHigh confidence opportunities:")
print(
    high_confidence.sum()
)

print("\nHigh confidence accuracy:")
print(
    accuracy_score(
        y_test[high_confidence],
        predictions[high_confidence]
    )
)

importance = pd.Series(
    model.feature_importances_,
    index=X.columns
)

print("\nTop features:")
print(
    importance.sort_values(
        ascending=False
    ).head(20)
)

model.save_model(
    "models/opportunity_model.json"
)