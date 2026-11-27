
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    recall_score,
    make_scorer
)
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTENC

# ==========================================
# 1. LOAD DATA
# ==========================================

train_df = pd.read_csv("train_patients.csv")
test_df = pd.read_csv("test_patients.csv")

assert len(train_df) == 83
assert len(test_df) == 10

assert set(train_df["anonymized_patient_id"]).isdisjoint(
    set(test_df["anonymized_patient_id"])
)

FEATURES = [
    "tumor_size_cm",
    "afp_ng_ml",
    "albumin_g_dl",
    "bilirubin_total_mg_dl",
    "portal_vein_thrombosis"
]

# ==========================================
# 2. PREPARE FEATURES
# ==========================================

def prepare_features(df):
    X = df[FEATURES].copy()

    X["portal_vein_thrombosis"] = (
        X["portal_vein_thrombosis"]
        .astype("string")
        .str.strip()
        .str.lower()
        .replace({
            "present": "1",
            "absent": "0",
            "yes": "1",
            "no": "0"
        })
    )

    for col in FEATURES:
        X[col] = pd.to_numeric(
            X[col],
            errors="coerce"
        )

    return X.astype(float)


def simplify_stage(value):
    stage = str(value).strip().upper()

    if stage.startswith("A"):
        return "A"

    if stage in ["B", "C", "D"]:
        return stage

    raise ValueError(f"Unknown stage: {value}")


X_train = prepare_features(train_df)
X_test = prepare_features(test_df)

y_train = train_df["bclc_stage"].apply(simplify_stage)
y_test = test_df["bclc_stage"].apply(simplify_stage)

print("\nORIGINAL TRAINING DISTRIBUTION:")
print(y_train.value_counts().sort_index())

# ==========================================
# 3. STAGE C RECALL
# ==========================================

def stage_c_recall(y_true, y_pred):
    return recall_score(
        np.asarray(y_true) == "C",
        np.asarray(y_pred) == "C",
        zero_division=0
    )


stage_c_scorer = make_scorer(stage_c_recall)

# ==========================================
# 4. DEFINE MODELS
# ==========================================

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        random_state=42
    ),
    "Logistic Regression": LogisticRegression(
        max_iter=3000,
        random_state=42
    ),
    "SVM": SVC(
        kernel="rbf",
        probability=True,
        random_state=42
    )
}

# ==========================================
# 5. CROSS-VALIDATION WITH SMOTENC
# ==========================================

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

results = {}
scores_list = []

for name, classifier in models.items():

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("smote", SMOTENC(
            categorical_features=[4],
            k_neighbors=2,
            random_state=42
        )),
        ("classifier", classifier)
    ])

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring={
            "accuracy": "accuracy",
            "balanced": "balanced_accuracy",
            "macro_f1": "f1_macro",
            "stage_c_recall": stage_c_scorer
        },
        error_score="raise"
    )

    scores_list.append({
        "Algorithm": name,
        "CV Accuracy": scores["test_accuracy"].mean(),
        "CV Balanced Accuracy": scores["test_balanced"].mean(),
        "CV Macro F1": scores["test_macro_f1"].mean(),
        "CV Stage C Recall": scores["test_stage_c_recall"].mean()
    })

    results[name] = pipeline

# ==========================================
# 6. SELECT BEST MODEL
# ==========================================

comparison = pd.DataFrame(scores_list)

comparison = comparison.sort_values(
    ["CV Macro F1", "CV Stage C Recall"],
    ascending=False
)

print("\n========== SMOTE MODEL COMPARISON ==========")
print(comparison.to_string(index=False))

best_name = comparison.iloc[0]["Algorithm"]
best_model = results[best_name]

print("\nBEST MODEL:", best_name)

# ==========================================
# 7. TRAIN ON 83 PATIENTS
# ==========================================

best_model.fit(X_train, y_train)

# Display synthetic training distribution
imputer = best_model.named_steps["imputer"]
scaler = best_model.named_steps["scaler"]
smote = best_model.named_steps["smote"]

X_imputed = imputer.transform(X_train)
X_scaled = scaler.transform(X_imputed)

X_augmented, y_augmented = smote.fit_resample(
    X_scaled, y_train
)
# Convert augmented features back to original units
X_original_units = scaler.inverse_transform(X_augmented)

augmented_df = pd.DataFrame(
    X_original_units,
    columns=FEATURES
)

augmented_df["portal_vein_thrombosis"] = (
    augmented_df["portal_vein_thrombosis"]
    .round()
    .astype(int)
)

augmented_df["bclc_stage"] = np.asarray(y_augmented)

augmented_df["data_source"] = (
    ["original"] * len(X_train)
    + ["synthetic"] * (len(augmented_df) - len(X_train))
)

augmented_df.to_csv(
    "augmented_liver_cancer_data.csv",
    index=False
)

print("Augmented dataset saved successfully!")
print("Total samples:", len(augmented_df))
print(augmented_df["bclc_stage"].value_counts())

print("\nAUGMENTED TRAINING DISTRIBUTION:")
print(pd.Series(y_augmented).value_counts().sort_index())

# ==========================================
# 8. TEST ON ORIGINAL 10 PATIENTS
# ==========================================

predictions = best_model.predict(X_test)

print("\n========== FINAL TEST RESULTS ==========")

print(
    "Accuracy:",
    round(accuracy_score(y_test, predictions) * 100, 2),
    "%"
)

print(
    "Balanced Accuracy:",
    round(
        balanced_accuracy_score(y_test, predictions) * 100,
        2
    ),
    "%"
)

print(
    "Stage C Recall:",
    round(stage_c_recall(y_test, predictions) * 100, 2),
    "%"
)

print("\nCLASSIFICATION REPORT:")
print(
    classification_report(
        y_test,
        predictions,
        labels=["A", "B", "C", "D"],
        zero_division=0
    )
)

print("\nCONFUSION MATRIX:")
print(
    confusion_matrix(
        y_test,
        predictions,
        labels=["A", "B", "C", "D"]
    )
)

# ==========================================
# 9. SAVE MODEL AND RESULTS
# ==========================================

comparison.to_csv(
    "smote_model_comparison.csv",
    index=False
)

pd.DataFrame({
    "Patient ID": test_df["anonymized_patient_id"],
    "Actual Stage": y_test.to_numpy(),
    "Predicted Stage": predictions
}).to_csv(
    "smote_test_results.csv",
    index=False
)

joblib.dump(
    {
        "model": best_model,
        "features": FEATURES,
        "target": "bclc_stage",
        "algorithm": best_name,
        "augmentation": "SMOTENC"
    },
    "smote_bclc_model.pkl"
)

print("\nFILES SAVED:")
print("smote_bclc_model.pkl")
print("smote_model_comparison.csv")
print("smote_test_results.csv")

print("\nSMOTE TRAINING COMPLETED")
print("Research demonstration only; not clinically validated.")
