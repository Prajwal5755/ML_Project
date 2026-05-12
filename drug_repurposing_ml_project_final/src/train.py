import pandas as pd
import joblib
import matplotlib.pyplot as plt
import shap

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    roc_curve
)

from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression

from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier

from imblearn.over_sampling import SMOTE


# ---------------------------------------------------
# LOAD DATA
# ---------------------------------------------------

print("Loading dataset...")

df = pd.read_csv(
    "data/features.csv"
)

# ---------------------------------------------------
# FEATURES
# ---------------------------------------------------

drop_columns = [

    "SMILES",

    "Target Sequence",

    "IC50",

    "interaction"
]

X = df.drop(columns=drop_columns)

y = df["interaction"]

print("\nFeature Matrix Shape:")
print(X.shape)

# ---------------------------------------------------
# TRAIN TEST SPLIT
# ---------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.2,

    random_state=42,

    stratify=y
)

# ---------------------------------------------------
# SMOTE BALANCING
# ---------------------------------------------------

smote = SMOTE(random_state=42)

X_train, y_train = smote.fit_resample(
    X_train,
    y_train
)

# ---------------------------------------------------
# FEATURE SCALING
# ---------------------------------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(
    X_train
)

X_test_scaled = scaler.transform(
    X_test
)

joblib.dump(
    scaler,
    "models/scaler.pkl"
)

# ---------------------------------------------------
# HYPERPARAMETER TUNING - XGBOOST
# ---------------------------------------------------

print("\nPerforming Hyperparameter Tuning for XGBoost...\n")

xgb_model = XGBClassifier(

    eval_metric='logloss',

    random_state=42,

    n_jobs=-1
)

param_grid = {

    "n_estimators": [300, 500],

    "max_depth": [8, 12],

    "learning_rate": [0.02, 0.05],

    "subsample": [0.8, 1.0],

    "colsample_bytree": [0.8, 1.0]
}

random_search = RandomizedSearchCV(

    estimator=xgb_model,

    param_distributions=param_grid,

    n_iter=3,

    scoring='roc_auc',

    cv=2,

    verbose=2,

    random_state=42,

    n_jobs=1
)

random_search.fit(

    X_train,

    y_train
)

best_xgb = random_search.best_estimator_

print("\nBest XGBoost Parameters:\n")

print(random_search.best_params_)

# ---------------------------------------------------
# MODELS
# ---------------------------------------------------

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=3000
    ),

    "Decision Tree": DecisionTreeClassifier(

        max_depth=20,

        random_state=42
    ),

    "Random Forest": RandomForestClassifier(

        n_estimators=500,

        max_depth=30,

        random_state=42,

        n_jobs=-1
    ),

    "XGBoost": best_xgb
}

# ---------------------------------------------------
# TRAINING
# ---------------------------------------------------

results = []

best_model = None

best_auc = 0

best_name = ""

for name, model in models.items():

    print(f"\nTraining {name}...\n")

    # ---------------------------------------------------
    # LOGISTIC REGRESSION
    # ---------------------------------------------------

    if name == "Logistic Regression":

        model.fit(
            X_train_scaled,
            y_train
        )

        predictions = model.predict(
            X_test_scaled
        )

        probabilities = model.predict_proba(
            X_test_scaled
        )[:,1]

    # ---------------------------------------------------
    # OTHER MODELS
    # ---------------------------------------------------

    else:

        model.fit(
            X_train,
            y_train
        )

        predictions = model.predict(
            X_test
        )

        probabilities = model.predict_proba(
            X_test
        )[:,1]

    # ---------------------------------------------------
    # METRICS
    # ---------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions
    )

    recall = recall_score(
        y_test,
        predictions
    )

    f1 = f1_score(
        y_test,
        predictions
    )

    auc = roc_auc_score(
        y_test,
        probabilities
    )

    results.append([

        name,

        accuracy,

        precision,

        recall,

        f1,

        auc
    ])

    print(classification_report(
        y_test,
        predictions
    ))

    print(f"Accuracy : {accuracy:.4f}")

    print(f"Precision: {precision:.4f}")

    print(f"Recall   : {recall:.4f}")

    print(f"F1 Score : {f1:.4f}")

    print(f"ROC AUC  : {auc:.4f}")

    # ---------------------------------------------------
    # ROC CURVE
    # ---------------------------------------------------

    fpr, tpr, _ = roc_curve(
        y_test,
        probabilities
    )

    plt.figure(figsize=(8,6))

    plt.plot(fpr, tpr)

    plt.plot([0,1],[0,1],'--')

    plt.xlabel("False Positive Rate")

    plt.ylabel("True Positive Rate")

    plt.title(f"ROC Curve - {name}")

    plt.savefig(
        f"reports/{name}_roc_curve.png"
    )

    plt.close()

    # ---------------------------------------------------
    # SAVE BEST MODEL
    # ---------------------------------------------------

    if auc > best_auc:

        best_auc = auc

        best_model = model

        best_name = name

# ---------------------------------------------------
# SAVE MODEL
# ---------------------------------------------------

joblib.dump(

    best_model,

    "models/best_model.pkl"
)

# ---------------------------------------------------
# SAVE RESULTS
# ---------------------------------------------------

results_df = pd.DataFrame(

    results,

    columns=[

        "Model",

        "Accuracy",

        "Precision",

        "Recall",

        "F1 Score",

        "ROC AUC"
    ]
)

results_df.to_csv(

    "reports/model_results.csv",

    index=False
)

# ---------------------------------------------------
# FEATURE IMPORTANCE
# ---------------------------------------------------

if hasattr(best_model, "feature_importances_"):

    feature_importance = best_model.feature_importances_

    feature_names = X.columns

    importance_df = pd.DataFrame({

        "Feature": feature_names,

        "Importance": feature_importance
    })

    importance_df = importance_df.sort_values(

        by="Importance",

        ascending=False

    ).head(20)

    plt.figure(figsize=(10,8))

    plt.barh(

        importance_df["Feature"],

        importance_df["Importance"]
    )

    plt.title("Top 20 Important Features")

    plt.savefig(
        "reports/feature_importance.png"
    )

    plt.close()

# ---------------------------------------------------
# SHAP EXPLAINABILITY
# ---------------------------------------------------

try:

    if best_name in ["Random Forest", "XGBoost"]:

        explainer = shap.TreeExplainer(best_model)

        shap_values = explainer.shap_values(X_test)

        shap.summary_plot(
            shap_values,
            X_test,
            show=False
        )

        plt.savefig(
            "reports/shap_summary.png",
            bbox_inches='tight'
        )

        plt.close()

except Exception as e:

    print("SHAP generation failed:", e)

# ---------------------------------------------------
# FINAL OUTPUT
# ---------------------------------------------------

print("\nFINAL RESULTS\n")

print(results_df)

print("\nBest Model:", best_name)

print("\nTraining Completed")