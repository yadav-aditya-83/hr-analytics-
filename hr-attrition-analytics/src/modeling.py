"""
Predictive Modeling & Model Evaluation Pipeline
Fulfills requirements from Sections 6, 8.3, 11, 12, 13, and 14:
- Trains Logistic Regression, Random Forest, and Gradient Boosting models
- Trains on SMOTE-balanced training set; tests on untouched test set
- Computes Accuracy, Precision, Recall, F1-Score, and ROC-AUC
- Extracts Feature Importance ranking
- Saves model weights, predictions, evaluation metrics JSON, and figures (ROC curves, Confusion Matrices, Feature Importance chart)
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

BASE_DIR = r"C:\Users\shubu\.gemini\antigravity\scratch\hr-attrition-analytics"
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")
FIG_DIR = os.path.join(BASE_DIR, "reports", "figures")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")


def run_modeling():
    print("=" * 60)
    print("STARTING MACHINE LEARNING MODEL TRAINING & EVALUATION")
    print("=" * 60)

    # 1. Load Preprocessed Data
    arrays = np.load(os.path.join(PROCESSED_DIR, "preprocessed_arrays.npz"))
    X_train_res = arrays["X_train_resampled"]
    y_train_res = arrays["y_train_resampled"]
    X_test = arrays["X_test"]
    y_test = arrays["y_test"]

    with open(os.path.join(MODELS_DIR, "feature_names.json"), "r") as f:
        feature_names = json.load(f)

    print(f"Loaded SMOTE Train data: X={X_train_res.shape}, y={y_train_res.shape}")
    print(f"Loaded Test data: X={X_test.shape}, y={y_test.shape}")
    print(f"Number of features: {len(feature_names)}")

    # 2. Define Algorithms
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=150, max_depth=12, min_samples_split=4,
            random_state=42, n_jobs=-1
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=1000, C=0.5, random_state=42
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.08, max_depth=4, random_state=42
        )
    }

    results = {}
    roc_curves = {}
    confusion_matrices = {}

    plt.figure(figsize=(9, 6.5))

    for name, clf in models.items():
        print(f"\n--- Training {name} ---")
        clf.fit(X_train_res, y_train_res)

        # Predict probabilities and classes on untouched test set
        y_pred = clf.predict(X_test)
        y_prob = clf.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        cm = confusion_matrix(y_test, y_pred).tolist()
        report = classification_report(y_test, y_pred, output_dict=True)

        results[name] = {
            "accuracy": round(float(acc), 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1_score": round(float(f1), 4),
            "roc_auc": round(float(auc), 4),
            "confusion_matrix": cm,
            "classification_report": report
        }

        confusion_matrices[name] = cm
        print(f"Accuracy:  {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall:    {rec:.4f}  (Critical metric for retaining at-risk employees)")
        print(f"F1-Score:  {f1:.4f}")
        print(f"ROC-AUC:   {auc:.4f}")

        # Save model pickle
        clean_model_name = name.lower().replace(" ", "_")
        model_path = os.path.join(MODELS_DIR, f"{clean_model_name}_model.pkl")
        with open(model_path, "wb") as f:
            pickle.dump(clf, f)
        print(f"Saved model artifact: {model_path}")

        # Compute ROC curve
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc:.3f})")

    # Finalize & Save ROC Curves Plot
    plt.plot([0, 1], [0, 1], "k--", lw=1.5, label="Random Guess (AUC = 0.500)")
    plt.xlabel("False Positive Rate (1 - Specificity)")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title("Receiver Operating Characteristic (ROC) Comparison", pad=12)
    plt.legend(loc="lower right")
    plt.tight_layout()
    roc_fig_path = os.path.join(FIG_DIR, "roc_curve.png")
    plt.savefig(roc_fig_path, dpi=300)
    plt.close()
    print(f"\nGenerated ROC comparison figure: {roc_fig_path}")

    # 3. Figure: Confusion Matrix of Primary Model (Random Forest)
    rf_cm = np.array(confusion_matrices["Random Forest"])
    plt.figure(figsize=(6.5, 5))
    sns.heatmap(rf_cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Predicted Stay (0)", "Predicted Leave (1)"],
                yticklabels=["Actual Stay (0)", "Actual Leave (1)"])
    plt.title("Random Forest Confusion Matrix (Test Set)", pad=12)
    plt.ylabel("Actual Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    cm_fig_path = os.path.join(FIG_DIR, "confusion_matrix.png")
    plt.savefig(cm_fig_path, dpi=300)
    plt.close()
    print(f"Generated Confusion Matrix figure: {cm_fig_path}")

    # 4. Feature Importance Extraction (Section 14)
    rf_clf = models["Random Forest"]
    importances = rf_clf.feature_importances_
    feat_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    }).sort_values(by="Importance", ascending=False).reset_index(drop=True)

    feat_df.to_csv(os.path.join(REPORTS_DIR, "feature_importance_ranking.csv"), index=False)
    
    # Save top 15 features bar chart
    top_15 = feat_df.head(15)
    plt.figure(figsize=(10, 6.5))
    sns.barplot(data=top_15, x="Importance", y="Feature", palette="viridis")
    plt.title("Top 15 Drivers of Employee Attrition (Random Forest Feature Importance)", pad=12)
    plt.xlabel("Relative Feature Importance Weight")
    plt.ylabel("HR Feature")
    plt.tight_layout()
    feat_fig_path = os.path.join(FIG_DIR, "feature_importance.png")
    plt.savefig(feat_fig_path, dpi=300)
    plt.close()
    print(f"Generated Feature Importance figure: {feat_fig_path}")

    # 5. Export Test Predictions for Power BI validation
    test_df = pd.DataFrame(X_test, columns=feature_names)
    test_df["Actual_Attrition"] = y_test
    test_df["Predicted_Attrition_RF"] = models["Random Forest"].predict(X_test)
    test_df["Attrition_Risk_Probability_RF"] = models["Random Forest"].predict_proba(X_test)[:, 1].round(4)
    test_df["Risk_Category"] = pd.cut(
        test_df["Attrition_Risk_Probability_RF"],
        bins=[-0.01, 0.35, 0.65, 1.0],
        labels=["Low Risk", "Medium Risk", "High Risk"]
    )
    test_pred_path = os.path.join(BASE_DIR, "data", "powerbi", "model_test_predictions.csv")
    test_df.to_csv(test_pred_path, index=False)
    print(f"Saved scored test predictions: {test_pred_path}")

    # 6. Save Evaluation Metrics JSON
    eval_json_path = os.path.join(REPORTS_DIR, "model_evaluation_metrics.json")
    with open(eval_json_path, "w") as f:
        json.dump(results, f, indent=4)
    print(f"Saved evaluation metrics to: {eval_json_path}")

    print("\nModel training and evaluation finished successfully!")


if __name__ == "__main__":
    run_modeling()
