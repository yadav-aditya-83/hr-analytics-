"""
Data Preprocessing & SMOTE Pipeline for HR Analytics Project
Fulfills requirements from Sections 8.1, 8.2, 8.3, 10, and 11:
- Null Auditing and Imputation (Median for numerical, Mode for categorical)
- Dropping zero-variance columns (EmployeeCount, StandardHours, Over18) and non-predictive keys (EmployeeNumber)
- Categorical Encoding: Binary conversion for target (Attrition -> 1/0), Label Encoding for ordinal, One-Hot Encoding (drop_first=True) for nominal
- Feature Standardization using StandardScaler
- SMOTE (Synthetic Minority Over-sampling Technique) based on Chawla et al. (2002) for balancing 84/16 class distribution
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

BASE_DIR = r"C:\Users\shubu\.gemini\antigravity\scratch\hr-attrition-analytics"
RAW_PATH = os.path.join(BASE_DIR, "data", "raw", "ibm_hr_attrition.csv")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


class CustomSMOTE:
    """
    Synthetic Minority Over-sampling Technique (SMOTE) implementation
    Conforms to Chawla et al. (2002) referenced in Project Proposal Section 19.
    """
    def __init__(self, k_neighbors=5, random_state=42):
        self.k_neighbors = k_neighbors
        self.random_state = random_state

    def fit_resample(self, X, y):
        np.random.seed(self.random_state)
        X = np.array(X)
        y = np.array(y)

        # Identify minority and majority classes
        unique_classes, counts = np.unique(y, return_counts=True)
        majority_class = unique_classes[np.argmax(counts)]
        minority_class = unique_classes[np.argmin(counts)]

        n_majority = np.max(counts)
        n_minority = np.min(counts)
        n_synthetic_needed = n_majority - n_minority

        if n_synthetic_needed <= 0:
            return X, y

        X_minority = X[y == minority_class]

        # Fit nearest neighbors on minority class
        k = min(self.k_neighbors, len(X_minority) - 1)
        nn = NearestNeighbors(n_neighbors=k + 1).fit(X_minority)
        _, indices = nn.kneighbors(X_minority)

        synthetic_samples = []
        for _ in range(n_synthetic_needed):
            idx = np.random.randint(0, len(X_minority))
            neighbor_idx = np.random.choice(indices[idx][1:])  # exclude self
            diff = X_minority[neighbor_idx] - X_minority[idx]
            gap = np.random.rand()
            synthetic_samples.append(X_minority[idx] + gap * diff)

        X_synthetic = np.array(synthetic_samples)
        y_synthetic = np.full(n_synthetic_needed, minority_class)

        X_resampled = np.vstack([X, X_synthetic])
        y_resampled = np.concatenate([y, y_synthetic])

        # Shuffle
        shuffle_idx = np.random.permutation(len(y_resampled))
        return X_resampled[shuffle_idx], y_resampled[shuffle_idx]


def run_preprocessing():
    print("=" * 60)
    print("STARTING DATA PREPROCESSING & CLEANING PIPELINE")
    print("=" * 60)

    # 1. Load Data
    df = pd.read_csv(RAW_PATH)
    print(f"Loaded raw dataset from: {RAW_PATH}")
    print(f"Raw shape: {df.shape}")

    cleaning_log = []
    cleaning_log.append(f"Initial raw record count: {len(df)} rows, {df.shape[1]} columns.")

    # 2. Null Auditing & Imputation (Section 11)
    null_counts = df.isnull().sum()
    cols_with_nulls = null_counts[null_counts > 0]
    if len(cols_with_nulls) == 0:
        print("Data Completeness Audit: No missing values found in primary raw dataset.")
        cleaning_log.append("Null audit: 0 missing values detected.")
    else:
        print(f"Missing values detected in: {dict(cols_with_nulls)}")
        for col in cols_with_nulls.index:
            if df[col].dtype in [np.float64, np.int64]:
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val)
                cleaning_log.append(f"Imputed column '{col}' with median: {median_val}")
            else:
                mode_val = df[col].mode()[0]
                df[col] = df[col].fillna(mode_val)
                cleaning_log.append(f"Imputed column '{col}' with mode: {mode_val}")

    # 3. Feature Dropping (Section 8.2 & 11)
    # Zero-variance columns: EmployeeCount, StandardHours, Over18, and non-predictive keys: EmployeeNumber
    drop_candidates = ["EmployeeCount", "StandardHours", "Over18", "EmployeeNumber"]
    dropped_cols = [c for c in drop_candidates if c in df.columns]
    df_clean = df.drop(columns=dropped_cols)
    print(f"Dropped zero-variance and non-predictive columns: {dropped_cols}")
    cleaning_log.append(f"Dropped zero-variance columns: {dropped_cols}")
    print(f"Post-drop shape: {df_clean.shape}")

    # Save cleaned human-readable version
    cleaned_csv_path = os.path.join(PROCESSED_DIR, "cleaned_hr_data.csv")
    df_clean.to_csv(cleaned_csv_path, index=False)
    print(f"Saved cleaned human-readable table to: {cleaned_csv_path}")

    # 4. Target Variable Binary Mapping (Section 8.2 & 11)
    # Attrition: 'Yes' -> 1, 'No' -> 0
    y = df_clean["Attrition"].map({"Yes": 1, "No": 0}).values
    X_raw = df_clean.drop(columns=["Attrition"])
    cleaning_log.append("Target variable 'Attrition' mapped: Yes -> 1, No -> 0.")

    # 5. Categorical Encoding (Section 8.2 & 11)
    # Binary / Ordinal: OverTime ('Yes': 1, 'No': 0), Gender ('Male': 1, 'Female': 0)
    if "OverTime" in X_raw.columns:
        X_raw["OverTime"] = X_raw["OverTime"].map({"Yes": 1, "No": 0})
    if "Gender" in X_raw.columns:
        X_raw["Gender"] = X_raw["Gender"].map({"Male": 1, "Female": 0})

    # Nominal features -> One-Hot Encoding (drop_first=True)
    nominal_cols = X_raw.select_dtypes(include=["object"]).columns.tolist()
    print(f"One-Hot Encoding nominal columns (drop_first=True): {nominal_cols}")
    X_encoded = pd.get_dummies(X_raw, columns=nominal_cols, drop_first=True, dtype=int)
    feature_names = X_encoded.columns.tolist()
    print(f"Total features after One-Hot Encoding: {len(feature_names)}")
    cleaning_log.append(f"Encoded nominal columns {nominal_cols} resulting in {len(feature_names)} features.")

    # Save feature names
    with open(os.path.join(MODELS_DIR, "feature_names.json"), "w") as f:
        json.dump(feature_names, f, indent=4)

    # 6. Train-Test Split (80/20 Stratified) (Section 8.3)
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded.values, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Train set shape: {X_train.shape}, Test set shape: {X_test.shape}")
    print(f"Train class balance: Attrition=0: {np.sum(y_train == 0)}, Attrition=1: {np.sum(y_train == 1)} ({np.mean(y_train)*100:.1f}% positive)")

    # 7. Feature Standardization (Section 11)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("Applied StandardScaler to features.")

    with open(os.path.join(MODELS_DIR, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)

    # 8. Class Imbalance Mitigation using SMOTE on Training Set (Section 8.3 & 11)
    smote = CustomSMOTE(k_neighbors=5, random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)
    print(f"After SMOTE Train shape: {X_train_resampled.shape}")
    print(f"After SMOTE class balance: Attrition=0: {np.sum(y_train_resampled == 0)}, Attrition=1: {np.sum(y_train_resampled == 1)}")
    cleaning_log.append(f"SMOTE applied: Training set balanced from {np.sum(y_train == 1)} to {np.sum(y_train_resampled == 1)} positive samples.")

    # 9. Save Processed Artifacts
    np.savez_compressed(
        os.path.join(PROCESSED_DIR, "preprocessed_arrays.npz"),
        X_train=X_train_scaled,
        y_train=y_train,
        X_train_resampled=X_train_resampled,
        y_train_resampled=y_train_resampled,
        X_test=X_test_scaled,
        y_test=y_test
    )

    # Write cleaning log file
    cleaning_log_path = os.path.join(BASE_DIR, "reports", "CLEANING_LOG.md")
    with open(cleaning_log_path, "w") as f:
        f.write("# HR Analytics Pipeline - Data Cleaning & Preprocessing Log\n\n")
        f.write("Generated per Project Proposal Specifications (CRISP-DM Framework, Section 8.2 & 11).\n\n")
        f.write("## Pipeline Execution Steps\n\n")
        for i, step in enumerate(cleaning_log, 1):
            f.write(f"{i}. {step}\n")
        f.write(f"\n## Feature Summary ({len(feature_names)} features)\n\n")
        for fn in feature_names:
            f.write(f"- `{fn}`\n")

    print(f"Preprocessing completed successfully! Cleaning log saved to: {cleaning_log_path}")
    return df_clean, X_encoded, feature_names


if __name__ == "__main__":
    run_preprocessing()
