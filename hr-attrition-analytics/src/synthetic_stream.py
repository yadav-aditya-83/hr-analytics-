"""
Synthetic Streaming Data Simulator & Real-time Risk Scoring Engine
Fulfills Section 9.4:
- Generates simulated incoming employee records (stream simulation)
- Loads trained ML model pipeline (Scaler + Random Forest / Gradient Boosting)
- Scores incoming employees in real-time, assigning Attrition Probability and Risk Tier
- Appends to streaming output table for Power BI auto-refresh testing
"""

import os
import json
import pickle
import time
import numpy as np
import pandas as pd

BASE_DIR = r"C:\Users\shubu\.gemini\antigravity\scratch\hr-attrition-analytics"
MODELS_DIR = os.path.join(BASE_DIR, "models")
STREAM_OUT_DIR = os.path.join(BASE_DIR, "data", "powerbi")


def simulate_stream(batch_size=10, output_filename="streamed_employee_scores.csv"):
    print("=" * 60)
    print("STARTING REAL-TIME EMPLOYEE STREAM & SCORING SIMULATOR")
    print("=" * 60)

    # 1. Load artifacts
    scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
    model_path = os.path.join(MODELS_DIR, "random_forest_model.pkl")
    feat_names_path = os.path.join(MODELS_DIR, "feature_names.json")

    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(feat_names_path, "r") as f:
        feature_names = json.load(f)

    # 2. Generate simulated incoming records
    np.random.seed(int(time.time()))
    first_names = ["Alex", "Sam", "Jordan", "Taylor", "Morgan", "Casey", "Riley", "Avery", "Jamie", "Logan"]
    last_names = ["Smith", "Patel", "Johnson", "Sharma", "Williams", "Brown", "Jones", "Miller", "Davis", "Wilson"]

    records = []
    for i in range(batch_size):
        rec_id = 9001 + i
        name = f"{np.random.choice(first_names)} {np.random.choice(last_names)}"
        dept = np.random.choice(["Research & Development", "Sales", "Human Resources"], p=[0.65, 0.30, 0.05])
        
        if dept == "Sales":
            role = np.random.choice(["Sales Executive", "Sales Representative", "Manager"])
        elif dept == "Research & Development":
            role = np.random.choice(["Research Scientist", "Laboratory Technician", "Manufacturing Director", "Manager"])
        else:
            role = "Human Resources"

        age = int(np.random.randint(22, 58))
        monthly_income = int(np.random.randint(2400, 18000))
        ot = np.random.choice(["Yes", "No"], p=[0.35, 0.65])
        job_sat = int(np.random.choice([1, 2, 3, 4]))
        env_sat = int(np.random.choice([1, 2, 3, 4]))
        wlb = int(np.random.choice([1, 2, 3, 4]))
        dist = int(np.random.randint(1, 29))
        tenure = int(np.clip(np.random.randint(0, 15), 0, age - 20))
        marital = np.random.choice(["Single", "Married", "Divorced"])
        travel = np.random.choice(["Travel_Rarely", "Travel_Frequently", "Non-Travel"])
        edu_field = np.random.choice(["Life Sciences", "Medical", "Marketing", "Technical Degree", "Other"])

        row_dict = {
            "EmployeeID": rec_id,
            "EmployeeName": name,
            "Age": age,
            "Department": dept,
            "JobRole": role,
            "MonthlyIncome": monthly_income,
            "OverTime": ot,
            "JobSatisfaction": job_sat,
            "EnvironmentSatisfaction": env_sat,
            "WorkLifeBalance": wlb,
            "DistanceFromHome": dist,
            "YearsAtCompany": tenure,
            "MaritalStatus": marital,
            "BusinessTravel": travel,
            "EducationField": edu_field,
            "TotalWorkingYears": max(tenure, age - 22),
            "DailyRate": 800,
            "HourlyRate": 65,
            "MonthlyRate": 14000,
            "Education": 3,
            "Gender": np.random.choice(["Male", "Female"]),
            "JobInvolvement": 3,
            "JobLevel": 2 if monthly_income < 7000 else 3,
            "NumCompaniesWorked": 2,
            "PercentSalaryHike": 15,
            "PerformanceRating": 3,
            "RelationshipSatisfaction": 3,
            "StockOptionLevel": 1,
            "TrainingTimesLastYear": 2,
            "YearsInCurrentRole": min(tenure, 3),
            "YearsSinceLastPromotion": min(tenure, 2),
            "YearsWithCurrManager": min(tenure, 3)
        }
        records.append(row_dict)

    df_stream = pd.DataFrame(records)

    # 3. Vectorize matching training features
    feature_matrix = pd.DataFrame(0, index=range(batch_size), columns=feature_names)
    for i, row in df_stream.iterrows():
        for col in feature_names:
            if col in row:
                if col == "OverTime":
                    feature_matrix.loc[i, col] = 1 if row[col] == "Yes" else 0
                elif col == "Gender":
                    feature_matrix.loc[i, col] = 1 if row[col] == "Male" else 0
                else:
                    feature_matrix.loc[i, col] = row[col]
            elif "_" in col:
                prefix, val = col.split("_", 1)
                if prefix in row and str(row[prefix]) == val:
                    feature_matrix.loc[i, col] = 1

    # Scale & Score
    X_scaled = scaler.transform(feature_matrix.values)
    risk_probs = model.predict_proba(X_scaled)[:, 1].round(4)
    preds = model.predict(X_scaled)

    df_stream["Attrition_Prediction"] = np.where(preds == 1, "High Attrition Risk", "Likely to Stay")
    df_stream["Attrition_Risk_Score"] = risk_probs
    df_stream["Risk_Tier"] = pd.cut(
        df_stream["Attrition_Risk_Score"],
        bins=[-0.01, 0.35, 0.65, 1.0],
        labels=["Low", "Medium", "High"]
    )
    df_stream["Timestamp"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")

    out_csv = os.path.join(STREAM_OUT_DIR, output_filename)
    df_stream.to_csv(out_csv, index=False)
    print(f"Simulated and scored {batch_size} incoming employee records.")
    print(f"Saved real-time streaming feed to: {out_csv}")
    print("\nSample Scored Feed:")
    print(df_stream[["EmployeeID", "EmployeeName", "Department", "JobRole", "Attrition_Risk_Score", "Risk_Tier"]].head(5))


if __name__ == "__main__":
    simulate_stream()
