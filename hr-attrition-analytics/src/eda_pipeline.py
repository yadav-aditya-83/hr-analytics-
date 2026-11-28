"""
Exploratory Data Analysis (EDA) & Visuals Generator
Generates statistical analyses and charts as specified in Sections 6, 12, 13, and 15:
- Descriptive statistics (overall, by Department, and by Job Role)
- Correlation Heatmap (Seaborn)
- Departmental Risk Bottlenecks & Dept-by-Role Heatmap
- Monthly Income vs Job Satisfaction Scatter
- Overtime and Tenure impacts
- Power BI structured data exports
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = r"C:\Users\shubu\.gemini\antigravity\scratch\hr-attrition-analytics"
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "cleaned_hr_data.csv")
FIG_DIR = os.path.join(BASE_DIR, "reports", "figures")
PBI_DIR = os.path.join(BASE_DIR, "data", "powerbi")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(PBI_DIR, exist_ok=True)

# Styling settings
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.titlesize": 15,
    "figure.titleweight": "bold"
})
PALETTE = {"No": "#2b5c8f", "Yes": "#d9534f"}


def run_eda():
    print("=" * 60)
    print("STARTING EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 60)

    df = pd.read_csv(DATA_PATH)
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns.")

    # 1. Descriptive Statistics
    print("\n--- Summary Statistics (Overall) ---")
    desc = df.describe().round(2)
    desc.to_csv(os.path.join(BASE_DIR, "reports", "descriptive_stats_overall.csv"))

    # Grouped stats by Department
    dept_stats = df.groupby("Department").agg({
        "MonthlyIncome": ["mean", "median", "std"],
        "Age": ["mean", "median"],
        "TotalWorkingYears": ["mean", "median"],
        "YearsAtCompany": ["mean", "median"],
        "DistanceFromHome": ["mean", "median"]
    }).round(2)
    dept_stats.to_csv(os.path.join(BASE_DIR, "reports", "descriptive_stats_department.csv"))

    # 2. Key Metrics Calculation
    total_headcount = len(df)
    departed = (df["Attrition"] == "Yes").sum()
    active = total_headcount - departed
    overall_attrition_rate = (departed / total_headcount) * 100
    avg_tenure = df["YearsAtCompany"].mean()
    avg_monthly_income = df["MonthlyIncome"].mean()

    kpi_summary = {
        "total_headcount": int(total_headcount),
        "active_employees": int(active),
        "departed_employees": int(departed),
        "attrition_rate_pct": round(overall_attrition_rate, 2),
        "avg_tenure_years": round(avg_tenure, 2),
        "avg_monthly_income": round(avg_monthly_income, 2),
        "industry_jolts_tech_baseline_pct": 13.5
    }
    with open(os.path.join(PBI_DIR, "powerbi_kpi_summary.json"), "w") as f:
        json.dump(kpi_summary, f, indent=4)
    print(f"Computed KPIs: Headcount={total_headcount}, Attrition Rate={overall_attrition_rate:.2f}%, Avg Tenure={avg_tenure:.1f} yrs")

    # 3. Figure 1: Correlation Heatmap (Section 12)
    corr_cols = [
        "Age", "DistanceFromHome", "JobSatisfaction", "EnvironmentSatisfaction",
        "WorkLifeBalance", "MonthlyIncome", "TotalWorkingYears", "YearsAtCompany",
        "YearsInCurrentRole", "YearsWithCurrManager"
    ]
    df_corr_calc = df[corr_cols].copy()
    df_corr_calc["Attrition_Num"] = (df["Attrition"] == "Yes").astype(int)

    plt.figure(figsize=(11, 8.5))
    corr = df_corr_calc.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    sns.heatmap(corr, mask=mask, cmap=cmap, vmax=0.8, vmin=-0.4, annot=True, fmt=".2f",
                square=True, linewidths=.5, cbar_kws={"shrink": .75})
    plt.title("Correlation Matrix of Numerical HR Attributes & Attrition", pad=15)
    plt.tight_layout()
    fig1_path = os.path.join(FIG_DIR, "correlation_matrix.png")
    plt.savefig(fig1_path, dpi=300)
    plt.close()
    print(f"Generated Figure 1: {fig1_path}")

    # 4. Figure 2: Department Attrition Bar Chart (Section 15 Page 2)
    plt.figure(figsize=(10, 5.5))
    dept_attr = df.groupby(["Department", "Attrition"]).size().unstack(fill_value=0)
    dept_rates = (dept_attr["Yes"] / dept_attr.sum(axis=1) * 100).sort_values(ascending=False)
    
    ax = dept_rates.plot(kind="bar", color="#d9534f", edgecolor="black", alpha=0.85, width=0.55)
    plt.title("Departmental Attrition Rate (%) Comparison", pad=12)
    plt.ylabel("Attrition Rate (%)")
    plt.xlabel("Department")
    plt.axhline(13.5, color="#2b5c8f", linestyle="--", linewidth=1.5, label="BLS/JOLTS Benchmark (13.5%)")
    plt.legend()
    for i, v in enumerate(dept_rates):
        ax.text(i, v + 0.6, f"{v:.1f}%", ha="center", fontweight="bold")
    plt.xticks(rotation=0)
    plt.tight_layout()
    fig2_path = os.path.join(FIG_DIR, "attrition_by_department.png")
    plt.savefig(fig2_path, dpi=300)
    plt.close()
    print(f"Generated Figure 2: {fig2_path}")

    # 5. Figure 3: Department x Job Role Risk Heatmap (Section 15 Page 2)
    pivot_risk = df.pivot_table(index="JobRole", columns="Department", values="Attrition",
                                aggfunc=lambda x: (x == "Yes").mean() * 100).fillna(0)
    plt.figure(figsize=(10, 7))
    sns.heatmap(pivot_risk, cmap="Reds", annot=True, fmt=".1f", linewidths=0.5, cbar_kws={"label": "Attrition Rate (%)"})
    plt.title("Department-by-Role Risk Heatmap (% Attrition)", pad=14)
    plt.ylabel("Job Role")
    plt.xlabel("Department")
    plt.tight_layout()
    fig3_path = os.path.join(FIG_DIR, "department_by_role_heatmap.png")
    plt.savefig(fig3_path, dpi=300)
    plt.close()
    print(f"Generated Figure 3: {fig3_path}")

    # 6. Figure 4: Monthly Income vs Job Satisfaction Scatter (Section 15 Page 3)
    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=df,
        x="MonthlyIncome",
        y="JobSatisfaction",
        hue="Attrition",
        palette=PALETTE,
        alpha=0.7,
        s=60,
        edgecolor="w",
        linewidth=0.5
    )
    plt.title("Predictive Drivers: Monthly Income vs Job Satisfaction", pad=12)
    plt.xlabel("Monthly Income ($)")
    plt.ylabel("Job Satisfaction Rating (1: Low to 4: Very High)")
    plt.yticks([1, 2, 3, 4], ["1 - Low", "2 - Medium", "3 - High", "4 - Very High"])
    plt.axvline(3500, color="gray", linestyle=":", label="Low Income Threshold ($3,500)")
    plt.legend(title="Attrition Outcome", loc="upper right")
    plt.tight_layout()
    fig4_path = os.path.join(FIG_DIR, "income_vs_satisfaction_scatter.png")
    plt.savefig(fig4_path, dpi=300)
    plt.close()
    print(f"Generated Figure 4: {fig4_path}")

    # 7. Figure 5: Overtime Impact Breakdown
    plt.figure(figsize=(8, 5))
    ot_df = df.groupby(["OverTime", "Attrition"]).size().unstack(fill_value=0)
    ot_rate = (ot_df["Yes"] / ot_df.sum(axis=1) * 100)
    ax = ot_rate.plot(kind="bar", color=["#2b5c8f", "#d9534f"], edgecolor="black", width=0.45)
    plt.title("Impact of Overtime Working on Employee Turnover Rate", pad=12)
    plt.ylabel("Attrition Rate (%)")
    plt.xlabel("Works Overtime?")
    plt.xticks([0, 1], ["No Overtime", "Works Overtime"], rotation=0)
    for i, v in enumerate(ot_rate):
        ax.text(i, v + 0.8, f"{v:.1f}%", ha="center", fontweight="bold")
    plt.tight_layout()
    fig5_path = os.path.join(FIG_DIR, "overtime_attrition_impact.png")
    plt.savefig(fig5_path, dpi=300)
    plt.close()
    print(f"Generated Figure 5: {fig5_path}")

    # 8. Export Power BI Ready Tables (Section 8.4 & 15)
    # Page 1 table: Overall Workforce Health
    pbi_p1 = df[[
        "Age", "Attrition", "Department", "Gender", "JobRole",
        "TotalWorkingYears", "YearsAtCompany", "WorkLifeBalance"
    ]].copy()
    pbi_p1["Attrition_Numeric"] = (pbi_p1["Attrition"] == "Yes").astype(int)
    pbi_p1.to_csv(os.path.join(PBI_DIR, "powerbi_workforce_health.csv"), index=False)

    # Page 2 table: Departmental Risk Bottlenecks
    pbi_p2 = df[[
        "Department", "JobRole", "OverTime", "Attrition", "DistanceFromHome",
        "EnvironmentSatisfaction", "JobSatisfaction"
    ]].copy()
    pbi_p2["Attrition_Numeric"] = (pbi_p2["Attrition"] == "Yes").astype(int)
    pbi_p2.to_csv(os.path.join(PBI_DIR, "powerbi_department_risk.csv"), index=False)

    # Page 3 table: Predictive Drivers Explorer
    pbi_p3 = df[[
        "MonthlyIncome", "JobSatisfaction", "Attrition", "PercentSalaryHike",
        "StockOptionLevel", "YearsSinceLastPromotion", "YearsWithCurrManager"
    ]].copy()
    pbi_p3["Attrition_Numeric"] = (pbi_p3["Attrition"] == "Yes").astype(int)
    pbi_p3.to_csv(os.path.join(PBI_DIR, "powerbi_predictive_drivers.csv"), index=False)

    print("Exported Power BI datasets to data/powerbi/")
    print("EDA completed successfully!")


if __name__ == "__main__":
    run_eda()
