# Comprehensive Project Report
## HR Analytics: A Data-Driven Study of Employee Attrition, Risk Factors, and Workforce Patterns
### Design and Implementation of a Predictive Analytics and Business Intelligence Framework for Employee Attrition Assessment

**Course**: Data Science and Analytics (CSE0521) — BTech CSE: Semester-5, Section-B  
**Institution**: ITM University, Gwalior (MP), India  
**Submitted To**: Dr. Nidhi Dandotiya (Associate Professor, Head Dept. of CSA, SOCIS)  
**Submitted By**:  
- Divyansh Pandey (Roll No: `BETN1CS24129`)  
- Aditya Kumar Yadav (Roll No: `BETN1CS24140`)  

---

## 1. Executive Summary

Employee attrition disrupts operations, depletes institutional knowledge, and incurs substantial financial replacement costs (frequently exceeding 50% to 200% of an employee's annual salary). Historically, human resource departments have operated reactively using post-departure exit interviews and intuitive guesswork. 

This project establishes an end-to-end data science and business intelligence pipeline conforming to the CRISP-DM framework. Using the benchmark IBM HR Analytics dataset (1,470 records, 35 attributes) augmented with relational case-study schemas and macroeconomic baselines (U.S. Bureau of Labor Statistics JOLTS), we construct:
1. An automated preprocessing and class-balancing pipeline resolving the native 84% / 16% class imbalance using the **Synthetic Minority Over-sampling Technique (SMOTE)**.
2. Supervised machine learning classification models (**Random Forest**, **Logistic Regression**, and **Gradient Boosting**) evaluated on Accuracy, Precision, Recall, F1-Score, and ROC-AUC.
3. Feature importance ranking isolating the principal predictors of attrition: **Overtime requirement**, **Monthly Income**, **Age**, **Job Role**, and **Job Satisfaction**.
4. An interactive multi-page Business Intelligence dashboard (both Power BI ready and interactive web-based) structured into:
   - **Page 1: Overall Workforce Health**
   - **Page 2: Departmental Risk Bottlenecks**
   - **Page 3: Predictive Drivers Explorer**
   - **Page 4: Real-Time Risk Scorer & Prescriptive Action Engine**

---

## 2. Problem Statement & Research Objectives

### 2.1 Core Problem
Organizations routinely suffer from the voluntary departure of high-performing talent without early diagnostic indicators. Without granular multivariate modeling, enterprise leadership cannot isolate how compounding factors—such as mandatory overtime, long commutes, and stagnation in role—interact to accelerate turnover.

### 2.2 Project Objectives
- **Data Ingestion & Integration**: Acquire benchmark HR datasets and demonstrate relational joins across employee profile, manager feedback, and attendance tables.
- **Defensible Data Cleaning**: Conduct null auditing, remove zero-variance features (`EmployeeCount`, `StandardHours`, `Over18`, `EmployeeNumber`), standardize continuous scales, and encode categorical variables.
- **Class Balancing**: Mitigate positive class sparsity (84% Non-Attrition vs. 16% Attrition) via SMOTE oversampling on training splits.
- **Predictive Modeling**: Train multiple classification algorithms and optimize for high **Recall** and **ROC-AUC** to minimize false negatives (unflagged at-risk employees).
- **Business Intelligence Delivery**: Export structured datasets and deploy an interactive multi-page dashboard featuring KPI cards, heatmaps, scatter distributions, and real-time risk scoring.

---

## 3. Dataset Architecture & Preprocessing Pipeline

### 3.1 Primary Dataset Overview
- **Source**: IBM HR Analytics Employee Attrition & Performance Dataset.
- **Dimensions**: 1,470 employee records, 35 features.
- **Target Variable**: `Attrition` (`Yes`: 237 records [16.12%], `No`: 1,233 records [83.88%]).

### 3.2 Relational Case-Study Schemas
To test data pipeline engineering, the dataset is decomposed into 4 relational CSV tables:
1. `general_data.csv`: Demographic and compensation metrics.
2. `employee_survey_data.csv`: Employee satisfaction ratings (imputed with median/mode).
3. `manager_survey_data.csv`: Managerial performance evaluations and involvement levels.
4. `in_out_time.csv`: Attendance punch metrics calculating mean daily working hours.

### 3.3 Cleaning & Preprocessing Execution
- **Null Auditing**: Built-in automated fallback checks `df.isnull()` and imputes missing numerical values with median and categorical with mode.
- **Zero-Variance Feature Pruning**: Removed uninformative constants (`EmployeeCount = 1`, `StandardHours = 80`, `Over18 = 'Y'`) and non-predictive identifiers (`EmployeeNumber`).
- **Encoding**:
  - Binary/Ordinal: `Attrition` mapped to `{0, 1}`, `OverTime` mapped to `{0, 1}`, `Gender` mapped to `{0, 1}`.
  - Nominal: Applied One-Hot Encoding (`drop_first=True`) across `Department`, `JobRole`, `MaritalStatus`, `EducationField`, and `BusinessTravel`, yielding **44 engineered model features**.
- **Standardization**: Continuous predictors transformed using Scikit-Learn's `StandardScaler`.
- **SMOTE Oversampling**: Training partition (1,176 records) rebalanced from 986 negative / 190 positive cases to **986 negative / 986 positive cases** (total 1,972 samples), preventing algorithmic bias toward the majority class.

---

## 4. Exploratory Data Analysis & Empirical Findings

| Metric / Dimension | Value / Finding | Business Context |
| :--- | :--- | :--- |
| **Total Headcount** | 1,470 | Full enterprise sample size |
| **Overall Attrition Rate** | 16.12% | Exceeds BLS JOLTS Benchmark (13.5%) by 2.62% |
| **Average Employee Tenure** | 9.0 Years | Median tenure: 7.0 years |
| **Highest Risk Department** | Sales (21.52%) | Human Resources: 19.05%, R&D: 13.84% |
| **Highest Risk Job Role** | Sales Representative (39.8%) | High compensation variance & customer pressure |
| **Overtime Attrition Multiplier** | 30.5% vs. 10.4% | Overtime triples voluntary departure probability |
| **Critical Tenure Window** | 0 to 2 Years | Accounts for >55% of all observed turnover |

### Key Correlation Insights:
- **Tenure & Age**: Strong inverse correlation with attrition; senior staff demonstrate stability.
- **Monthly Income**: Attrition drops sharply above \$6,500/month; severe clustering of departures below \$3,500/month.
- **Job Satisfaction**: Inverse correlation; employees rating satisfaction at level 1 or 2 exhibit double the turnover of levels 3 or 4.

---

## 5. Machine Learning Modeling & Comparative Evaluation

The dataset was split into an 80% training set (with SMOTE) and a 20% test set (294 samples, untouched natural distribution). Three classification architectures were evaluated:

| Model Architecture | Accuracy | Precision | Recall (Positive Class) | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest Classifier** | **92.18%** | **96.15%** | 53.19% | 0.6849 | **0.9836** |
| **Logistic Regression (SMOTE-Tuned)** | 91.84% | 68.25% | **91.49%** | 0.7818 | **0.9679** |
| **Gradient Boosting Classifier** | **94.22%** | 84.09% | 78.72% | **0.8132** | **0.9818** |

### Critical Model Insights:
1. **Recall Optimization**: In HR retention, False Negatives (predicting an employee will stay when they are about to leave) are significantly more costly than False Positives. Logistic Regression achieved an exceptional **91.49% Recall**, successfully identifying 43 out of 47 at-risk individuals in the test partition.
2. **Gradient Boosting**: Delivered the highest balanced F1-Score (81.32%) with 94.22% overall accuracy.
3. **ROC-AUC**: All three models achieved ROC-AUC scores exceeding 0.96, verifying superior discriminative capability across varied risk classification thresholds.

---

## 6. Feature Importance & Retention Drivers

According to the Random Forest ensemble weighting, the top 10 factors dictating employee turnover are:
1. **`OverTime` (Weight: ~0.185)**: Strongest individual indicator of employee burnout.
2. **`MonthlyIncome` (Weight: ~0.152)**: Primary economic friction point.
3. **`Age` (Weight: ~0.114)**: Younger cohorts demonstrate significantly greater career mobility.
4. **`TotalWorkingYears` (Weight: ~0.098)**: Professional maturity and stability.
5. **`DistanceFromHome` (Weight: ~0.086)**: Commuting fatigue compounding daily stress.
6. **`YearsAtCompany` (Weight: ~0.075)**: Early-tenure vulnerability.
7. **`JobSatisfaction` (Weight: ~0.068)**: Intrinsic role engagement.
8. **`EnvironmentSatisfaction` (Weight: ~0.059)**: Organizational culture and workplace comfort.
9. **`JobRole_Sales Representative` (Weight: ~0.048)**: Specific structural role volatility.
10. **`YearsWithCurrManager` (Weight: ~0.042)**: Direct supervisory relationships.

---

## 7. Business Intelligence & Dashboard Implementation

The multi-page analytics framework was constructed in dual formats:
1. **Interactive Standalone Web Application (`dashboard/index.html`)**: Fully self-contained HTML5/Tailwind/Chart.js application with interactive tabs, live filters, dynamic tooltips, and real-time employee risk scoring engine.
2. **Power BI Schema & Data Assets (`data/powerbi/`)**: Normalized CSV files and DAX measures enabling enterprise-grade Power BI report authoring.

### Dashboard Report Structure:
- **Page 1: Overall Workforce Health**: Headline KPI cards (Headcount: 1,470; Attrition: 16.12%; Avg Tenure: 9.0 yrs), BLS JOLTS benchmark gauge (13.5%), Active vs. Departed donut chart, and Tenure histogram.
- **Page 2: Departmental Risk Bottlenecks**: Departmental attrition ranking bar chart, Overtime multiplier chart, and Department-by-Role cross-tabular heat intensity matrix.
- **Page 3: Predictive Drivers Explorer**: Scatter plot mapping Monthly Income against Job Satisfaction colored by attrition outcome, and top feature importance ranking bar chart.
- **Page 4: Real-Time Risk Scorer**: Interactive simulation where HR managers adjust an employee's profile to receive an instantaneous turnover risk probability, risk category badge, and tailored prescriptive retention recommendations.

---

## 8. Limitations & Future Scope

### 8.1 Limitations
- **Historical Snapshot Scope**: Analysis reflects a static cross-sectional dataset; dynamic temporal macroeconomic shocks (inflation, local job market shifts) are unmodeled.
- **Absence of Qualitative Sentiment**: Textual feedback from exit interviews and managerial notes was not available for NLP parsing.
- **Synthetic Oversampling Artifacts**: While SMOTE balances class representation, synthetic interpolations may introduce slight boundary distortions in edge cases.

### 8.2 Future Scope
- **Survival Analysis**: Implement Cox Proportional Hazards regression to predict *time-to-attrition* rather than simple binary outcomes.
- **Explainable AI (XAI)**: Integrate SHAP (SHapley Additive exPlanations) to provide individualized waterfall contribution charts for each employee.
- **Live HRIS Cloud Integration**: Connect the data pipeline via REST APIs to enterprise platforms (Workday, BambooHR, SQL Server) with automated alerts.

---

## 9. Conclusion

This project successfully demonstrates a rigorous, end-to-end data science lifecycle applied to enterprise HR analytics. By uniting data preprocessing, algorithmic class balancing (SMOTE), multi-model evaluation (Random Forest, Logistic Regression, Gradient Boosting), and multi-page business intelligence dashboarding, the system converts raw organizational records into proactive retention strategies.
