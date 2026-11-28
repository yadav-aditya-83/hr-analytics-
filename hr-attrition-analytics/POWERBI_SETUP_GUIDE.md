# Power BI Dashboard Setup & DAX Formula Guide

**Project Title**: Design and Implementation of a Predictive Analytics and Business Intelligence Framework for Employee Attrition Assessment  
**Academic Affiliation**: ITM University Gwalior | Course: CSE0521 Data Science and Analytics  
**Submitted By**: Divyansh Pandey (BETN1CS24129) & Aditya Kumar Yadav (BETN1CS24140)  
**Supervisor**: Dr. Nidhi Dandotiya  

---

## 1. Overview & Data Import

This project provides ready-to-import CSV files structured specifically for Microsoft Power BI in `data/powerbi/`:
1. `powerbi_workforce_health.csv`: Sourced for **Page 1 (Workforce Health)**
2. `powerbi_department_risk.csv`: Sourced for **Page 2 (Departmental Risk Bottlenecks)**
3. `powerbi_predictive_drivers.csv`: Sourced for **Page 3 (Predictive Drivers Explorer)**
4. `model_test_predictions.csv`: Model test predictions with predicted risk tiers and probabilities
5. `streamed_employee_scores.csv`: Live streaming simulated data for auto-refresh testing

### How to Import into Power BI Desktop:
1. Open **Power BI Desktop**.
2. Click **Home > Get Data > Text/CSV**.
3. Select `powerbi_workforce_health.csv` from `data/powerbi/` and click **Load**.
4. Repeat for `powerbi_department_risk.csv` and `model_test_predictions.csv`.
5. Under **Model View**, ensure relationships (if any) link on `EmployeeID` or department names.

---

## 2. Core DAX Measures (Data Analysis Expressions)

Create a dedicated DAX Measures table by clicking **Modeling > New Measure** for each formula below:

### 1. Total Headcount
```dax
Total Headcount = COUNTROWS('powerbi_workforce_health')
```

### 2. Departed Count (Attrition Volume)
```dax
Departed Count = 
CALCULATE(
    COUNTROWS('powerbi_workforce_health'),
    'powerbi_workforce_health'[Attrition] = "Yes"
)
```

### 3. Active Headcount
```dax
Active Headcount = 
CALCULATE(
    COUNTROWS('powerbi_workforce_health'),
    'powerbi_workforce_health'[Attrition] = "No"
)
```

### 4. Attrition Rate (%)
```dax
Attrition Rate % = 
DIVIDE([Departed Count], [Total Headcount], 0) * 100
```

### 5. BLS Tech Baseline Target (JOLTS)
```dax
BLS Industry Baseline = 13.5
```

### 6. Variance vs. Industry Benchmark
```dax
Attrition Variance vs BLS = [Attrition Rate %] - [BLS Industry Baseline]
```

### 7. Average Tenure (Years)
```dax
Average Tenure Years = AVERAGE('powerbi_workforce_health'[YearsAtCompany])
```

### 8. High Risk Employee Count (ML Model Predictions)
```dax
High Risk Count = 
CALCULATE(
    COUNTROWS('model_test_predictions'),
    'model_test_predictions'[Risk_Category] = "High Risk"
)
```

---

## 3. Page-by-Page Visual Construction

### Page 1 — Overall Workforce Health
- **Left-hand Menu**: Insert shapes/buttons linking to Page 1, Page 2, Page 3.
- **Top Card Visuals**:
  - Card 1: `[Total Headcount]`
  - Card 2: `[Attrition Rate %]` (Format as `0.00%`, Conditional Formatting red if > 15%)
  - Card 3: `[Average Tenure Years]`
  - Card 4: `[Attrition Variance vs BLS]`
- **Donut Chart**:
  - Legend: `Attrition`
  - Values: `[Total Headcount]`
  - Colors: Active = `#1E40AF` (Navy Blue), Departed = `#EF4444` (Crimson)
- **Stacked Column Chart**:
  - X-Axis: `YearsAtCompany` (Binned: 0-1, 2-3, 4-5, 6-10, 10+)
  - Y-Axis: `[Total Headcount]`
  - Legend: `Attrition`

### Page 2 — Departmental Risk Bottlenecks
- **Clustered Bar Chart**:
  - Y-Axis: `Department`
  - X-Axis: `[Attrition Rate %]`
  - Constant Line: `13.5%` (BLS Benchmark threshold)
- **Matrix Visual (Heatmap)**:
  - Rows: `JobRole`
  - Columns: `Department`
  - Values: `[Attrition Rate %]`
  - Conditional Formatting: Background color gradient (Green `0%` -> Yellow `15%` -> Red `40%`)
- **Overtime Impact Visual**:
  - Clustered Column: X-Axis: `OverTime` (`Yes` vs `No`), Y-Axis: `[Attrition Rate %]`

### Page 3 — Predictive Drivers Explorer
- **Scatter Plot**:
  - X-Axis: `MonthlyIncome`
  - Y-Axis: `JobSatisfaction`
  - Legend: `Attrition`
  - Tooltips: `JobRole`, `Department`, `Age`
- **Bar Chart (Feature Importance)**:
  - Sourced from `reports/feature_importance_ranking.csv`
  - Y-Axis: `Feature`
  - X-Axis: `Importance`
- **Interactive Slicers**:
  - Slicer 1: `Department` (Dropdown)
  - Slicer 2: `JobRole` (Dropdown)
  - Slicer 3: `Risk_Category` (`Low Risk`, `Medium Risk`, `High Risk`)
