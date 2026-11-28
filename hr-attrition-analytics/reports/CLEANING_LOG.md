# HR Analytics Pipeline - Data Cleaning & Preprocessing Log

Generated per Project Proposal Specifications (CRISP-DM Framework, Section 8.2 & 11).

## Pipeline Execution Steps

1. Initial raw record count: 1470 rows, 35 columns.
2. Null audit: 0 missing values detected.
3. Dropped zero-variance columns: ['EmployeeCount', 'StandardHours', 'Over18', 'EmployeeNumber']
4. Target variable 'Attrition' mapped: Yes -> 1, No -> 0.
5. Encoded nominal columns ['BusinessTravel', 'Department', 'EducationField', 'JobRole', 'MaritalStatus'] resulting in 44 features.
6. SMOTE applied: Training set balanced from 190 to 986 positive samples.

## Feature Summary (44 features)

- `Age`
- `DailyRate`
- `DistanceFromHome`
- `Education`
- `EnvironmentSatisfaction`
- `Gender`
- `HourlyRate`
- `JobInvolvement`
- `JobLevel`
- `JobSatisfaction`
- `MonthlyIncome`
- `MonthlyRate`
- `NumCompaniesWorked`
- `OverTime`
- `PercentSalaryHike`
- `PerformanceRating`
- `RelationshipSatisfaction`
- `StockOptionLevel`
- `TotalWorkingYears`
- `TrainingTimesLastYear`
- `WorkLifeBalance`
- `YearsAtCompany`
- `YearsInCurrentRole`
- `YearsSinceLastPromotion`
- `YearsWithCurrManager`
- `BusinessTravel_Travel_Frequently`
- `BusinessTravel_Travel_Rarely`
- `Department_Research & Development`
- `Department_Sales`
- `EducationField_Life Sciences`
- `EducationField_Marketing`
- `EducationField_Medical`
- `EducationField_Other`
- `EducationField_Technical Degree`
- `JobRole_Human Resources`
- `JobRole_Laboratory Technician`
- `JobRole_Manager`
- `JobRole_Manufacturing Director`
- `JobRole_Research Director`
- `JobRole_Research Scientist`
- `JobRole_Sales Executive`
- `JobRole_Sales Representative`
- `MaritalStatus_Married`
- `MaritalStatus_Single`
