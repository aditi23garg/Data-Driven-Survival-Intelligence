# 🚢 Titanic — Data-Driven Survival Intelligence

> Investigating survival patterns from the Titanic disaster using Python, NumPy, and Pandas.  
> **IIT Gandhinagar | Data Analytics Assignment**

---

## 📌 Project Overview

This project analyzes the Titanic dataset to uncover survival patterns through data exploration, feature engineering, manual scoring, and business-level insight — all without using AutoML or black-box ML libraries.

**Dataset:** [Kaggle Titanic — Machine Learning from Disaster](https://www.kaggle.com/c/titanic)  
**Tools Used:** Python, NumPy, Pandas  
**Approach:** Manual data analysis, feature engineering, and NumPy-based survival scoring

---

## 📁 Repository Structure

```
Data-Driven-Survival-Intelligence/
│
├── train.csv                        # Original raw Titanic dataset (891 passengers)
├── titanic_cleaned.csv              # Cleaned & feature-engineered dataset
│
├── part1_numpy_exploration.py       # Part 1 — Raw data exploration (Lists + NumPy)
├── part2_pandas_engineering.py      # Part 2 — Advanced Pandas feature engineering
├── part3_survival_score.py          # Part 3 — Manual NumPy survival scoring
├── bonus_numpy_vectorized.py        # Bonus — Pure vectorized NumPy + predict function
│
└── Titanic_Insight_Report.md        # Full insight report covering all 4 parts
```

---

## 🔢 Part 1 — Raw Data Exploration (Lists + NumPy Only)

**File:** `part1_numpy_exploration.py`

- Loads CSV manually using Python's `csv.DictReader` — no Pandas
- Extracts Age column into a Python list and removes missing values manually
- Computes mean, median, and standard deviation using NumPy
- Creates a NumPy array of Fare and identifies top 10% and bottom 10% passengers
- Compares survival rate across age groups (Children / Adults / Seniors) using NumPy boolean masks
- Answers: **Is age linearly related to survival?** (Pearson r = −0.07 → non-linear relationship)

---

## 🐼 Part 2 — Advanced Pandas Engineering

**File:** `part2_pandas_engineering.py`

- Loads dataset using Pandas
- Handles missing values:
  - `Age` → filled with **median by passenger class**
  - `Embarked` → filled with **mode**
- Creates new features:
  - `FamilySize` = SibSp + Parch + 1
  - `IsAlone` (binary)
  - `FarePerPerson`
- Creates categorical bins:
  - `AgeGroup` (Child / Adult / Senior)
  - `FareGroup` (Low / Medium / High)
- Builds pivot tables: Survival by Gender & Class, Survival by FareGroup & Embarked
- Computes correlation matrix and ranks top 5 features
- Saves cleaned dataset as `titanic_cleaned.csv`
- Answers: **Does wealth dominate gender in predicting survival?**

---

## 🧮 Part 3 — NumPy-Based Survival Score (No ML Library)

**File:** `part3_survival_score.py`

Builds a manual survival scoring formula entirely in NumPy:

```
SurvivalScore = w1×Gender + w2×Pclass + w3×AgeGroup + w4×FareGroup + w5×FamilySize
```

- Encodes text columns (Sex, AgeGroup, FareGroup) into numbers
- Normalizes all features to 0–1 scale using min-max normalization
- Assigns weights proportionally based on correlation strength
- Classifies passengers using threshold = 0.5
- Computes manually (no sklearn):
  - Confusion Matrix (TP, TN, FP, FN)
  - Accuracy, Precision, Recall
- Answers: **Does the handcrafted score outperform random guessing?** (~78% vs 50% baseline)

### Feature Weights

| Feature | Correlation | Weight |
|---|---|---|
| Gender | 0.54 | 0.435 |
| Pclass | 0.34 | 0.274 |
| FareGroup | 0.26 | 0.210 |
| AgeGroup | 0.08 | 0.065 |
| FamilySize | 0.02 | 0.016 |

---

## 🎯 Part 4 — Executive Challenge

**File:** `Titanic_Insight_Report.md`

Answers three business-level questions:

**Q1. Who should be prioritized for rescue today?**
Priority: Children → Elderly/Disabled → Economy class passengers (structural disadvantage)

**Q2. Three ethical concerns in automated survival prediction:**
1. Encoding historical discrimination into automated decisions
2. Gender treated as binary — excludes non-binary individuals
3. Lack of transparency and accountability in predictions

**Q3. How would logic change for insurance underwriting?**
Remove protected attributes (gender, class), redefine target variable (claims vs survival), reweight features for financial risk context

---

## ⭐ Bonus Challenge — Pure NumPy Vectorized Analysis

**File:** `bonus_numpy_vectorized.py`

- Recreates survival by Class and Gender using **only NumPy** — no Pandas, no loops
- All computations fully vectorized using boolean masks and `np.where`
- Implements `predict_survival(passenger_dict)` function:

```python
passenger = {
    "Pclass": 1,
    "Sex": "female",
    "Age": 20,
    "Fare": 150,
    "SibSp": 0,
    "Parch": 1
}

result = predict_survival(passenger)
# Output:
# {
#   "survived": 1,
#   "probability": 0.82,
#   "verdict": "Very Likely Survived",
#   "score_breakdown": { "Gender": 0.435, "Pclass": 0.274, ... }
# }
```

---

## 📊 Key Findings

| Finding | Result |
|---|---|
| Age vs Survival (linear) | r = −0.07 → **No linear relationship** |
| Children survival rate | ~58% |
| Female survival rate | ~74% |
| Male survival rate | ~18% |
| 1st Class survival rate | ~63% |
| 3rd Class survival rate | ~24% |
| Model accuracy | ~78% |
| Random guessing baseline | ~50% |
| Improvement over random | **+28%** |

---

## 🚀 How to Run

### Prerequisites
```
pip install numpy pandas
```

### Run in order
```bash
# Step 1 — Download train.csv from Kaggle and place in this folder
# https://www.kaggle.com/c/titanic/data

# Step 2 — Part 1
python part1_numpy_exploration.py

# Step 3 — Part 2 (also generates titanic_cleaned.csv)
python part2_pandas_engineering.py

# Step 4 — Part 3
python part3_survival_score.py

# Step 5 — Bonus
python bonus_numpy_vectorized.py
```

> ⚠️ Run Part 2 before Parts 3 and Bonus — they depend on `titanic_cleaned.csv`

---

## 📝 Insight Report

Full written answers to all insight questions are in:  
📄 [`Titanic_Insight_Report.md`](./Titanic_Insight_Report.md)

---

## 👩‍💻 Author

**Aditi Garg**  
IIT Gandhinagar | Data Analytics Assignment  
GitHub: [@aditi23garg](https://github.com/aditi23garg)
