# 🏥 NHS A&E Performance Analysis & Admission Prediction

A full end-to-end data science project analysing NHS Accident & Emergency performance and predicting hospital admissions using machine learning.

---

## 📌 Project Overview

This project simulates a real-world data analyst/data scientist workflow applied to NHS A&E data. It covers the full pipeline — from data generation through SQL analysis, exploratory data analysis, feature engineering, and machine learning — producing actionable insights that could help NHS trusts improve patient flow and resource allocation.

**Core business questions answered:**
- Which hospitals and regions have the worst 4-hour breach rates?
- What patient characteristics drive hospital admission?
- Can we predict whether a patient will be admitted based on arrival data?
- How does triage category, age, and arrival mode affect outcomes?

## 🌐 Web App
A live interactive web app is included. Run `python3 app.py` and open `http://127.0.0.1:5000` in your browser to enter patient details and get a real-time admission prediction from the trained Random Forest model.


---

## 🗂️ Project Structure

```
nhs-ae-analysis/
│
├── data/
│   ├── ae_data.csv                  ← raw synthetic dataset (10,000 records)
│   └── ae_data_processed.csv        ← cleaned & feature-engineered dataset
│
├── sql/
│   └── queries.sql                  ← 12 business SQL queries
│
├── notebooks/
│   ├── 01_eda.ipynb                 ← exploratory data analysis
│   └── 02_modelling.ipynb           ← ML model building & evaluation
│
├── src/
│   ├── data_generator.py            ← generates the synthetic dataset
│   ├── preprocessing.py             ← cleaning & feature engineering
│   ├── model.py                     ← trains & saves the ML model
│   └── run_queries.py               ← runs SQL queries via SQLite
│
├── models/
│   └── admission_model.pkl          ← saved Random Forest model
│
├── outputs/                         ← all charts and query CSVs
├── requirements.txt
└── README.md
```

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python (pandas, numpy) | Data generation, cleaning, feature engineering |
| SQLite + SQL | 12 business analytical queries |
| scikit-learn | Logistic Regression & Random Forest models |
| Matplotlib + Seaborn | Data visualisation |
| Jupyter Notebooks | Interactive analysis & storytelling |
| pickle | Model serialisation |
| Git + GitHub | Version control |

---

## 📊 Key Results

### SQL Analysis
- **Manchester Royal Infirmary** has the highest 4-hour breach rate at 37.4%
- **Elderly patients** wait an average of 100.9 minutes — 32% longer than adults
- **Triage 1 patients** have a 90% admission rate vs 13% for Triage 5
- **Winter months** (Dec–Feb) show consistently higher wait times

### Machine Learning — Admission Prediction
| Model | AUC Score | Accuracy |
|-------|-----------|---------|
| Logistic Regression | 0.8037 | 73.3% |
| **Random Forest** | **0.8140** | **74.1%** |

**Top predictors of admission:**
1. Triage category
2. Age
3. High urgency flag
4. Chief complaint
5. Arrival mode

### Key Finding
> Triage category and patient age are the strongest predictors of hospital admission. A model like this could help NHS trusts **proactively allocate beds** before a patient is formally assessed, reducing corridor waits and improving outcomes.

---

## 🚀 How to Run

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/nhs-ae-analysis.git
cd nhs-ae-analysis

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate the dataset
python3 src/data_generator.py

# 4. Run SQL queries
python3 src/run_queries.py

# 5. Clean data & engineer features
python3 src/preprocessing.py

# 6. Train the ML model
cd src && python3 model.py && cd ..

# 7. Open notebooks for full analysis
jupyter notebook
```

---

## 📋 SQL Queries Included

1. Overview headline metrics
2. Performance by hospital
3. Performance by region
4. Annual trend (2021–2024)
5. Busiest days of the week
6. Triage category breakdown
7. Age group analysis
8. Arrival mode outcomes
9. Top 10 chief complaints
10. High risk patient cohort
11. 4-hour breach by department
12. Monthly seasonality

---

## 📁 Data Note

The dataset is synthetically generated to mirror realistic NHS England A&E patterns based on publicly available NHS statistics. It is not real patient data. All hospital names are real NHS trusts used for illustrative purposes only.

## 🚀 How to Run

### 1. Clone the repo
```bash
git clone https://github.com/hamza8158/nhs-ae-analysis.git
cd nhs-ae-analysis
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Generate the dataset
```bash
python3 src/data_generator.py
```

### 4. Run SQL queries
```bash
python3 src/run_queries.py
```

### 5. Train the ML model
```bash
cd src && python3 model.py && cd ..
```

### 6. Launch the Web App
```bash
python3 app.py
```

Then open your browser and go to: http://127.0.0.1:5000

You will see the NHS A&E Admission Predictor web app. Enter patient details such as age, triage category, arrival mode, and chief complaint — the model will instantly predict whether the patient is likely to be admitted and show the probability score and risk level.

### 7. Open the Jupyter Notebooks (optional)
```bash
jupyter notebook
```
Open `notebooks/01_eda.ipynb` for the full exploratory analysis and `notebooks/02_modelling.ipynb` for the machine learning walkthrough.
---

## 👤 Author

**Hamza Khan** — MSc Data Science, Nottingham Trent University
📧 hamzuuk8158@gmail.com | 📍 Nottingham, UK
🔗 [LinkedIn](https://linkedin.com/in/hamza81158 | [GitHub](https://github.com/Hamza8158