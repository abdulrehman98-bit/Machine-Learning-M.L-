<div align="center">

# 🎓 Student Mental Health Score Predictor

**An end-to-end machine learning project: a trained regression model, a FastAPI backend and a web front-end that predicts a student's mental health score from their social media habits, study time, sleep, physical activity and stress level.**

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-Validation-E92063?logo=pydantic&logoColor=white)
![HTML](https://img.shields.io/badge/Front--end-HTML%20%7C%20CSS%20%7C%20JS-E34F26?logo=html5&logoColor=white)
![Task](https://img.shields.io/badge/Task-Regression-2E5597)
![R2](https://img.shields.io/badge/Test%20R%C2%B2-0.878-brightgreen)

</div>

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Repository Files](#-repository-files)
- [How It All Fits Together](#-how-it-all-fits-together)
- [Dataset](#-dataset)
- [Machine Learning Workflow](#-machine-learning-workflow)
- [Key Insights from the Data](#-key-insights-from-the-data)
- [Data Preparation Details](#-data-preparation-details)
- [Models and Results](#-models-and-results)
- [Backend: FastAPI](#-backend-fastapi)
- [Front-end](#-front-end)
- [Problems Faced and Fixes](#-problems-faced-and-fixes)
- [Tech Stack](#-tech-stack)
- [Getting Started](#-getting-started)
- [Limitations](#-limitations)
- [Future Work](#-future-work)
- [What I Learned](#-what-i-learned)
- [Author](#-author)

---

## 🔎 Overview

Students spend a large part of their day on social media. This project asks a simple question:

> **Can a student's mental health score be predicted from their daily habits?**

The target, `Mental_Health_Score`, is a number from about 3 to 10, so this is a **regression** problem. The project has three parts:

1. 📓 **A notebook** that explores the data, cleans it, builds preprocessing pipelines, compares models and saves the best one.
2. ⚙️ **A FastAPI backend** that loads the saved pipeline, validates the input and serves predictions.
3. 🖥️ **A web front-end** where anyone can enter a student's details and see the predicted score on a gauge.

### 🏆 Result at a Glance

| Metric | Value |
|--------|-------|
| Final model | Random Forest (default settings) inside a scikit-learn `Pipeline` |
| Test R² | **0.878** |
| Mean absolute error | **0.35** score points |
| Improvement over baseline | R² from 0.740 to 0.878 |
| Serving | FastAPI `POST /predict` with Pydantic validation |

---

## 📁 Repository Files

| File | Description |
|------|-------------|
| `README.md` | This file |
| `Student Social Media And Mental Health Impact.csv` | The dataset (5,000 students, 13 columns) |
| `main_project.ipynb` | The notebook: EDA, cleaning, preprocessing, modelling and saving the model |
| `main.py` | The FastAPI backend |
| `index.html` | The front-end (a single file: HTML, CSS and JavaScript) |

> Running the notebook creates one more file, `Mental_Health_Model.pkl`, the saved pipeline. `main.py` needs this file in the same folder.

---

## 🧩 How It All Fits Together

```mermaid
flowchart LR
    U[👤 User] --> F[🖥️ index.html<br/>front-end form]
    F -- "POST /predict (JSON)" --> A[⚙️ FastAPI<br/>main.py]
    A --> V[Pydantic<br/>validation]
    V --> G[Group country<br/>top 10 + Other]
    G --> M[(🤖 Mental_Health_Model.pkl<br/>preprocessing + Random Forest)]
    M --> R[Predicted score]
    R -- "JSON response" --> F
```

The saved file is the **whole pipeline**, not just the model. So the API only has to build a one-row table of raw values. Scaling, encoding and prediction all happen inside the pipeline, exactly as they did in training.

---

## 📊 Dataset

**5,000 students, 13 columns, no missing values.**

| Group | Columns | Notes |
|-------|---------|-------|
| 👤 Demographics | `Age`, `Gender`, `Country`, `Academic_Level` | Country has 111 unique values |
| 📱 Platform usage | `Avg_Daily_Usage_Hours`, `Daily_Unlocks`, `Most_Used_Platform`, `Purpose_Of_Use` | Instagram (1,130) and TikTok (918) are most common |
| 🌙 Lifestyle | `Study_Hours`, `Sleep_Hours_Per_Night`, `Physical_Activity_Hours` | Physical activity had a minimum of -0.4 |
| 😰 Stress | `Stress_Level` | Low, Medium, High, Very High |
| 🎯 **Target** | **`Mental_Health_Score`** | Continuous, about 3 to 10 |

---

## 🔄 Machine Learning Workflow

```mermaid
flowchart LR
    A[Load data] --> B[Inspect and EDA]
    B --> C[Clean data]
    C --> D[Feature engineering]
    D --> E[Train-test split]
    E --> F[Preprocessing pipeline]
    F --> G[Train models]
    G --> H[Tune Random Forest]
    H --> I[Evaluate and compare]
    I --> J[Save pipeline]
    J --> K[Serve with FastAPI]
```

<details>
<summary><b>Click to see all steps in detail</b></summary>

1. **Load and inspect** the data: shape, first rows, missing values, duplicates, data types and summary statistics
2. **Explore** it with six plots: target distribution, correlation heatmap, stress level, usage hours, sleep and platform
3. **Check outliers** with the IQR rule
4. **Clean the data**: remove 2 duplicate rows and clip negative `Physical_Activity_Hours` to 0
5. **Check skewness** and apply a `log1p` transform to `Study_Hours`
6. **Group `Country`** from 111 values to 11 (top 10 plus "Other")
7. **Choose encodings**: ordinal for `Stress_Level`, one-hot for the other categorical columns
8. **Split** the data 70% training and 30% testing, before any preprocessing is fitted
9. **Build the preprocessing** with `ColumnTransformer` and chain it with the model in a `Pipeline`
10. **Train** Linear Regression, a default Random Forest and a tuned Random Forest
11. **Evaluate** with R², MAE and RMSE
12. **Save** the full pipeline with `joblib`
13. **Serve** the saved pipeline with FastAPI and connect a front-end

</details>

---

## 💡 Key Insights from the Data

Correlation of each numeric feature with `Mental_Health_Score`:

| Feature | Correlation | Meaning |
|---------|-------------|---------|
| `Avg_Daily_Usage_Hours` | **-0.82** | More daily usage goes with a lower score |
| `Daily_Unlocks` | **-0.79** | More phone unlocks goes with a lower score |
| `Sleep_Hours_Per_Night` | **+0.77** | More sleep goes with a higher score |
| `Study_Hours` | **+0.75** | More study time goes with a higher score |
| `Physical_Activity_Hours` | +0.52 | More activity goes with a higher score |
| `Age` | +0.10 | Almost no relationship |

- The score falls **step by step** as stress level rises from Low to Very High.
- `Avg_Daily_Usage_Hours` and `Daily_Unlocks` are almost the same signal (correlation **0.96**).
- The most used platforms are Instagram, TikTok and Facebook. LINE, VKontakte, KakaoTalk and WeChat each have 50 students or fewer.

---

## 🧹 Data Preparation Details

### Cleaning

| Issue | Evidence | Fix |
|-------|----------|-----|
| Duplicate rows | `df.duplicated().sum()` returned 2 | `drop_duplicates()` |
| Negative physical activity | Minimum of -0.4 hours, 22 IQR outliers | `clip(lower=0)` instead of dropping the rows |

### Feature engineering

`Country` has 111 unique values. One-hot encoding all of them would add over 100 mostly empty columns, and dropping it would lose useful information. So the top 10 countries were kept and the rest were grouped as `Other`, giving 11 categories in a new `Grouped_country` column. The API repeats this grouping before it calls the model.

### Preprocessing with `ColumnTransformer`

| Column type | Columns | Treatment |
|-------------|---------|-----------|
| Skewed numeric | `Study_Hours` | `log1p`, then `StandardScaler` |
| Other numeric | `Age`, `Avg_Daily_Usage_Hours`, `Daily_Unlocks`, `Physical_Activity_Hours`, `Sleep_Hours_Per_Night` | `StandardScaler` |
| Ordinal | `Stress_Level` | `OrdinalEncoder` (Low < Medium < High < Very High) |
| Nominal | `Gender`, `Academic_Level`, `Most_Used_Platform`, `Purpose_Of_Use`, `Grouped_country` | `OneHotEncoder` (`handle_unknown='ignore'`) |

Everything is inside a `Pipeline`, so scalers and encoders are fitted on the training data only. This prevents data leakage.

---

## 🤖 Models and Results

Three models were compared on the same 30% test set.

| Model | Test R² | Training R² | MAE | RMSE |
|-------|---------|-------------|-----|------|
| Linear Regression (baseline) | 0.7398 | 0.7237 | 0.5362 | 0.6760 |
| **Random Forest (default)** ⭐ | **0.8776** | 0.9808 | **0.3472** | **0.4637** |
| Random Forest (tuned) | 0.8650 | 0.9547 | 0.3689 | 0.4869 |

### What the results show

- **Random Forest beats the baseline.** Test R² rises from 0.74 to 0.88 and the average error drops from 0.54 to 0.35 score points.
- **Tuning reduced overfitting but did not improve the test score.** The gap between training and test R² shrank from 0.103 to 0.090, yet the default model still scored best on the test set. So the default model is the one saved and served.

### Tuning setup

`RandomizedSearchCV` with 15 random combinations, 5-fold cross-validation and R² scoring.

| Parameter | Search space | Best value |
|-----------|--------------|------------|
| `n_estimators` | 100, 200, 300 | 200 |
| `max_depth` | 5, 10, 15 | 15 |
| `min_samples_split` | 2, 5, 10 | 5 |
| `min_samples_leaf` | 1, 2, 4 | 2 |

### Metrics explained

| Metric | What it tells you |
|--------|-------------------|
| **R²** | How much of the variation in scores the model explains (0 = useless, 1 = perfect) |
| **MAE** | Average prediction error, in score points |
| **RMSE** | Like MAE, but punishes big mistakes more |

---

## ⚙️ Backend: FastAPI

`main.py` loads `Mental_Health_Model.pkl` once at startup and exposes two routes.

| Method | Route | Purpose |
|--------|-------|---------|
| `GET` | `/` | Welcome message, also used by the front-end to check the API is running |
| `POST` | `/predict` | Takes a student's details and returns the predicted score |
| `GET` | `/docs` | Interactive Swagger page (built into FastAPI) where you can test `/predict` |

### Request body

The input is validated with a Pydantic model. Invalid values are rejected with a `422` error that names the field.

| Field | Type | Allowed values |
|-------|------|----------------|
| `age` | integer | 10 to 100 |
| `gender` | text | `Male`, `Female` |
| `country` | text | Any text. Countries outside the top 10 are grouped as `Other` |
| `academic_level` | text | `Undergraduate`, `Graduate`, `High School` |
| `most_used_platform` | text | `Facebook`, `LinkedIn`, `Instagram`, `Snapchat`, `Twitter`, `YouTube`, `TikTok`, `LINE`, `KakaoTalk`, `VKontakte`, `WhatsApp`, `WeChat` |
| `purpose_of_use` | text | `Networking`, `Education`, `Entertainment`, `News` |
| `avg_daily_usage_hours` | number | 0 to 24 |
| `daily_unlocks` | integer | 0 or more |
| `study_hours` | number | 0 to 24 |
| `physical_activity_hours` | number | 0 to 24 |
| `sleep_hours_per_night` | number | 0 to 24 |
| `stress_level` | text | `Low`, `Medium`, `High`, `Very High` |

### Example request

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 21,
    "gender": "Female",
    "country": "India",
    "academic_level": "Undergraduate",
    "most_used_platform": "Instagram",
    "purpose_of_use": "Entertainment",
    "avg_daily_usage_hours": 5.0,
    "daily_unlocks": 170,
    "study_hours": 3.0,
    "physical_activity_hours": 1.7,
    "sleep_hours_per_night": 6.6,
    "stress_level": "Medium"
  }'
```

### Response

```json
{
  "predicted_mental_health_score": 6.5
}
```

The number above is only an example of the format. The score is a float rounded to 2 decimals.

### What happens inside `/predict`

1. Pydantic checks every field.
2. The country is mapped to `Grouped_country`: kept if it is in the top 10 list, otherwise `Other`.
3. A one-row `DataFrame` is built using the same column names as in training.
4. `model.predict()` runs the whole pipeline and the rounded score is returned.

CORS is enabled for all origins, so the front-end can call the API from a local file.

---

## 🖥️ Front-end

`index.html` is a single file with no build step.

- A form with a field for every input the API needs: dropdowns, sliders with number boxes for hours, and four buttons for stress level
- A **gauge from 0 to 10** that shows the predicted score, coloured by range, with a short note
- A **connection indicator** that shows whether the API is reachable, and an editable API address (default `http://127.0.0.1:8000`)
- Clear error messages: a hint to start the server when the API is off, and a field-by-field list when the API rejects a value
- Light and dark mode, and a layout that works on phones

> The score ranges are: below 5 lower, 5 to 7 middle, 7 and above higher. These cut-offs are for display only and can be changed in the `show()` function.

---

## 🛠️ Problems Faced and Fixes

| # | Problem | Fix |
|---|---------|-----|
| 1 | Negative `Physical_Activity_Hours` (minimum -0.4) | Clipped to 0 so the rest of each row was kept |
| 2 | 2 duplicate rows | Removed with `drop_duplicates()` |
| 3 | `Study_Hours` was the most skewed column (0.436) | `log1p` transform plus scaling |
| 4 | `Country` had 111 unique values | Grouped into the top 10 plus `Other` |
| 5 | Ordered and unordered categories need different encoding | Ordinal for `Stress_Level`, one-hot for the rest |
| 6 | Risk of data leakage | Split first, with all preprocessing inside a `Pipeline` |
| 7 | Default Random Forest overfit (training R² 0.98, test R² 0.88) | Tuned with `RandomizedSearchCV`; the gap shrank |
| 8 | Tuning parameters must be prefixed with the step name | Used `random forest__` to match the pipeline step |
| 9 | `Avg_Daily_Usage_Hours` and `Daily_Unlocks` are 0.96 correlated | Kept both and used Random Forest, which handles it well |
| 10 | Saved pickle may not load after a scikit-learn upgrade (1.6.1 to 1.9.0) | Restart the runtime and load with the same version used to train |
| 11 | The API must prepare input exactly like the training data | Saved the whole pipeline and rebuilt the same column names and `Grouped_country` in the API |
| 12 | Browser could not call the API from a different origin | Enabled CORS in FastAPI |

---

## 🧰 Tech Stack

| Purpose | Tools |
|---------|-------|
| Language | Python 3, JavaScript |
| Data handling | NumPy, pandas |
| Visualization | Matplotlib, Seaborn |
| Modelling | scikit-learn (`Pipeline`, `ColumnTransformer`, `LinearRegression`, `RandomForestRegressor`, `RandomizedSearchCV`) |
| Saving the model | joblib |
| Backend | FastAPI, Pydantic, Uvicorn |
| Front-end | HTML, CSS, JavaScript (no frameworks) |
| Environment | Google Colab / Jupyter Notebook |

---

## 🚀 Getting Started

### 1. Get the code

```bash
git clone <your-repository-url>
cd <your-repository-folder>
```

### 2. Install the requirements

```bash
pip install numpy pandas matplotlib seaborn scikit-learn joblib fastapi uvicorn pydantic
```

### 3. Train and save the model

1. Open `main_project.ipynb` in Jupyter Notebook or Google Colab. In Colab, upload the CSV to the session.
2. Run the cells from top to bottom. The order matters because later cells use variables made earlier.
3. The last cells save the pipeline as `Mental_Health_Model.pkl`. Put this file in the same folder as `main.py` (download it from Colab if you trained there).

> ⚠️ If you run the `pip install --upgrade scikit-learn` cell, restart the runtime afterwards and run everything again. Use the **same scikit-learn version** to load the model in the API as you used to train it.

### 4. Start the API

From the folder that contains `main.py` and `Mental_Health_Model.pkl`:

```bash
uvicorn main:app --reload
```

The API runs at `http://127.0.0.1:8000`. Open `http://127.0.0.1:8000/docs` to test it in the browser.

### 5. Open the front-end

Double-click `index.html`, fill in the form and click **Predict score**. The status indicator turns green when the API is connected.

### Troubleshooting

| Problem | What to check |
|---------|---------------|
| `FileNotFoundError: Mental_Health_Model.pkl` | The model file must be in the folder you run `uvicorn` from |
| Front-end says "API not reachable" | Is `uvicorn` running? Does the API address match the port? |
| Error when loading the model, or warnings about versions | Install the same scikit-learn version that was used to train it |
| `422` error with a field name | That value is outside the allowed range or list (see the request table) |
| Odd predictions for a country | Check that the country's spelling matches the dataset, because only the top 10 names are kept |

---

## ⚠️ Limitations

- The relationships in the data are very strong and clean, so results may not carry over to real-world data.
- The results show **association, not causation**. The model does not prove that social media use harms mental health.
- The default Random Forest still shows some overfitting (training R² 0.98 against test R² 0.88).
- The API's country list must match the spelling used in the dataset, otherwise a country is treated as `Other`.
- The model is a learning project and is **not a medical or diagnostic tool**.

---

## 🔭 Future Work

- [x] Build a **FastAPI** backend with Pydantic validation and a `/predict` endpoint
- [x] Connect a simple front-end
- [ ] Deploy the backend and front-end as a live demo
- [ ] Try **Gradient Boosting** and compare using cross-validation
- [ ] Add **feature importance** to explain which inputs drive each prediction
- [ ] Pin the scikit-learn version in a `requirements.txt` so the saved model loads reliably
- [ ] Add automated tests for the API

---

## 📚 What I Learned

- How to explore a dataset and spot data quality problems before modelling
- Why different column types need different preprocessing
- How to use `Pipeline` and `ColumnTransformer` to keep preprocessing consistent and avoid data leakage
- How to recognise overfitting from the gap between training and test scores
- That hyperparameter tuning does not always beat the default settings
- Why the whole pipeline, not just the model, should be saved
- How to serve a model with FastAPI and validate input with Pydantic
- How a front-end talks to an API, and why CORS matters



<div align="center">

⭐ If you found this project useful, consider giving the repository a star.

</div>
