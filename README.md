# Student Performance Prediction System

Predicts whether a student's final grade in Mathematics or Portuguese will be **Poor**, **Average** or **Good**.

> **Educational use only.** A prediction is an estimate from past data, not a judgment of a student's ability or future.

A scikit-learn pipeline, a FastAPI backend, a Streamlit web app and SQLite prediction history.

**Technologies:** Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Joblib, FastAPI, Pydantic, Uvicorn, SQLite, Streamlit, Pytest.

## 1. Objectives

- Build a leakage-safe, three-class classification pipeline
- Train and compare five supervised algorithms
- Tune hyperparameters and select a model using training data only
- Save the preprocessing and model together as one file
- Serve predictions through an API and a web app

## 2. Dataset

[UCI Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance) (P. Cortez and A. Silva, 2008), licensed CC BY 4.0. It covers students at two Portuguese secondary schools.

| File | Subject | Rows |
|---|---|---|
| `student-mat.csv` | Mathematics | 395 |
| `student-por.csv` | Portuguese | 649 |

The files are combined (1,044 rows) with an added `subject` column. They include demographic, family, school, lifestyle and grade attributes.

**Model inputs (10):**

| Input | Meaning |
|---|---|
| `G1`, `G2` | First and second period grades (0 to 20) |
| `failures` | Number of past class failures |
| `absences` | Number of school absences |
| `studytime` | Weekly study time level (1 to 4) |
| `Medu`, `Fedu` | Mother's and father's education level (0 to 4) |
| `internet` | Internet access at home (`yes` or `no`) |
| `age` | Student age |
| `subject` | `Math` or `Portuguese` |

With all columns, Random Forest scored 0.863 cross-validation macro F1 on the training data. With these 10 it scored 0.864. The smaller set was chosen for a simpler form and to collect less personal data. Other columns are still used for EDA, matching students and checking results by group. Gender and school details are deliberately not model inputs.

**Shared students.** Many students appear in both files and there is no student ID. Rows that match on 13 background columns are treated as the same student. This matching is approximate.

## 3. Prediction problem

The target comes from the final grade, `G3` (0 to 20):

| Category | G3 | Reason |
|---|---|---|
| Poor | 0 to 9 | Below the pass mark of 10 |
| Average | 10 to 14 | Passing |
| Good | 15 to 20 | Clearly strong work (a chosen cut-off) |

`G3` is removed from the inputs. `G1` and `G2` (earlier period grades) are kept: they are known before the final grade and are not calculated from it.

## 4. Exploratory data analysis

Correlation with `G3`:

| Feature | Correlation |
|---|---|
| G2 | 0.911 |
| G1 | 0.809 |
| failures | -0.383 |
| Medu | 0.201 |
| studytime | 0.162 |
| Fedu | 0.160 |
| absences | -0.046 |

- Earlier grades carry the strongest signal.
- Past failures show a moderate negative association.
- Study time and absences have weak linear relationships on their own.
- Students with a grade of 0 appear to have no recorded absences, which may weaken the absence relationship.
- Text columns such as `internet` are not part of the correlation figures.
- Correlation covers numeric columns and straight-line relationships only. It does not show cause.

The full report is in `reports/eda_report.txt`, with charts in `reports/figures/`.

## 5. Preprocessing

| Step | Method |
|---|---|
| Duplicates | Exact duplicate rows removed before splitting |
| Missing values | Median (numeric) and most frequent (categorical) imputation, as a safeguard |
| Categorical encoding | One-hot; binary columns become a single column |
| Scaling | `StandardScaler`; `MinMaxScaler` also tried when tuning KNN and SVM |
| Split | About 80/20, stratified and grouped by student (`StratifiedGroupKFold`, seed 42) |

All fitted steps are inside a scikit-learn `Pipeline`, so they learn from training data only. No student appears on both sides of a split or fold.

## 6. Feature engineering

| Proposed feature | Definition |
|---|---|
| `grade_mean` | (G1 + G2) / 2 |
| `grade_trend` | G2 - G1 |
| `parent_edu` | (Medu + Fedu) / 2 |
| `log_absences` | log(1 + absences) |

Features are chosen by forward selection on the training data. One is kept only if it raises mean cross-validation macro F1 across the five models by at least 0.002.

**Features kept:** _TODO: copy from `reports/feature_selection.csv`_

## 7. Models

| Algorithm | Strength | Weakness |
|---|---|---|
| Logistic Regression | Simple and explainable | Linear decision boundaries |
| K-Nearest Neighbors | No assumed model form | Sensitive to many weak features |
| Decision Tree | Readable rules | Overfits easily |
| Random Forest | Robust on tabular data | Larger and harder to interpret |
| Support Vector Machine | Works well on small datasets | Needs scaling and probability calibration |

Class weighting is used for all except KNN, which does not support it. A majority-class baseline is included for reference.

## 8. Evaluation

Metrics: accuracy, macro precision, macro recall, macro F1, weighted F1, classification report and confusion matrix.

**Macro F1** is the main metric. It weights the three classes equally, whereas accuracy can look good while the smaller classes are predicted badly.

Models are compared with 5-fold grouped cross-validation, repeated 5 times. The test set is not used to select or tune models.

| Model | Version | CV macro F1 | Test accuracy | Test macro F1 | Test Poor recall |
|---|---|---|---|---|---|
| Random Forest | tuned | 0.864 | 0.841 | 0.836 | 0.870 |
| SVM | tuned | 0.863 | 0.851 | 0.853 | 0.913 |
| Random Forest | original | 0.863 | 0.861 | 0.862 | 0.913 |
| **Logistic Regression (selected)** | original | 0.863 | 0.856 | 0.855 | 0.935 |
| SVM | original | 0.842 | 0.846 | 0.848 | 0.935 |
| KNN | tuned | 0.836 | 0.875 | 0.873 | 0.696 |
| Decision Tree | original | 0.829 | 0.817 | 0.820 | 0.783 |
| KNN | original | 0.815 | 0.827 | 0.824 | 0.674 |

The full results are in `reports/model_comparison.csv`.

## 9. Hyperparameter tuning

| Model | Search | Parameters |
|---|---|---|
| Logistic Regression (experiment only) | `GridSearchCV` | C, class weight, scaler |
| KNN | `GridSearchCV` | neighbors, weights, metric, scaler |
| SVM | `RandomizedSearchCV` | C, gamma, kernel, scaler |
| Random Forest | `RandomizedSearchCV` | trees, depth, split size, leaf size, features per split |

| Model | CV macro F1 before | after |
|---|---|---|
| Logistic Regression | 0.863 | 0.875 |
| KNN | 0.815 | 0.836 |
| SVM | 0.842 | 0.863 |
| Random Forest | 0.863 | 0.864 |

**Logistic Regression experiment.** It was also tuned over `C` (called `alpha` = 1/C in newer versions), `class_weight` and the scaler. This raised cross-validation macro F1 from 0.863 to 0.875, but left test macro F1 at 0.855 and lowered test recall for Poor students from 0.935 to 0.804. The default version was kept, because finding struggling students matters most. This choice was made after seeing the test results. Its tuning is switched off with `TUNE_LOGISTIC = False` in `ml/model_selection.py`.

Best parameters and before/after scores are saved in `reports/tuning_results.csv`. Tuned cross-validation scores are slightly optimistic, because the same folds are used to tune and compare.

## 10. Selected model

**Logistic Regression** with default `C` and balanced class weights.

- **Performance:** its cross-validation macro F1 (0.863) is close to the tuned alternatives, and test macro F1 is 0.855.
- **Against Random Forest:** the tuned forest scored only 0.001 higher in cross-validation, too small a margin to justify a more complex model.
- **Against KNN:** tuned KNN has the highest test scores, but its cross-validation score is lower (0.836) and it finds far fewer Poor students (recall 0.696). Test scores are not used for selection.
- **Class-wise:** it has high recall for Poor students (0.935), the group the system most needs to find.
- **Complexity:** it is the simplest and most interpretable of the five models.
- **Generalization:** cross-validation and test scores are close.

| Test metric | Score |
|---|---|
| Accuracy | 0.856 |
| Macro precision | 0.833 |
| Macro recall | 0.893 |
| Macro F1 | 0.855 |
| Weighted F1 | 0.858 |
| Poor recall | 0.935 |
| Macro F1, Mathematics | 0.882 |
| Macro F1, Portuguese | 0.823 |

Prediction speed for each model is in the `latency_ms` column of `reports/model_comparison.csv`.

## 11. Limitations

- The data comes from two schools and may not apply elsewhere.
- Predictions rely heavily on `G1` and `G2`, so the model is weak as an early warning before those grades exist.
- The test set is small, so differences of about 0.01 are not meaningful.
- About 6% of Poor cases in the test set were missed.
- Age, parental education and internet access are inputs. Sex and school are not, but that alone does not guarantee fair results. Check group results in `reports/evaluation_report.txt` before any real use.
- The test set was evaluated in several development runs, so the test score may be slightly optimistic.
- The 10 inputs were compared with all columns using Random Forest only.

## 12. Architecture

```
ml/train.py  ->  models/best_model.joblib + metadata.json, reports/

Browser -> Streamlit -> FastAPI -> saved pipeline
                           |
                        SQLite (data/history.db)
```

The model loads once when the API starts and is never retrained by a request. Streamlit talks only to the API.

```
├── ml/          preprocessing, eda, model_selection, evaluate, train, predict
├── notebooks/   exploratory_data_analysis, model_training
├── backend/     main.py, schemas.py, database.py, services/prediction_service.py
├── frontend/    app.py, api_client.py, batch_utils.py, pages/
├── tests/
├── data/        CSV files, history.db
├── models/
├── reports/
├── requirements.txt
└── README.md
```

## 13. Installation

Windows PowerShell:

```
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Create `requirements.txt` from a working environment with `python -m pip freeze > requirements.txt`.

## 14. Training

Download the two CSV files from the dataset link into `data/`, then run:

```
python -m ml.train
```

Add `--quick` for a short trial run. Each run trains from scratch and overwrites the files in `models/` and `reports/`.

## 15. Using the saved model

`best_model.joblib` contains feature engineering, preprocessing and the classifier. Keep the `ml/` package importable and use the same library versions. Only load model files you trust.

```python
import joblib
import pandas as pd

model = joblib.load("models/best_model.joblib")
row = pd.read_csv("data/student-por.csv", sep=";").head(1)
row = row.assign(subject="Portuguese")[list(model.feature_names_in_)]

print(model.predict(row))
print(dict(zip(model.classes_, model.predict_proba(row)[0])))
```

## 16. Run the application

Train the model first. Then, from the project folder, use two terminals with the environment activated.

```
uvicorn backend.main:app --reload
```

```
streamlit run frontend/app.py
```

- Web app: http://localhost:8501
- Swagger UI: http://127.0.0.1:8000/docs
- To use another API address, set the `API_URL` environment variable.

## 17. API endpoints

| Method and path | Purpose |
|---|---|
| `GET /health` | API status and whether the model is loaded |
| `GET /model/info` | Model name, version, training date, inputs, categories |
| `GET /model/metrics` | Saved evaluation metrics and model comparison |
| `POST /predict` | One student: category and probabilities |
| `POST /predict/batch` | `{"records": [...]}`, 1 to 1000 students |
| `GET /predictions/history` | Saved predictions (`limit`, `offset`) |
| `GET /predictions/stats` | Number of predictions per category |

Example request:

```json
{"G1": 12, "G2": 13, "failures": 0, "absences": 4, "studytime": 2,
 "Medu": 3, "Fedu": 2, "internet": "yes", "age": 17, "subject": "Math"}
```

Status codes: 200 success, 422 invalid, missing or wrongly typed input, 503 model not loaded, 500 unexpected error.

## 18. Automated tests

```
python -m pytest -v
```

The tests use a small model trained on made-up data, plus a check of your saved model if it exists.

## 19. Screenshots

<img width="745" height="373" alt="image" src="https://github.com/user-attachments/assets/1891ace7-9dab-445f-bc2a-327844853d01" />
<img width="731" height="356" alt="image" src="https://github.com/user-attachments/assets/5448aca6-ba73-428f-9d7b-bae393822954" />
<img width="719" height="269" alt="image" src="https://github.com/user-attachments/assets/46be2182-6552-47ba-b714-7d2446a0a5b5" />
<img width="740" height="377" alt="image" src="https://github.com/user-attachments/assets/eb9830fb-132e-4f78-94f8-a6db9d56352e" />
<img width="773" height="330" alt="image" src="https://github.com/user-attachments/assets/bf676d8a-c26a-451a-ac37-2ad165bb3fbc" />
<img width="760" height="340" alt="image" src="https://github.com/user-attachments/assets/330f9cb9-5ef5-4fc1-95c7-1d92f9fa392b" />
<img width="734" height="367" alt="image" src="https://github.com/user-attachments/assets/511bf483-6e9e-4900-b76e-666109c6defe" />
