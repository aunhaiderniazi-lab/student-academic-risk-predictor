# Student Academic Risk Predictor

A Streamlit app that estimates whether a student is likely to pass or is at risk of failing.

The data is synthetic: 500 made-up students, generated in the code. I used synthetic data because real student records are private.

Built for the Introduction to Data Science Lab (IET 3082), Foundation University Islamabad (FUSST).

## What it does

- Generates **500 privacy-safe synthetic students** in `make_data`; no real student records are read, uploaded, or stored.
- Creates reproducible synthetic features: study hours, attendance, previous GPA, assignments completed, sleep, extracurricular participation, and a formula-derived `passed` label.
- Blanks **3% of `attendance_percent`** and **3% of `sleep_hours`**; **median imputation** happens inside each scikit-learn training pipeline, avoiding preprocessing leakage.
- Compares **Logistic Regression** (median imputation + scaling + balanced classes) with **Random Forest** (median imputation + 200 trees + balanced classes).
- Uses a **stratified 80/20 train/test split** + **5-fold stratified cross-validation on training data**; held-out results are separate.
- Scores the **at-risk class** (`passed = 0`, F1 `pos_label=0`), because missing an at-risk student is the bigger mistake.
- Shows a dark **Streamlit dashboard** with:
  - **Risk Predictor:** sliders + extracurricular choice; **Predict Risk**; likely-pass **confidence** or at-risk **risk probability**; advisor/tutoring suggestion for at-risk students.
  - **EDA & Model Data:** CV + held-out F1/recall/precision/accuracy; confusion matrix; feature correlation; previous GPA vs. pass/fail.
- **Model labels:** `passed = 1` = likely pass; `passed = 0` = at risk. Inputs are `study_hours_per_week`, `attendance_percent`, `previous_gpa`, `assignments_completed`, `sleep_hours`, `extracurricular`.
- **No app-level persistence or external API;** data + trained models are generated in the running app. Predictions do not modify data.

## Results (from my run, random seed 42)

- Winner: Logistic Regression
- Cross-validation F1 (at-risk): LR 0.669, RF 0.551
- Test set (100 students): F1 0.679, recall 0.783, precision 0.600, accuracy 0.830

## Limitations

- The labels come from a formula, so the model mostly learns that formula. These results show the pipeline works. They do not show how well it would predict real students.
- The test set is small, so the scores change with the random seed.
- Precision is low (0.60), so many students are flagged who would pass.

## Requirements

- **Python 3** + `pip`
- Dependencies in `requirements.txt`: `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `streamlit`
- Internet access for `pip install`; no database, API key, or student data file
- `matplotlib` is forced to use the non-GUI `Agg` backend

Versions are not pinned; results can vary slightly with library versions. Random seed `42`, reproducible synthetic generation, and `random_state=42` make runs repeatable under the same versions.

## Run it

Clone the repository, then run from its root.

### Bash - Linux / macOS / WSL

```bash
git clone https://github.com/aunhaiderniazi-lab/student-academic-risk-predictor.git
cd student-academic-risk-predictor

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

### Windows PowerShell

```powershell
git clone https://github.com/aunhaiderniazi-lab/student-academic-risk-predictor.git
Set-Location .\student-academic-risk-predictor

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### Windows cmd

```bat
git clone https://github.com/aunhaiderniazi-lab/student-academic-risk-predictor.git
cd student-academic-risk-predictor

python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

### Shortcuts + options

```bash
pip install -r requirements.txt
streamlit run app.py
streamlit run app.py --server.headless true --server.port 8765
```

```powershell
.\.venv\Scripts\streamlit.exe run app.py
.\.venv\Scripts\streamlit.exe run app.py --server.headless true --server.port 8765
```

```bat
.venv\Scripts\streamlit.exe run app.py
```

Usually Streamlit opens **http://localhost:8501**; `--server.port 8765` selects port `8765`. `--server.headless true` disables opening a browser automatically, not the server. If `pip` / `python` is not found on Windows, install Python from python.org + add it to `PATH`, or replace `python` with `py`.

### Project files

- `app.py` - synthetic data, preprocessing + model pipelines, CV, holdout evaluation, Streamlit UI + EDA
- `requirements.txt` - runtime dependencies
- `README.md` - project + run + verification notes
- `.gitignore` - local virtual environments, caches, generated artifacts

## Reproduction checks

No committed test suite. Verified `make_data`, `train`, 5-fold + holdout output, reproducibility, missing-value insertion, class balance + pipeline, direct predictions, **Streamlit AppTest** strong + at-risk scenarios, rendered metrics + plots, live browser rendering + Predict Risk, no app exception + no console error. Server startup + rendered readiness tested on **PowerShell + cmd + Bash** in a scratch venv; no repo data is changed.

## Author

Aun Haider Niazi, BS Information Engineering Technology, Foundation University Islamabad (FUSST)
