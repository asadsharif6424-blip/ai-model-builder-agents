# AI Model Builder Agents — Laptop Version

A 5-agent team that builds **real** machine learning models on your own
laptop, with a dashboard to see all your models work. No Muse, no internet
needed after installing the packages, no API keys.

## The 5 agents

| Agent | What it does |
|---|---|
| **Manager Agent** | Takes the brief (job name, client or self, classification or regression, target column) and coordinates the others |
| **Data Agent** | Loads the CSV, shows rows / columns / missing values, and cleans it (fill missing with median / most common, or drop rows) |
| **Model Agent** | Trains a real scikit-learn RandomForest model (Classifier for classification, Regressor for regression), 80/20 train/test split |
| **Evaluation Agent** | Reports **real** metrics from the test set: accuracy for classification, R² and MAE for regression |
| **Deployment Agent** | Saves the trained model as a `.pkl` file in `models/`, records the job in `jobs.json`, and shows a Python snippet to use the model |

## Dashboard

The **Dashboard** tab shows every model job: name, client/self, type,
status (Queued → Data Prep → Training → Evaluating → Deploying → Delivered),
accuracy / R², date created, and a live activity log.

The **Agents** tab shows the 5-agent team — you can edit each agent's
description and save it.

## Install on your laptop (Windows)

1. **Install Python 3.10 or newer** from https://www.python.org/downloads/
   - On the first install screen, tick **"Add Python to PATH"**, then Install.
   - Check it worked: open Command Prompt and run `python --version`
2. **Download / copy this project folder** to your laptop, e.g. `C:\ai-model-builder-local`
3. **Install the packages** (one time, needs internet):
   ```
   cd C:\ai-model-builder-local
   pip install -r requirements.txt
   ```
4. **Run the app:**
   ```
   streamlit run app.py
   ```
5. Open **http://localhost:8501** in your browser (it usually opens automatically).

## Try it immediately (no own data needed)

1. Go to the **New Model Job** tab.
2. Tick **"use the included sample_data.csv"** (200 rows, customer churn).
3. Job name: `Customer churn predictor`, For: `self`,
   Task type: `classification`, Target column: `churn` (already selected).
4. Click **Run the agent team**.
5. You will see the Data Agent inspect/clean the data, the Model Agent
   train, the Evaluation Agent report the real test accuracy, and the
   Deployment Agent save the model. Check the **Dashboard** tab for the job.

## Files

- `app.py` — the whole Streamlit app (agents, dashboard, training)
- `requirements.txt` — streamlit, pandas, numpy, scikit-learn, joblib
- `sample_data.csv` — 200-row customer churn sample dataset to test with
- `.streamlit/config.toml` — dark futuristic theme (dark background, cyan + violet accents)
- `jobs.json` — created when you train your first job (all your model jobs)
- `activity.json` — created when you train / edit agents (activity log)
- `agents.json` — created when you edit the agent team (saved descriptions)
- `models/` — trained models saved here as `.pkl` files

## Use a saved model in your own Python code

```python
import joblib
import pandas as pd

saved = joblib.load("models/<your-model-file>.pkl")
model = saved["model"]
features = saved["features"]

new_data = pd.read_csv("new_data.csv")
predictions = model.predict(new_data[features])
print(predictions)
```

The Deployment step in the app shows this snippet for each trained model,
with the correct file name filled in.

## Notes

- All metrics are real — they come from training on the data you upload.
  Nothing is invented or faked.
- Your data never leaves your laptop.
- To add this project to GitHub: create a repo, upload these files
  (`app.py`, `requirements.txt`, `README.md`, `sample_data.csv`,
  `.streamlit/config.toml`, and the empty `models/` folder). Do **not**
  upload `jobs.json`, `activity.json`, `agents.json` or `models/*.pkl`
  unless you want your training history shared.
