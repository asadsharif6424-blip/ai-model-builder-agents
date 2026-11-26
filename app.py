"""
AI Model Builder Agents — laptop version (Streamlit)
Run:  streamlit run app.py

A 5-agent team that builds real ML models on your own laptop:
  Manager     — takes the brief, coordinates the other agents
  Data Agent  — loads the CSV, shows rows/columns/missing values, cleans it
  Model Agent — trains a real scikit-learn RandomForest model
  Evaluation  — reports real accuracy / R2 / MAE from a train/test split
  Deployment  — saves the model (.pkl) and shows how to use it

Dark futuristic theme (dark background, cyan + violet accents) to match
Asad Sharif's portfolio. No internet needed after installing packages.
No API keys. All metrics come from real training runs on the uploaded data.
Jobs are saved to jobs.json, models to models/, activity to activity.json.
"""
import json
import os
import uuid
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JOBS_FILE = os.path.join(BASE_DIR, "jobs.json")
ACTIVITY_FILE = os.path.join(BASE_DIR, "activity.json")
AGENTS_FILE = os.path.join(BASE_DIR, "agents.json")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

DEFAULT_AGENTS = [
    {
        "name": "Manager Agent",
        "role": "Takes the brief, asks what the model should predict, and coordinates the other agents.",
        "description": "Manager Agent: understands the job (client or self, classification or regression, target column), breaks the build into steps, and hands each step to the right agent.",
    },
    {
        "name": "Data Agent",
        "role": "Loads the CSV, inspects it, and cleans it.",
        "description": "Data Agent: loads the dataset, shows rows/columns, counts missing values per column, and cleans the data (drop rows with missing values, or fill numeric missing values with the median and categorical with the most common value).",
    },
    {
        "name": "Model Agent",
        "role": "Trains a real machine-learning model with scikit-learn.",
        "description": "Model Agent: one-hot encodes categorical columns, splits the data 80/20 into train/test, and trains a RandomForestClassifier (classification) or RandomForestRegressor (regression) with 100 trees.",
    },
    {
        "name": "Evaluation Agent",
        "role": "Tests the trained model and reports real metrics.",
        "description": "Evaluation Agent: scores the model on the held-out test set and reports accuracy for classification, or R2 and MAE for regression. Nothing is invented — every number comes from the training run.",
    },
    {
        "name": "Deployment Agent",
        "role": "Saves the model and shows how to use it.",
        "description": "Deployment Agent: saves the trained model as a .pkl file in models/, records the job in jobs.json, and shows a copy-ready Python snippet to load the model and predict on new data.",
    },
]

PIPELINE = ["Queued", "Data Prep", "Training", "Evaluating", "Deploying", "Delivered"]


def load_json(path, default):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return default
    return default


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def log_activity(message):
    activity = load_json(ACTIVITY_FILE, [])
    activity.append({"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "message": message})
    save_json(ACTIVITY_FILE, activity[-200:])


def load_jobs():
    return load_json(JOBS_FILE, [])


def load_agents():
    agents = load_json(AGENTS_FILE, None)
    return agents if agents else [dict(a) for a in DEFAULT_AGENTS]


st.set_page_config(page_title="AI Model Builder Agents", page_icon="🤖", layout="wide")

# --- Dark futuristic theme: dark background, cyan + violet accents ---
st.markdown(
    """
    <style>
    /* App background: deep dark blue-black with a subtle cyan/violet glow */
    .stApp {
        background: radial-gradient(1000px 500px at 15% 0%, rgba(34,211,238,0.12), transparent 60%),
                    radial-gradient(900px 500px at 90% 10%, rgba(139,92,246,0.14), transparent 60%),
                    linear-gradient(180deg, #0b1220 0%, #0f172a 55%, #111827 100%);
        color: #e2e8f0;
    }
    /* Keep all text readable on dark */
    .stApp, .stApp p, .stApp li, .stApp span, .stApp label, .stMarkdown {
        color: #e2e8f0;
    }
    h1, h2, h3 {
        background: linear-gradient(90deg, #22d3ee, #a78bfa);
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent !important;
    }
    /* Tabs */
    .stTabs [data-baseweb="tab"] { color: #94a3b8; }
    .stTabs [aria-selected="true"] { color: #22d3ee !important; border-bottom-color: #22d3ee !important; }
    /* Buttons: cyan gradient */
    .stButton > button {
        background: linear-gradient(90deg, #06b6d4, #8b5cf6);
        color: #ffffff;
        border: none;
        border-radius: 10px;
        font-weight: 600;
    }
    .stButton > button:hover { filter: brightness(1.15); color: #ffffff; }
    /* Inputs, selects, text areas on dark */
    .stTextInput input, .stSelectbox div[data-baseweb="select"], .stTextArea textarea {
        background-color: #1e293b !important;
        color: #e2e8f0 !important;
    }
    /* Dataframes / metrics */
    [data-testid="stMetricValue"] { color: #22d3ee !important; }
    [data-testid="stMetricLabel"] { color: #94a3b8 !important; }
    /* Sidebar / expanders */
    .streamlit-expanderHeader { color: #e2e8f0 !important; }
    code { color: #67e8f9 !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🤖 AI Model Builder Agents")
st.caption("A 5-agent team that builds real ML models on your laptop — Manager, Data, Model, Evaluation, Deployment. No API keys, no internet needed after setup.")

tab_dashboard, tab_agents, tab_new = st.tabs(["📊 Dashboard", "🤖 Agents", "➕ New Model Job"])

# ---------------------------------------------------------------- Dashboard
with tab_dashboard:
    jobs = load_jobs()
    if jobs:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total model jobs", len(jobs))
        col2.metric("Delivered", sum(1 for j in jobs if j.get("status") == "Delivered"))
        delivered = [j for j in jobs if j.get("accuracy") is not None]
        col3.metric("Best accuracy / R²", f"{max(j['accuracy'] for j in delivered):.3f}" if delivered else "—")
        col4.metric("In progress", sum(1 for j in jobs if j.get("status") != "Delivered"))
    else:
        st.info("No model jobs yet. Go to **New Model Job** and train your first model — or use the included sample_data.csv to test.")

    st.subheader("All model jobs")
    if jobs:
        rows = []
        for j in jobs:
            rows.append({
                "Job name": j.get("name"),
                "For": j.get("owner"),
                "Type": j.get("task_type"),
                "Target": j.get("target"),
                "Status": j.get("status"),
                "Accuracy / R²": (f"{j['accuracy']:.4f}" if j.get("accuracy") is not None else "—"),
                "MAE": (f"{j['mae']:.4f}" if j.get("mae") is not None else "—"),
                "Rows": j.get("rows"),
                "Created": j.get("created"),
                "Model file": j.get("model_file"),
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
        st.subheader("Job details")
        selected = st.selectbox("Select a job", [j["name"] for j in jobs], key="dash_select")
        job = next(j for j in jobs if j["name"] == selected)
        st.json(job)
    else:
        st.write("—")

    st.subheader("📜 Activity log")
    activity = load_json(ACTIVITY_FILE, [])
    if activity:
        for entry in reversed(activity[-30:]):
            st.write(f"{entry['time']} — {entry['message']}")
    else:
        st.write("No activity yet.")

# ---------------------------------------------------------------- Agents
with tab_agents:
    st.subheader("The 5-agent team")
    st.write("Edit any agent's description and click Save — the team is stored in agents.json.")
    agents = load_agents()
    edited = []
    for i, agent in enumerate(agents):
        with st.expander(f"{agent['name']} — {agent['role']}", expanded=(i == 0)):
            desc = st.text_area("What this agent does", value=agent["description"], key=f"agent_{i}", height=100)
            edited.append({"name": agent["name"], "role": agent["role"], "description": desc})
    if st.button("💾 Save agent team"):
        save_json(AGENTS_FILE, edited)
        log_activity("Agent team descriptions updated.")
        st.success("Agent team saved to agents.json.")

# ---------------------------------------------------------------- New job
with tab_new:
    st.subheader("Create a new model job")
    st.write("**Manager Agent** takes your brief, then Data → Model → Evaluation → Deployment run in order. All metrics are real, from the training run below.")

    # Step 1 — data (outside the train button, so the target picker sees the columns)
    uploaded = st.file_uploader("Upload a CSV dataset", type=["csv"])
    use_sample = st.checkbox("Or use the included sample_data.csv (customer churn, 200 rows)", value=False)
    df = None
    source = None
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        source = uploaded.name
    elif use_sample:
        sample_path = os.path.join(BASE_DIR, "sample_data.csv")
        if os.path.exists(sample_path):
            df = pd.read_csv(sample_path)
            source = "sample_data.csv"
        else:
            st.error("sample_data.csv not found in the project folder.")
    if df is not None:
        st.subheader("🧹 Data Agent — inspect & clean")
        st.write(f"Dataset: **{source}** — {len(df)} rows × {len(df.columns)} columns")
        st.dataframe(df.head(10), use_container_width=True)
        st.write("**Columns:**", ", ".join(df.columns))
        missing = df.isna().sum()
        missing = missing[missing > 0]
        if len(missing):
            st.write("**Missing values per column:**")
            st.dataframe(missing.rename("missing"), use_container_width=True)
        else:
            st.write("No missing values found.")

        # Step 2 — brief
        job_name = st.text_input("Job name", placeholder="e.g. Customer churn predictor")
        owner = st.radio("For whom?", ["self", "client"], horizontal=True)
        client_name = st.text_input("Client name (if client)", placeholder="e.g. ABC Store")
        task_type = st.selectbox("Task type", ["classification", "regression"])
        # Default target = last column (e.g. churn), user can change it
        target_col = st.selectbox(
            "Target column (what the model should predict)",
            list(df.columns),
            index=len(df.columns) - 1,
        )
        clean_method = st.radio(
            "Data Agent — how to handle missing values?",
            ["fill (median / most common)", "drop rows with missing values"],
            horizontal=True,
        )

        if st.button("🚀 Run the agent team"):
            if not job_name.strip():
                st.error("Give the job a name first.")
                st.stop()
            log_activity(f"Manager Agent started job '{job_name}' ({owner}, {task_type}) from {source}.")
            st.success(f"**Manager Agent:** job '{job_name}' accepted — {task_type} for {owner}.")

            # --- Data Agent: clean ---
            df_clean = df.copy()
            if clean_method.startswith("fill"):
                for c in df_clean.columns:
                    if pd.api.types.is_numeric_dtype(df_clean[c]):
                        df_clean[c] = df_clean[c].fillna(df_clean[c].median())
                    else:
                        mode = df_clean[c].mode()
                        df_clean[c] = df_clean[c].fillna(mode.iloc[0] if len(mode) else "unknown")
            else:
                df_clean = df_clean.dropna()
            st.write(f"After cleaning: **{len(df_clean)} rows** (was {len(df)}).")
            log_activity(f"Data Agent cleaned '{job_name}': {len(df)} → {len(df_clean)} rows.")

            X = df_clean.drop(columns=[target_col])
            y = df_clean[target_col]
            X = pd.get_dummies(X, drop_first=False)
            for c in X.columns:
                if X[c].dtype == object:
                    X[c] = pd.factorize(X[c])[0]
            X = X.astype(float)
            if len(X) < 20:
                st.error("Not enough rows after cleaning to train (need at least 20).")
                st.stop()

            # --- Model Agent: train ---
            st.subheader("🧠 Model Agent — train")
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            if task_type == "classification":
                model = RandomForestClassifier(n_estimators=100, random_state=42)
            else:
                model = RandomForestRegressor(n_estimators=100, random_state=42)
            with st.spinner("Model Agent is training the RandomForest model..."):
                model.fit(X_train, y_train)
            log_activity(f"Model Agent trained RandomForest for '{job_name}' ({len(X_train)} train / {len(X_test)} test rows).")

            # --- Evaluation Agent: real metrics ---
            st.subheader("📏 Evaluation Agent — real metrics")
            y_pred = model.predict(X_test)
            accuracy = None
            mae = None
            if task_type == "classification":
                accuracy = float(accuracy_score(y_test, y_pred))
                st.metric("Accuracy (test set)", f"{accuracy:.4f}")
                st.write(f"Correct predictions: {int((y_test.values == y_pred).sum())} / {len(y_test)}")
            else:
                accuracy = float(r2_score(y_test, y_pred))
                mae = float(mean_absolute_error(y_test, y_pred))
                st.metric("R² (test set)", f"{accuracy:.4f}")
                st.metric("MAE (test set)", f"{mae:.4f}")
            st.write("These numbers come from this training run — they are not invented.")
            log_activity(f"Evaluation Agent scored '{job_name}': accuracy/R²={accuracy:.4f}" + (f", MAE={mae:.4f}" if mae is not None else ""))

            # --- Deployment Agent: save + snippet ---
            st.subheader("🚀 Deployment Agent — save & use")
            job_id = uuid.uuid4().hex[:8]
            model_filename = f"{job_id}_{job_name.replace(' ', '_')}.pkl"
            model_path = os.path.join(MODELS_DIR, model_filename)
            joblib.dump({"model": model, "features": list(X.columns), "target": target_col, "task_type": task_type}, model_path)
            job = {
                "id": job_id,
                "name": job_name,
                "owner": client_name if (owner == "client" and client_name.strip()) else owner,
                "task_type": task_type,
                "target": target_col,
                "status": "Delivered",
                "accuracy": accuracy,
                "mae": mae,
                "rows": int(len(df_clean)),
                "features": list(X.columns),
                "model_file": f"models/{model_filename}",
                "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
            jobs = load_jobs()
            jobs.append(job)
            save_json(JOBS_FILE, jobs)
            log_activity(f"Deployment Agent saved '{job_name}' to {job['model_file']} — status Delivered.")
            st.success(f"✅ Model saved to `{job['model_file']}` and job recorded in jobs.json. Status: Delivered.")
            st.code(
                f"""import joblib
import pandas as pd

# Load the trained model
saved = joblib.load("{job['model_file']}")
model = saved["model"]
features = saved["features"]

# Predict on new data (a DataFrame with the same columns as training)
# new_data = pd.read_csv("new_data.csv")
# predictions = model.predict(new_data[features])
# print(predictions)
""",
                language="python",
            )
            st.write("See the Dashboard tab to view this job and the activity log.")
    else:
        st.info("Upload a CSV, or tick 'use the included sample_data.csv', to start.")
