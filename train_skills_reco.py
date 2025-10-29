import os
import json
import pandas as pd
import numpy as np
from rich.console import Console
from rich.progress import track
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score, classification_report
import pickle
import kagglehub

console = Console()

# -----------------------------------------
# STEP 1: AUTO CREATE FOLDERS
# -----------------------------------------
os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

# -----------------------------------------
# STEP 2: DOWNLOAD DATASET USING KAGGLEHUB
# -----------------------------------------
console.print("[bold cyan]📥 Downloading StackOverflow dataset via kagglehub...[/bold cyan]")

try:
    path = kagglehub.dataset_download("berkayalan/stack-overflow-annual-developer-survey-2024")
    console.print(f"[green]✅ Dataset downloaded to: {path}[/green]")
except Exception as e:
    console.print(f"[red]❌ Failed to download dataset: {e}[/red]")
    exit()

# Locate the main survey results file
csv_file = None
for root, dirs, files in os.walk(path):
    for file in files:
        if file.endswith(".csv") and "survey_results_public" in file.lower():
            csv_file = os.path.join(root, file)
            break

if not csv_file:
    console.print("[red]❌ Could not find survey_results_public CSV in the dataset[/red]")
    exit()

console.print(f"[yellow]📑 Using file: {csv_file}[/yellow]")

# -----------------------------------------
# STEP 3: LOAD DATA
# -----------------------------------------
console.print("[bold cyan]📂 Loading data...[/bold cyan]")
df = pd.read_csv(csv_file)

# Keep only skill-related columns
skill_cols_current = [
    "LanguageHaveWorkedWith", "DatabaseHaveWorkedWith",
    "PlatformHaveWorkedWith", "ToolsTechHaveWorkedWith"
]

skill_cols_future = [
    "LanguageWantToWorkWith", "DatabaseWantToWorkWith",
    "PlatformWantToWorkWith", "ToolsTechWantToWorkWith"
]

df = df[skill_cols_current + skill_cols_future]

# -----------------------------------------
# STEP 4: CLEAN & MERGE SKILLS (MAP4)
# -----------------------------------------
console.print("[bold cyan]🧹 Cleaning & merging skills...[/bold cyan]")

def split_and_clean(x):
    if pd.isna(x): return []
    return [s.strip().lower() for s in x.split(";") if s.strip()]

df["current_skills"] = df[skill_cols_current].apply(
    lambda row: list(set(sum([split_and_clean(val) for val in row], []))), axis=1
)

df["future_skills"] = df[skill_cols_future].apply(
    lambda row: list(set(sum([split_and_clean(val) for val in row], []))), axis=1
)

df = df[(df["current_skills"].str.len() > 0) & (df["future_skills"].str.len() > 0)]
df = df.reset_index(drop=True)

console.print(f"[green]✅ Cleaned samples: {len(df)}[/green]")

# -----------------------------------------
# STEP 5: BUILD TOP-300 SKILL VOCAB
# -----------------------------------------
console.print("[bold cyan]📊 Building Top-300 skill vocabulary...[/bold cyan]")

all_skills = []
for row in df["current_skills"]:
    all_skills.extend(row)
for row in df["future_skills"]:
    all_skills.extend(row)

skill_freq = pd.Series(all_skills).value_counts()
top_300_skills = skill_freq.head(300).index.tolist()

console.print(f"[green]🔥 Selected Top 300 Skills[/green]")

with open("models/skill_list.json", "w") as f:
    json.dump(top_300_skills, f, indent=2)

# -----------------------------------------
# STEP 6: ENCODE MULTILABELS
# -----------------------------------------
console.print("[bold cyan]🔤 Encoding skills...[/bold cyan]")

mlb = MultiLabelBinarizer(classes=top_300_skills)

X = mlb.fit_transform(df["current_skills"])
y = mlb.transform(df["future_skills"])  # Use same ML binarizer

with open("models/skill_reco_binarizer.pkl", "wb") as f:
    pickle.dump(mlb, f)

# -----------------------------------------
# STEP 7: TRAIN MODEL (TS3: HIGH ACCURACY)
# -----------------------------------------
console.print("[bold magenta]🧠 Training RandomForest model (800 trees, high accuracy)...[/bold magenta]")

model = RandomForestClassifier(
    n_estimators=800,
    max_depth=None,
    random_state=42,
    n_jobs=-1
)

model.fit(X, y)

# -----------------------------------------
# STEP 8: EVALUATE
# -----------------------------------------
console.print("[bold cyan]📈 Evaluating model...[/bold cyan]")
preds = model.predict(X)

micro_f1 = f1_score(y, preds, average="micro")
macro_f1 = f1_score(y, preds, average="macro")

console.print(f"[green]✅ Micro F1 Score: {micro_f1:.4f}[/green]")
console.print(f"[green]✅ Macro F1 Score: {macro_f1:.4f}[/green]")

# -----------------------------------------
# STEP 9: SAVE MODEL
# -----------------------------------------
console.print("[bold cyan]💾 Saving model...[/bold cyan]")

with open("models/skill_reco.pkl", "wb") as f:
    pickle.dump(model, f)

console.print("[bold green]🎉 Model training completed and saved successfully![/bold green]")
console.print("[bold yellow]📍 Files saved in /models folder[/bold yellow]")
