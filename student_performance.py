# %% [markdown]
# # Student Performance Prediction
# **COM4303 Data Science — Assignment 3**
#
# Research question: How much does access to first- and second-period Mathematics grades improve final-grade prediction compared with a grade-free student profile?
#
# Dataset: Paulo Cortez (2008), Student Performance, UCI ML Repository. DOI: https://doi.org/10.24432/C5TG7T. CC BY 4.0. Only the Mathematics file is used. Each row represents a student's Mathematics record.
#
# Run all cells in order. The notebook uses the included CSV when available; otherwise it retrieves the official archive. No external API key is required.
# %% 
from pathlib import Path
import io
import zipfile
import urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, make_scorer

SEED = 42
OUT = Path("figures")
OUT.mkdir(exist_ok=True)
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titleweight": "bold",
    "figure.facecolor": "white", "axes.facecolor": "white"
})
BLUE, TEAL, ORANGE, GRAY = "#285D96", "#148879", "#C96A28", "#83909C"

def save_plot(fig, filename):
    fig.savefig(OUT / filename, dpi=190, bbox_inches="tight", facecolor="white")
    plt.show()
    plt.close(fig)

print("scikit-learn version:", sklearn.__version__)
# %% [markdown]
# ## 1. Data acquisition and quality checks
# The official archive contains a nested student.zip. We use only student-mat.csv, not the Portuguese file, to avoid mixing subjects or potentially overlapping students. UCI's data dictionary explains the grade scale (0 to 20) and study-time categories.
# %%
URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
local = Path("student-mat.csv")
if not local.exists():
    with urllib.request.urlopen(URL, timeout=60) as response:
        outer = zipfile.ZipFile(io.BytesIO(response.read()))
    inner = zipfile.ZipFile(io.BytesIO(outer.read("student.zip")))
    local.write_bytes(inner.read("student-mat.csv"))

raw = pd.read_csv(local, sep=";")
missing = int(raw.isna().sum().sum())
duplicates = int(raw.duplicated().sum())
df = raw.drop_duplicates().copy()
assert not df.isna().any().any(), "Inspect missing values before continuing."
assert df[["G1", "G2", "G3"]].apply(lambda s: s.between(0, 20).all()).all()
assert df["studytime"].between(1, 4).all()
assert df["traveltime"].between(1, 4).all()
assert df["failures"].ge(0).all() and df["absences"].ge(0).all()
assert all(set(df[c].unique()) <= {"yes", "no"} for c in
           ["schoolsup", "famsup", "paid", "activities", "higher", "internet"])
print("Original shape:", raw.shape)
print("Missing values:", missing, "| duplicate rows:", duplicates)
print("Cleaned shape:", df.shape)
print("Final grade range:", df.G3.min(), "to", df.G3.max())
print("Recorded zero final grades:", int((df.G3 == 0).sum()))
print(df[["studytime", "failures", "absences", "G1", "G2", "G3"]].describe().round(2).to_string())
# %% [markdown]
# ## 2. Exploratory data analysis
# Studytime is an ordered category rather than an exact number of hours. The plots use all records for descriptive analysis only. Model choices are fixed in advance; no test outcomes are used to tune them. Retain zero grades as valid recorded outcomes, not missing data.
# %%
study_labels = {1: "<2 h", 2: "2–5 h", 3: "5–10 h", 4: ">10 h"}
study = df.groupby("studytime").G3.agg(mean="mean", count="size")
print("G3 mean and number of records by weekly study time:")
print(study.round(2).to_string())
fig, ax = plt.subplots(1, 2, figsize=(10, 3.65), layout="constrained")
grade_counts = df.G3.value_counts().reindex(range(21), fill_value=0)
ax[0].bar(grade_counts.index, grade_counts.values, color=BLUE, width=.83)
ax[0].axvline(df.G3.mean(), color=ORANGE, ls="--", lw=1.6,
              label=f"Mean {df.G3.mean():.2f}")
ax[0].legend(frameon=False, loc="upper left", fontsize=9)
ax[0].set(xlabel="Final grade (out of 20)", ylabel="Students", title="A. Final-grade distribution")
ax[0].set_xticks(range(0, 21, 4))
ax[1].bar([study_labels[k] for k in study.index], study["mean"], color=TEAL, width=.65)
ax[1].set(ylim=(0, 20), xlabel="Weekly study time", ylabel="Mean final grade (out of 20)",
          title="B. Grades by study-time group")
for i, (_, row) in enumerate(study.iterrows()):
    ax[1].text(i, row["mean"]+.35, f'{row["mean"]:.1f}\nn={int(row["count"])}',
               ha="center", va="bottom", fontsize=9)
for a in ax:
    a.grid(axis="y", alpha=.18)
    a.set_axisbelow(True)
save_plot(fig, "01_grade_and_studytime.png")

# Pearson correlation is descriptive, not evidence that changing a feature causes a change in grades.
corr_vars = ["studytime", "failures", "absences", "G1", "G2", "G3"]
corr = df[corr_vars].corr()
print("\nCorrelations with final grade:")
print(corr["G3"].round(3).to_string())
fig, ax = plt.subplots(figsize=(6.3, 4.5), layout="constrained")
im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu")
ax.set_xticks(range(len(corr)), corr.columns, rotation=35, ha="right")
ax.set_yticks(range(len(corr)), corr.index)
for i in range(len(corr)):
    for j in range(len(corr)):
        val = corr.iloc[i, j]
        ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                color="white" if abs(val)>.65 else "#111827", fontsize=9)
fig.colorbar(im, ax=ax, shrink=.8, label="Pearson r")
ax.set_title("Correlations among selected variables")
save_plot(fig, "02_correlation.png")
# %% [markdown]
# ## 3. Experimental design and preprocessing
# Three feature sets simulate different points in time:
# A = nine profile variables, no current course grades; B = A + first period grade (G1); C = B + second period grade (G2).
# The exact survey dates are unknown, so A is an availability assumption, not validated prospective data. Absences are shown in EDA but excluded from prediction because cumulative timing is unknown. We also exclude demographic and sensitive attributes (e.g. sex, age, health, family background).
# 
# Final grade G3 is the regression target, never an input. An identical random 80/20 split is used for every experiment. Categorical inputs get one-hot encoding inside a Pipeline, fitted independently on each training fold. Ordered time categories and past failures remain numeric.
# %%
profile = ["studytime", "traveltime", "failures", "schoolsup", "famsup",
           "paid", "activities", "higher", "internet"]
numeric_profile = ["studytime", "traveltime", "failures"]
stages = {
    "A: Profile only": profile,
    "B: + G1": profile + ["G1"],
    "C: + G1 and G2": profile + ["G1", "G2"],
}
train_idx, test_idx = train_test_split(df.index, test_size=.20, random_state=SEED)
y_train, y_test = df.loc[train_idx, "G3"], df.loc[test_idx, "G3"]
cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
print(f"Training records: {len(train_idx)}; testing records: {len(test_idx)}")
print("Feature sets:", {stage: len(features) for stage, features in stages.items()})

def pipeline_for(features, estimator):
    numerical = [c for c in features if c in numeric_profile + ["G1", "G2"]]
    categorical = [c for c in features if c not in numerical]
    prep = ColumnTransformer([
        ("numeric", "passthrough", numerical),
        ("categorical", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), categorical),
    ])
    return Pipeline([("preprocessing", prep), ("model", estimator)])

# Clip prediction to the valid grade range consistently during CV and test.
def clipped_mae(y_true, y_pred):
    return mean_absolute_error(y_true, np.clip(y_pred, 0, 20))

scorer = make_scorer(clipped_mae, greater_is_better=False)
# %% [markdown]
# ## 4. Training and evaluation
# Mean baseline: ignores features and predicts the training-set average grade.
# Linear Regression: simple, interpretable additive model; Random Forest: nonlinear model that can capture interactions.
# Predetermined settings: 300 trees, depth 6, minimum leaf 4; no tuning on held-out data.
# MAE = average absolute grade error (lower is better). RMSE emphasizes larger errors; R² compares squared error to a constant test-set mean (can be negative).
# %%
rows = []
predictions = {}
fitted = {}

# Baseline uses training target only, evaluated on exactly the same split.
base = DummyRegressor(strategy="mean")
base.fit(np.zeros((len(y_train), 1)), y_train)
p = base.predict(np.zeros((len(y_test), 1)))
base_cv = -cross_val_score(base, np.zeros((len(y_train), 1)), y_train,
                          cv=cv, scoring=scorer)
rows.append({"stage": "Baseline", "model": "Mean baseline", "cv_mae": base_cv.mean(),
             "cv_sd": base_cv.std(), "test_mae": mean_absolute_error(y_test,p),
             "test_rmse": np.sqrt(mean_squared_error(y_test,p)), "test_r2": r2_score(y_test,p)})

for stage, features in stages.items():
    X_train, X_test = df.loc[train_idx, features], df.loc[test_idx, features]
    models = {
        "Linear regression": LinearRegression(),
        "Random forest": RandomForestRegressor(n_estimators=300, max_depth=6,
                    min_samples_leaf=4, random_state=SEED, n_jobs=-1),
    }
    for model_name, model in models.items():
        pipe = pipeline_for(features, model)
        scores = -cross_val_score(pipe, X_train, y_train, cv=cv, scoring=scorer)
        pipe.fit(X_train, y_train)
        pred = np.clip(pipe.predict(X_test), 0, 20)
        predictions[(stage, model_name)] = pred
        fitted[(stage, model_name)] = pipe
        rows.append({"stage": stage, "model": model_name, "cv_mae": scores.mean(),
                     "cv_sd": scores.std(), "test_mae": mean_absolute_error(y_test,pred),
                     "test_rmse": np.sqrt(mean_squared_error(y_test,pred)),
                     "test_r2": r2_score(y_test,pred)})

results = pd.DataFrame(rows)
results.to_csv("model_results.csv", index=False)
print(results.round(3).to_string(index=False))
# Select the best model at each stage using training cross-validation only.
chosen = results[results.stage != "Baseline"].loc[
    results[results.stage != "Baseline"].groupby("stage")["cv_mae"].idxmin()
].reset_index(drop=True)
print("\nStage selections (lowest training CV MAE):")
print(chosen.round(3).to_string(index=False))
# %% [markdown]
# ## 5. Result visualizations and interpretation
# Compare the held-out error of all models on the same students. The diagonal is perfect prediction; points far from it indicate large errors, especially among students with zero recorded final grades.
# %%
fig, ax = plt.subplots(figsize=(9, 3.45), layout="constrained")
x = np.arange(len(stages))
for i, (model, col) in enumerate([("Linear regression", BLUE), ("Random forest", TEAL)]):
    vals = results[results.model == model].set_index("stage").loc[list(stages), "test_mae"]
    bars = ax.bar(x + (i-.5)*.34, vals, width=.32, label=model, color=col)
    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
baseline_mae = float(results.iloc[0].test_mae)
ax.axhline(baseline_mae, color=ORANGE, ls="--", lw=1.5, label=f"Mean baseline ({baseline_mae:.2f})")
ax.set(xticks=x, xticklabels=["A: Profile only", "B: First grade", "C: Both grades"],
       ylabel="Test MAE (grade points)", ylim=(0, max(5.3, results.test_mae.max()+1.5)),
       title="Held-out final-grade prediction errors")
ax.legend(loc="upper center", ncol=3, frameon=False, fontsize=9)
ax.grid(axis="y", alpha=.2)
ax.set_axisbelow(True)
save_plot(fig, "03_model_comparison.png")

fig, axes = plt.subplots(1, 3, figsize=(10, 3.45), sharex=True, sharey=True, layout="constrained")
for ax, (_, row) in zip(axes, chosen.iterrows()):
    key = (row["stage"], row["model"])
    p = predictions[key]
    ax.scatter(y_test, p, color=BLUE, alpha=.62, s=22, edgecolor="none")
    ax.plot([0,20], [0,20], color=ORANGE, ls="--", lw=1.2)
    ax.set(title=f"{row['stage']}\n{row['model']} | MAE {row['test_mae']:.2f}",
           xlabel="Actual G3", xlim=(-.5,20.5), ylim=(-.5,20.5))
    ax.set_xticks([0,5,10,15,20])
    ax.set_yticks([0,5,10,15,20])
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=.15)
axes[0].set_ylabel("Predicted G3")
save_plot(fig, "04_actual_vs_predicted.png")

a, b, c = chosen["test_mae"].tolist()
print(f"Grade-free to G1 model: MAE {a:.2f} -> {b:.2f} ({100*(a-b)/a:.1f}% lower).")
print(f"Grade-free to both grades: MAE {a:.2f} -> {c:.2f} ({100*(a-c)/a:.1f}% lower).")
pred_out = pd.DataFrame({"row_id": test_idx, "actual_G3": y_test.values})
for _, row in chosen.iterrows():
    pred_out[row["stage"]] = predictions[(row["stage"], row["model"])]
pred_out.to_csv("heldout_predictions.csv", index=False)
# %% [markdown]
# ## 6. Example forecast
# This is an example held-out record, not a new real student. It demonstrates how the selected stage B pipeline accepts profile data and G1 and predicts a value on the grading scale.
# %%
selected_b = chosen[chosen.stage == "B: + G1"].iloc[0]
example = df.loc[[test_idx[0]], stages["B: + G1"]]
example_model = fitted[("B: + G1", selected_b.model)]
example_pred = np.clip(example_model.predict(example), 0, 20)[0]
print(example.to_string(index=False))
print(f"Predicted final grade: {example_pred:.2f}/20")
print(f"Recorded final grade: {y_test.iloc[0]}/20")
# %% [markdown]
# ## 7. Conclusion, limitations and reflection
# Compare the selected model's prediction errors across the three information stages rather than claiming the grade-free model can accurately identify every struggling student.
#
# - The analysis is retrospective and single-subject, with a small two-school sample. The survey dates are not documented. No external validation was performed.
# - Strong relationships between earlier and final grades are expected; G2 is not available before the second period. Do not use it to claim start-of-year forecasting accuracy.
# - Study-time groups vary in size. Correlations are associations, not proof of cause. Zero recorded grades may reflect non-completion as well as very low attainment; more context is needed.
# - A predictive score should be used only as a tentative support signal, never to deny opportunities or label a student. Review errors and performance across groups before any real deployment.
# - Personal reflection prompt: Which step was hardest when you ran the notebook, and what did you learn about the time at which features become available? Add your own experience to the report.
#
# Source: Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T. Data license: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
