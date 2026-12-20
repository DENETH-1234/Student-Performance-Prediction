# Student Performance Prediction

**COM4303 Data Science | Assignment 3 | Mini Data Science Project**

## Research question

How much does access to first- and second-period Mathematics marks improve final-grade prediction compared with a grade-free student profile?

This is a retrospective educational analytics experiment, not a system for automatically deciding students' opportunities or outcomes.

## Dataset

Paulo Cortez (2008), *Student Performance* [Dataset], UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T. CC BY 4.0: https://creativecommons.org/licenses/by/4.0/.

The original semicolon-delimited Mathematics CSV, `student-mat.csv`, was extracted from UCI's official archive:
https://archive.ics.uci.edu/static/public/320/student+performance.zip. It has 395 rows and 33 columns. It is included unchanged.

## Project files

- `Student_Performance_Prediction.ipynb`: complete notebook (executed, with output and figures).
- `student_performance.py`: reproducible Python script with the same code.
- `student-mat.csv`: original Mathematics data.
- `requirements.txt`: dependencies.
- `model_results.csv`: cross-validation and held-out metrics.
- `heldout_predictions.csv`: actual and predicted values for the test split and selected models.
- `figures/`: four analysis and evaluation charts.

## Run in Google Colab (easiest)

1. Open https://colab.research.google.com/.
2. Select File → Upload notebook and select `Student_Performance_Prediction.ipynb`.
3. Optional: upload `student-mat.csv` using the Files pane; otherwise the notebook downloads the official public archive.
4. Choose Runtime → Run all. Computation may take a minute.
5. Save a copy to Drive. Use Share and choose an access setting that allows your lecturer to view it. Copy the notebook link and insert it into the report.

## Run locally with Python 3

```bash
python -m pip install -r requirements.txt
python student_performance.py
```

From Jupyter, open the notebook and run all cells. The script and notebook expect the working directory to be the project folder. Use a fresh environment if dependency versions conflict.

## Experiment

- Same reproducible 80/20 split (random seed 42) across all models.
- Mean baseline, Linear Regression and Random Forest Regression.
- Stage A: grade-free profile; Stage B: A plus G1; Stage C: B plus G2.
- Five-fold training cross-validation; stage-model selection uses only CV MAE.
- Held-out MAE, RMSE and R².
- One-hot encoding in the training pipeline; grade predictions clipped to 0–20.
- Absences appear in descriptive analysis only because their measurement dates are unknown.

## Submission checklist

- Read and rerun the notebook; understand every figure and metric.
- Add your name and registration number to the editable report.
- Replace the notebook-link placeholder with the actual shared notebook or your GitHub repository URL.
- Personalize the reflection with your actual experience, and follow your university's rules on AI assistance.
- Export the edited report to PDF and confirm the final report is at most five pages.

## Limits

The data concern two Portuguese secondary schools and one subject; the exact feature collection dates are not known. This is not a prospectively validated prediction system. Associations are not causal. Results should not be used to assign grades or make automated high-stakes decisions about individual students.
