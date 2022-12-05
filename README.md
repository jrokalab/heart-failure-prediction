# Heart Failure Survival Prediction

*Coursework · Fall 2022*

<p align="center">
  <img src="assets/model_comparison.png" alt="Model comparison" width="78%">
  <br><em>Accuracy, F1, and ROC-AUC across eight classifiers — Random Forest leads.</em>
</p>
<p align="center">
  <img src="assets/correlation_heatmap.png" alt="Feature correlation heatmap" width="58%">
</p>


Machine-learning analysis of the [Heart Failure Clinical Records](https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records) dataset (299 patients, 13 clinical features) to predict the `DEATH_EVENT` outcome. The project covers the full pipeline from exploratory analysis to supervised model comparison and an unsupervised clustering study.

## Notebooks

### `classification.ipynb` — supervised prediction
- Exploratory data analysis: distributions, correlations, and survival breakdowns by sex, diabetes, smoking, and age.
- Feature standardization and stratified train/test split.
- Hyperparameter tuning via `GridSearchCV` for eight classifiers: Logistic Regression, Naive Bayes, KNN, Decision Tree, Random Forest, Bagging, AdaBoost, and Gradient Boosting.
- Cross-validated model comparison plus confusion matrices, precision/recall/F1, and ROC-AUC for each model, ending with a soft-voting ensemble.

**Result:** Random Forest performed best (~88% accuracy, 0.80 F1, 0.84 ROC-AUC). `serum_creatinine`, `ejection_fraction`, and follow-up `time` were the most informative features.

### `clustering.ipynb` — unsupervised exploration
- PCA to study explained variance across the 13 features.
- K-means with elbow and silhouette analysis to choose `k`.
- Hierarchical clustering (dendrogram) and comparison of discovered clusters against the true survival labels.

## Data

`heart_failure_clinical_records_dataset.csv` is included. Original source: Chicco, D. & Jurman, G. (2020), *Machine learning can predict survival of patients with heart failure from serum creatinine and ejection fraction alone*, BMC Medical Informatics and Decision Making. Distributed via the UCI Machine Learning Repository.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook
```

Open either notebook and run all cells. Notebook outputs were cleared for a clean diff; they regenerate on run.
