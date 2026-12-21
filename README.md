# Credit Card Fraud Detection | ML-03

Exploratory data analysis (EDA) and machine-learning classification of anonymized credit-card transactions, with a focus on detecting fraud while limiting false alarms.

> **Project status:** Educational / internship project. The current Colab-exported script includes several unfinished cells noted below; results should be rerun and verified before final submission.

## Project objectives

- Explore missing values, duplicate records, feature distributions, outliers, and fraud class imbalance.
- Compare four classifiers: Logistic Regression, XGBoost, Random Forest, and K-Nearest Neighbors (KNN).
- Evaluate classification performance using precision, recall, F1-score, confusion matrices, and precision-recall curves.
- Rank transactions by an XGBoost-based fraud risk score.

## Dataset

**Source:** [Kaggle: Credit Card Fraud Detection (MLG-ULB)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

The original dataset contains **284,807 transactions**, including **492 frauds (approximately 0.172%)**. It includes anonymized PCA-derived features `V1` through `V28`, along with `Time`, `Amount`, and the target `Class` (`0` = legitimate, `1` = fraud). Counts may change after removal of duplicate rows.

Credit: Machine Learning Group, Université Libre de Bruxelles (ULB), and dataset collaborators; see the dataset card for its licensing and recommended citations.

## Tools and libraries

- Python and Google Colab
- pandas, NumPy
- Matplotlib, seaborn
- scikit-learn
- XGBoost
- Joblib (model serialization)

## Workflow

1. Download and load `creditcard.csv`.
2. Inspect dataset shape, column statistics, null values, and duplicate transactions.
3. Remove duplicates and visualize class imbalance using a count plot.
4. Explore feature histograms and boxplots.
5. Split the dataset into train and test sets (80/20, with `stratify=y` and `random_state=42`).
6. Fit `StandardScaler` to training features only; transform both partitions.
7. Train and compare Logistic Regression, XGBoost, Random Forest, and KNN.
8. Compute classification metrics and precision-recall curves; rank test cases by predicted fraud score.

## Getting started

**Recommended:** Open the original `.ipynb` notebook in Google Colab, if available. The provided file, `credit_card_fraud (1).py`, was exported from Colab and contains notebook-only shell commands (`!pip`, `!unzip`) that are **not valid in a standard Python script** until adapted.

For a local environment:

```bash
python -m venv .venv
```

Activate it in **Windows PowerShell**:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install numpy pandas matplotlib seaborn scikit-learn xgboost joblib kaggle
```

Download the source dataset from Kaggle and place `creditcard.csv` in the working directory. In Colab, configure Kaggle access before using its dataset-download command. Never commit a Kaggle API token to GitHub.

**Before running locally:** Move external installation/download commands out of the `.py` script and fix the issues below. The file should not currently be presented as a one-command, end-to-end runnable application.

## Evaluation

The code includes:

- Accuracy, precision, recall, and F1-score for each model
- Confusion matrix calculations
- Precision-recall plots for four classifiers
- ROC-AUC calculation for XGBoost
- An attempted average-precision calculation

**Important:** The original script contains manually entered metric lists for comparison graphs. Those values are not verified by this README and must be regenerated directly from model predictions before reporting them as final results. For severely imbalanced classification, accuracy alone is not a sufficient selection criterion.

## Risk scoring

The XGBoost model produces test-set scores using:

```python
risk_scores = xgb.predict_proba(x_scaled_test)[:, 1]
```

Transactions are ranked by score for review. The code also sketches low/medium/high categories using thresholds of `0.3` and `0.7`, but this block references an undefined `score` variable and the thresholds have not been validated. The model score should not be treated as a calibrated business risk probability without further evaluation.

## Known issues and limitations

- `prob` is used in an average-precision calculation before it is defined.
- `cm` is referenced in confusion-matrix heatmaps without being assigned.
- `score` is undefined in the risk-category logic.
- The script saves an XGBoost model with Joblib but not the fitted scaler required to reproduce preprocessing.
- The final narrative calls KNN a clustering approach; in this project it is a **supervised classifier**.
- The dataset is highly imbalanced and its PCA features are not directly interpretable.
- No validated operating threshold, calibration study, or external deployment evaluation is documented.
- Any reported charts and metrics must be produced by actual runs; do not fabricate screenshots.

## Suggested repository structure

```text
credit-card-fraud-detection/
├── README.md
├── credit_card_fraud (1).py
├── credit_card_fraud.ipynb    # Add if available
├── requirements.txt         # Add pinned versions after verification
├── report/                  # Final PDF report and authentic figures
└── .gitignore
```

Do not commit API keys, private data, or model outputs containing sensitive information. Avoid uploading the dataset itself unless the licensing and repository requirements permit it.

## Future improvements

- Resolve undefined variables and make every notebook cell reproducible.
- Generate the metrics comparison table programmatically rather than hard-code values.
- Calculate and report average precision for every classifier.
- Select a decision threshold based on a validation set and the false-positive/false-negative tradeoff.
- Save the preprocessing scaler and selected model together in a reusable pipeline.
- Add test cases, figures, and a clear results section to the final PDF report.

## References

1. [Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
2. [scikit-learn model evaluation guide](https://scikit-learn.org/stable/modules/model_evaluation.html)
3. [XGBoost documentation](https://xgboost.readthedocs.io/)
4. [pandas documentation](https://pandas.pydata.org/docs/)

## Disclaimer

This is a learning project and not a production-ready fraud detection or financial decision-making system.
