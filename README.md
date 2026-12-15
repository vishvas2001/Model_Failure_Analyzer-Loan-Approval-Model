# Model Failure Analyzer

A machine learning evaluation system that compares tree-based
classification models for loan approval prediction, with an
emphasis on failure analysis and classification error trade-offs.

Rather than optimizing accuracy alone, this project investigates
incorrect approvals, incorrect rejections, and failure patterns
shared across multiple machine learning models.

## Performance Highlights

- 99.26% recall for rejected applications using Random Forest.
- 98.13% classification accuracy using Gradient Boosting.
- 83.33% fewer incorrect approvals using Random Forest
  compared with Gradient Boosting.
- Identified 3 common misclassified applications across all models.
- Evaluated models on a held-out test set of 1,068 samples.

## Problem Statement

Classification accuracy does not always provide a complete
picture of model performance.

In loan approval prediction, two types of classification
errors are particularly important:

- Incorrect Approval: Predicting approval for an application
  labeled as rejected.
- Incorrect Rejection: Predicting rejection for an application
  labeled as approved.

Different machine learning models may produce similar accuracy
scores while exhibiting significantly different failure patterns.

This project investigates those differences through controlled
model comparison and failure-focused evaluation.

## Features

- Data cleaning and categorical feature encoding.
- Shared preprocessing pipeline.
- Stratified train-test splitting.
- Training of three tree-based classification models.
- Model serialization using Joblib.
- Confusion matrix analysis.
- Precision and recall evaluation.
- ROC-AUC calculation.
- Incorrect approval identification.
- Cross-model failure analysis.
- CSV export of misclassified samples.
- Interactive Streamlit application.
- Reproducible dependency management using uv.

## System Architecture

```text
                    CSV Dataset
                         |
                         v
                  Data Preprocessing
                         |
              +----------+----------+
              |                     |
       Feature Encoding       Data Validation
              |                     |
              +----------+----------+
                         |
                Stratified Train-Test
                       Split
                         |
          +--------------+--------------+
          |              |              |
     Decision Tree  Random Forest  Gradient Boosting
          |              |              |
          +--------------+--------------+
                         |
                  Model Evaluation
                         |
          +--------------+--------------+
          |              |              |
      Performance    Confusion       Failure
        Metrics       Matrices       Analysis
          |              |              |
          +--------------+--------------+
                         |
              Cross-Model Comparison
                         |
                  Evaluation Reports
```

The Streamlit application loads the trained models and
provides an interactive interface for exploring predictions.

## Technical Stack

| Technology | Purpose |
|------------|---------|
| Python | Core application logic |
| Pandas | Data cleaning and preprocessing |
| NumPy | Numerical operations |
| Scikit-learn | Model training and evaluation |
| Joblib | Model serialization |
| Streamlit | Interactive web application |
| Matplotlib | Data visualization |
| Seaborn | Exploratory data visualization |
| uv | Dependency management |
| Ruff | Code quality and formatting |

## Dataset

The project uses a loan approval classification dataset
containing applicant and financial attributes.

### Input Features

| Feature | Description |
|---------|-------------|
| no_of_dependents | Number of dependents |
| education | Educational qualification |
| self_employed | Employment category |
| income_annum | Annual income |
| loan_amount | Requested loan amount |
| loan_term | Loan duration |
| cibil_score | Credit score |
| residential_assets_value | Residential asset value |
| commercial_assets_value | Commercial asset value |
| luxury_assets_value | Luxury asset value |
| bank_asset_value | Bank asset value |

### Target Variable

The loan_status column represents the classification target.

| Label | Encoded Value |
|-------|---------------|
| Approved | 1 |
| Rejected | 0 |

The loan_id column is excluded from model training because
it represents an identifier rather than a predictive feature.

## Data Preprocessing

The preprocessing pipeline performs:

1. Dataset loading.
2. Column name normalization.
3. Removal of non-predictive identifiers.
4. Whitespace normalization in categorical values.
5. Categorical feature encoding.
6. Target variable encoding.
7. Missing-value validation.
8. Feature and target separation.

Training and evaluation share the same preprocessing
implementation to prevent inconsistent data transformations.

Unexpected missing values are detected before model training,
rather than silently discarding affected records.

## Model Training

Three tree-based classification algorithms are implemented.

### Decision Tree

A baseline classifier that recursively partitions input
features using decision rules.

Configuration:

- Maximum depth: 5
- Minimum samples per leaf: 50
- Class weighting: Balanced
- Random state: 42

### Random Forest

An ensemble of decision trees that combines individual
predictions to improve generalization and reduce variance.

Configuration:

- Number of estimators: 50
- Maximum depth: 6
- Minimum samples per leaf: 50
- Class weighting: Balanced
- Random state: 42

### Gradient Boosting

A sequential ensemble algorithm in which successive
estimators attempt to correct previous prediction errors.

Configuration:

- Number of estimators: 50
- Learning rate: 0.1
- Maximum depth: 3
- Random state: 42

## Evaluation Methodology

All models are evaluated using the same dataset,
preprocessing implementation, and train-test split.

| Parameter | Configuration |
|-----------|---------------|
| Training split | 75% |
| Testing split | 25% |
| Stratified sampling | Enabled |
| Random state | 42 |
| Test samples | 1,068 |
| Actual rejected samples | 404 |
| Actual approved samples | 664 |

Stratified sampling preserves the approximate class
distribution in the training and testing datasets.

## Evaluation Metrics

### Accuracy

Measures the proportion of correctly classified samples.

### Recall (Rejected)

Measures the proportion of actual rejected applications
correctly identified by the model.

Higher rejected-class recall indicates fewer incorrect
approvals relative to the number of rejected samples.

### Precision (Rejected)

Measures the proportion of predicted rejections that
actually belong to the rejected class.

### Confusion Matrix

Provides a detailed breakdown of correct and incorrect
classification outcomes.

The evaluation uses the following label ordering:

```text
                         Predicted
                     Rejected   Approved

Actual Rejected         TN         FP

Actual Approved         FN         TP
```

### Incorrect Approval

An application labeled as rejected but predicted as approved.

This corresponds to a false positive when approval is
treated as the positive class.

## Model Evaluation Results

Results obtained after retraining all models in the
uv-managed environment on December 15, 2026.

| Metric | Decision Tree | Random Forest | Gradient Boosting |
|--------|--------------:|--------------:|------------------:|
| Accuracy | 97.47% | 96.35% | 98.13% |
| Recall (Rejected) | 98.27% | 99.26% | 95.54% |
| Precision (Rejected) | 95.20% | 91.76% | 99.48% |
| Incorrect approvals | 7 | 3 | 18 |
| Incorrect rejections | 20 | 36 | 2 |
| Correct predictions | 1,041 | 1,029 | 1,048 |
| Total predictions | 1,068 | 1,068 | 1,068 |

## Confusion Matrices

### Decision Tree

```text
[[397   7]
 [ 20 644]]
```

- Correct rejections: 397
- Incorrect approvals: 7
- Incorrect rejections: 20
- Correct approvals: 644

### Random Forest

```text
[[401   3]
 [ 36 628]]
```

- Correct rejections: 401
- Incorrect approvals: 3
- Incorrect rejections: 36
- Correct approvals: 628

### Gradient Boosting

```text
[[386  18]
 [  2 662]]
```

- Correct rejections: 386
- Incorrect approvals: 18
- Incorrect rejections: 2
- Correct approvals: 662

## Comparative Failure Analysis

### Incorrect Approvals

```text
Random Forest       |███                |  3

Decision Tree       |███████            |  7

Gradient Boosting   |██████████████████ | 18
```

### Incorrect Rejections

```text
Gradient Boosting   |██                                   |  2

Decision Tree       |████████████████████                 | 20

Random Forest       |████████████████████████████████████ | 36
```

### Key Findings

Gradient Boosting achieves the highest overall accuracy
and produces the fewest incorrect rejections.

However, Random Forest achieves the highest rejected-class
recall and produces the fewest incorrect approvals.

Compared with Gradient Boosting, Random Forest reduces
incorrect approvals from 18 to 3, representing an
83.33% reduction on this test set.

This improvement comes at the cost of increased
incorrect rejections.

The results demonstrate why selecting a model based only
on overall accuracy may not satisfy application-specific
classification objectives.

## Cross-Model Failure Analysis

Individual model evaluation does not reveal whether
different models fail on the same samples.

The project extracts incorrectly approved applications
from each model and compares their dataset indices.

```text
Decision Tree Failures
          |
          |
Random Forest Failures ---- Set Intersection
          |                        |
          |                        v
Gradient Boosting Failures   Common Failures
```

The implementation uses Python set intersection to
identify samples misclassified by all three models.

### Observed Results

| Metric | Count |
|--------|------:|
| Decision Tree incorrect approvals | 7 |
| Random Forest incorrect approvals | 3 |
| Gradient Boosting incorrect approvals | 18 |
| Common incorrect approvals | 3 |

These shared failures provide candidates for further
investigation into dataset characteristics, feature
limitations, and model decision boundaries.

## Interactive Application

The Streamlit application allows users to:

- Enter applicant information.
- Select a trained classification model.
- Generate approval or rejection predictions.
- Inspect predicted approval probabilities.
- Explore predefined applicant examples.
- View rule-based applicant observations.
- Identify predictions close to the decision threshold.

The interface is intended for educational exploration
of classification behavior.

Rule-based observations are not model attribution
explanations, and predicted approval probabilities
should not be interpreted as calibrated default-risk
estimates.

## Project Structure

```text
Model_Failure_Analyzer/
├── ml/
│   ├── data/
│   │   └── loan_approval_data.csv
│   ├── models/
│   │   ├── decision_tree.pkl
│   │   ├── random_forest.pkl
│   │   └── gradient_boosting.pkl
│   ├── outputs/
│   │   ├── decision_tree_dangerous_approvals.csv
│   │   ├── random_forest_dangerous_approvals.csv
│   │   ├── gradient_boosting_dangerous_approvals.csv
│   │   └── common_dangerous_approvals.csv
│   ├── train.py
│   └── evaluate.py
├── notebooks/
│   └── eda.ipynb
├── streamlit_app/
│   └── app.py
├── .gitignore
├── .python-version
├── pyproject.toml
├── uv.lock
└── README.md
```

Model artifacts and evaluation reports are generated
during training and evaluation.

## Module Responsibilities

| Module | Responsibility |
|--------|----------------|
| ml/train.py | Shared preprocessing, model training and serialization |
| ml/evaluate.py | Model evaluation and cross-model failure analysis |
| streamlit_app/app.py | Interactive prediction interface |
| notebooks/eda.ipynb | Exploratory data analysis |
| pyproject.toml | Project configuration and dependencies |
| uv.lock | Locked dependency versions |

## Getting Started

### Prerequisites

- Python 3.12 or newer.
- Git.
- uv package manager.

### Installation

Clone the repository:

```bash
git clone https://github.com/vishvas2001/Model_Failure_Analyzer-Loan-Approval-Model.git
```

Navigate to the project directory:

```bash
cd Model_Failure_Analyzer-Loan-Approval-Model
```

Install project dependencies:

```bash
uv sync
```

## Training the Models

Run the training pipeline:

```bash
uv run python ml/train.py
```

The script preprocesses the dataset, trains all three
classifiers, and saves the resulting model artifacts
inside the ml/models directory.

## Evaluating the Models

Run the evaluation pipeline:

```bash
uv run python ml/evaluate.py
```

The script generates:

- Rejected-class recall.
- Rejected-class precision.
- Confusion matrices.
- Incorrect approval counts.
- Individual model failure reports.
- Cross-model failure reports.

Generated reports are stored in:

```text
ml/outputs/
```

## Launching the Application

Start the Streamlit application:

```bash
uv run streamlit run streamlit_app/app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

## Dependency Management

The project uses uv for environment and dependency
management.

Project dependencies are declared in pyproject.toml,
while uv.lock records resolved dependency versions.

To reproduce the locked environment:

```bash
uv sync --locked
```

Models should be retrained when relevant scikit-learn
versions change because serialized model artifacts
may not be compatible across library versions.

## Code Quality

Run Ruff linting:

```bash
uv run ruff check .
```

Check code formatting:

```bash
uv run ruff format --check .
```

## Engineering Decisions

| Decision | Reason |
|----------|--------|
| Shared preprocessing | Consistent training and evaluation transformations |
| Stratified sampling | Preserve class distribution |
| Fixed random state | Improve experiment reproducibility |
| Multiple classifiers | Compare different classification behaviors |
| Failure-focused evaluation | Investigate errors beyond overall accuracy |
| Set intersection | Identify shared classification failures |
| Joblib serialization | Persist trained model artifacts |
| Streamlit | Provide an accessible interactive interface |
| uv | Reproduce dependency environments |

## Known Limitations

- Evaluation is based on a single held-out test split.
- Results have not been validated through repeated
  cross-validation or external datasets.
- Predicted approval probabilities are not calibrated
  default-risk estimates.
- Incorrect approvals are measured against dataset labels,
  not actual repayment or loan default outcomes.
- Rule-based applicant observations are not explanations
  of individual model decisions.
- Fairness and demographic bias have not been evaluated.
- The models have not been validated for real-world
  financial decision-making.
- Comprehensive automated testing is not yet implemented.

## Future Improvements

- Cross-validation and confidence intervals.
- Hyperparameter optimization.
- Classification threshold optimization.
- Probability calibration.
- Feature importance analysis.
- SHAP-based model explanations.
- Fairness and bias evaluation.
- Automated preprocessing tests.
- Model performance regression tests.
- Experiment tracking.
- External dataset validation.

## Learning Outcomes

This project demonstrates practical experience with:

- End-to-end machine learning workflows.
- Data preprocessing and validation.
- Supervised classification.
- Tree-based ensemble algorithms.
- Classification evaluation metrics.
- Confusion matrix interpretation.
- Model failure analysis.
- Precision-recall trade-offs.
- Python set operations.
- Model serialization.
- Dependency migration.
- Reproducible Python environments.
- Interactive ML application development.

## Disclaimer

This project is intended exclusively for educational
and machine learning experimentation purposes.

It is not a validated credit scoring, lending,
financial risk assessment, or automated loan
decision-making system.

## Author

**Vishvas Parmar**

Computer Engineering Graduate

Software Engineering | Python Backend Development | AI & ML

GitHub: https://github.com/vishvas2001