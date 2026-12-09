# Credit Risk Analysis Using Machine Learning

## Project Overview

This project uses Machine Learning to classify applicants into two credit-risk categories:

- **Good Risk**
- **Bad Risk**

The goal is to analyze applicant information and estimate the probability of an applicant belonging to the bad-risk category using a Logistic Regression model.

## Dataset

- **Dataset:** South German Credit Dataset
- **Total Records:** 1,000
- **Input Features:** 20
- **Target Column:** `kredit`
- **Training Data:** 80%
- **Testing Data:** 20%

The original target values were mapped as:

- `0` – Bad Risk
- `1` – Good Risk

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- VS Code

## Project Workflow

1. Load and explore the South German Credit Dataset.
2. Separate input features and target variable.
3. Split the dataset into training and testing sets.
4. Preprocess numerical and categorical features.
5. Train a baseline Logistic Regression model.
6. Train a class-balanced Logistic Regression model.
7. Experiment with different classification thresholds using validation data.
8. Build and evaluate the final Machine Learning pipeline.
9. Save the trained pipeline using Joblib.
10. Predict the credit-risk category of a new applicant.

## Model Performance

The final Logistic Regression pipeline was evaluated on the test dataset.

| Metric | Result |
|---|---:|
| Accuracy | 59% |
| Bad Risk Precision | 41% |
| Bad Risk Recall | 85% |
| Bad Risk F1-Score | 55% |

### Confusion Matrix

```text
[[67 73]
 [ 9 51]]
```

**Confusion Matrix Interpretation:**

- **67:** Good-risk applicants correctly identified.
- **73:** Good-risk applicants incorrectly classified as bad risk.
- **9:** Bad-risk applicants incorrectly classified as good risk.
- **51:** Bad-risk applicants correctly identified.

The model achieved 85% recall for the Bad Risk category, meaning it identified most actual bad-risk applicants in the test dataset.

However, the model also produced false positives, classifying some good-risk applicants as bad risk.

The results show that the model needs further improvement before any real-world use.

## Prediction Example

The project includes a prediction function that accepts a new applicant's details and classifies the applicant as:

- Good Risk
- Bad Risk

The trained pipeline calculates the probability of Bad Risk.

A classification threshold of **0.30** is used to make the final prediction.

The saved model contains both the trained pipeline and the selected threshold.

## Model Saving

The trained Machine Learning pipeline and threshold are saved using Joblib in:

`credit_risk_model.pkl`

## Project Structure

```text
Credit_Risk_Analysis/
│
├── main.py
├── SouthGermanCredit.asc
├── credit_risk_model.pkl
├── codetable.txt
└── README.md
```

## Installation and Execution

### 1. Clone the Repository

git clone https://github.com/Charrumathy/credit-risk-analysis-ml.git

### 2. Navigate to the Project Folder

```bash
cd Credit_Risk_Analysis
```

### 3. Install Required Libraries

```bash
pip install pandas numpy scikit-learn joblib
```

### 4. Run the Project

```bash
python main.py
```

## Limitations

- The dataset contains historical credit information from 1973–1975.
- The dataset may not represent current lending patterns.
- The model produces false-positive predictions.
- The classification threshold affects the balance between precision and recall.
- The model is an educational prototype and is not suitable for real-world loan approval decisions without further validation and improvement.

## Conclusion

This project demonstrates how Machine Learning can be used for credit-risk classification.

Through data preprocessing, Logistic Regression, class balancing, threshold experimentation, and model evaluation, the project explores how applicant information can be used to identify potential credit risk.

The project also demonstrates saving and reusing a trained Machine Learning pipeline for new applicant predictions.