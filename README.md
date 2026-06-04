# Credit Card Fraud Detection

A machine learning project for detecting fraudulent credit card transactions using classification algorithms and imbalanced data handling techniques.

## Project Overview

This project implements a fraud detection system using the [Credit Card Fraud Detection Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) from Kaggle. The dataset contains transactions made by credit cards in September 2013 by European cardholders, with 492 frauds out of 284,807 transactions (0.172% fraud rate).

## Run in Google Colab

[Open In Colab](https://colab.research.google.com/github/rakshandaphatak/Credit-Card-Fraud-Detection/blob/main/fraud_detection.ipynb#scrollTo=YabsdeJE0ob9)

## Objectives

- Handle highly imbalanced dataset (99.83% legitimate vs 0.17% fraud)
- Build and compare multiple machine learning models
- Optimize model performance for fraud detection
- Minimize false negatives while controlling false positives

## Dataset Information

- **Total Transactions:** 284,807
- **Fraudulent Transactions:** 492 (0.172%)
- **Legitimate Transactions:** 284,315 (99.828%)
- **Features:** 30 (Time, Amount, and V1-V28 PCA components)
- **Target Variable:** Class (0 = Legitimate, 1 = Fraud)

### Features
- **Time:** Seconds elapsed between this transaction and the first transaction
- **V1-V28:** Principal Component Analysis (PCA) transformed features (anonymized for confidentiality)
- **Amount:** Transaction amount
- **Class:** Target variable (0 = legitimate, 1 = fraud)

## Technologies Used

- **Python 3.x**
- **NumPy:** Numerical computing
- **Pandas:** Data manipulation and analysis
- **Matplotlib & Seaborn:** Data visualization
- **Scikit-learn:** Machine learning algorithms and metrics

## Installation

1. Clone this repository:
```bash
git clone https://github.com/youfoundmaya/credit-card-fraud-detection.git
cd credit-card-fraud-detection
```

2. Install required packages:
```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

3. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place `creditcard.csv` in the project directory.


## Project Structure

```
credit-card-fraud-detection/
│
├── fraud_detection.ipynb       # Jupyter notebook
├── creditcard.csv             # Dataset (download separately)
├── fraud_detection_model.pkl  # Trained model (generated)
├── README.md                  # Project documentation

```

## Methodology

### 1. Data Exploration
- Analyzed class distribution and identified severe imbalance
- Visualized transaction amount patterns for fraud vs legitimate transactions
- Checked for missing values and data quality

### 2. Data Preprocessing
- Scaled `Time` and `Amount` features using StandardScaler
- Split data into training (80%) and testing (20%) sets
- Applied stratified sampling to maintain class distribution

### 3. Handling Class Imbalance
- **Undersampling:** Randomly selected legitimate transactions equal to fraud count
- Created balanced dataset (492 fraud + 492 legitimate = 984 total)
- Trained models on balanced data, tested on original distribution

### 4. Model Training
Two models were implemented:

#### Logistic Regression
- Simple linear model for baseline performance
- Fast training and inference
- Interpretable coefficients

#### Random Forest Classifier
- Ensemble of 100 decision trees
- Captures non-linear patterns
- Provides feature importance rankings

### 5. Model Evaluation
Metrics used:
- **Precision:** Accuracy of fraud predictions
- **Recall:** Percentage of actual frauds detected
- **F1-Score:** Harmonic mean of precision and recall
- **ROC-AUC:** Area Under the Receiver Operating Characteristic curve
- **Confusion Matrix:** Detailed breakdown of predictions

### 6. Threshold Optimization
- Analyzed precision-recall trade-off
- Optimized classification threshold for best F1-score
- Balanced false positives vs false negatives based on business costs

### Key Findings
- Random Forest outperformed Logistic Regression in detecting fraudulent transactions
- Undersampling effectively addressed class imbalance
- Feature importance analysis revealed critical PCA components for fraud detection
- Threshold optimization reduced false negatives

## Key Learnings

### Technical Skills
- Handling highly imbalanced datasets
- Feature scaling and normalization
- Model training and evaluation
- Hyperparameter tuning
- Threshold optimization

### Data Science Concepts
- Imbalanced classification challenges
- Precision-recall trade-offs
- Ensemble learning methods
- Feature importance analysis
- Business cost considerations in ML

### Real-World Applications
- Understanding fraud detection requirements
- Balancing false alarms vs missed frauds
- Model deployment considerations

## Acknowledgments

- Dataset provided by [Machine Learning Group - ULB](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- Original research: Andrea Dal Pozzolo, et al. "Calibrating Probability with Undersampling for Unbalanced Classification." IEEE Symposium Series on Computational Intelligence, 2015.
