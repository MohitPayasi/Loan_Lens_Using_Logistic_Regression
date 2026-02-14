# Loan Default Prediction

A machine learning project using logistic regression to predict whether a loan applicant is likely to default. The model is deployed as a Flask web application with an interactive prediction interface.

## Overview

This project implements a logistic regression model trained on historical loan data to predict loan defaults. It includes a user-friendly web interface where users can input loan applicant information and receive real-time default predictions with probability scores.

## Features

- **Logistic Regression Model**: Trained classifier for binary prediction (default/no default)
- **Web Interface**: Flask-based application with HTML form for easy predictions
- **Preprocessing**: Data scaling and categorical encoding for consistent predictions
- **Real-time Predictions**: Get default probability with a configurable threshold
- **Data Handling**: Supports both numeric and categorical features

## Project Structure

```
logistic-regression/
├── app.py                                   # Flask web application
├── Project_Logistic_regression.ipynb        # Jupyter notebook with model training
├── Loan_default.csv                         # Dataset for training
├── requirements.txt                         # Python dependencies
├── templates/
│   └── index.html                          # Web form interface
├── log_regression.pkl                       # Trained logistic regression model
├── scaler.pkl                              # Feature scaler (StandardScaler)
├── Education_encoder.pkl                   # Categorical encoder for Education
├── EmploymentType_encoder.pkl              # Categorical encoder for Employment Type
├── MaritalStatus_encoder.pkl               # Categorical encoder for Marital Status
├── HasMortgage_encoder.pkl                 # Categorical encoder for Mortgage status
├── HasDependents_encoder.pkl               # Categorical encoder for Dependents
├── LoanPurpose_encoder.pkl                 # Categorical encoder for Loan Purpose
└── HasCoSigner_encoder.pkl                 # Categorical encoder for Co-signer status
```

## Installation

1. **Clone the repository** (if applicable):
   ```bash
   git clone <repository-url>
   cd logistic-regression
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Ensure model files are present**:
   Make sure all `.pkl` files are in the project directory. These are generated during model training in the Jupyter notebook.

## Usage

### Running the Web Application

1. **Start the Flask server**:
   ```bash
   python app.py
   ```

2. **Access the application**:
   Open your web browser and navigate to:
   ```
   http://localhost:5000
   ```

3. **Make a prediction**:
   - Fill in the loan applicant information in the form
   - Numeric fields: Age, Income, Loan Amount, Credit Score, etc.
   - Categorical fields: Education, Employment Type, Marital Status, etc.
   - Click "Predict" to get the default prediction

### Model Features

The model uses the following input features:

**Numeric Features:**
- Age
- Income
- Loan Amount
- Credit Score
- Months Employed
- Number of Credit Lines
- Interest Rate
- Loan Term
- DTI Ratio (Debt-to-Income)

**Categorical Features:**
- Education (high school, bachelor's, master's, phd)
- Employment Type (part-time, unemployed, self-employed, full-time)
- Marital Status (single, married)
- Has Mortgage (yes, no)
- Has Dependents (yes, no)
- Loan Purpose (home, car, education, business)
- Has Co-Signer (yes, no)

### Model Training

To retrain the model, run the Jupyter notebook:
```bash
jupyter notebook Project_Logistic_regression.ipynb
```

This notebook contains:
- Data exploration and preprocessing
- Feature engineering
- Model training and evaluation
- Model serialization (saving encoders and scaler)

## Requirements

- Python 3.x
- pandas
- numpy
- flask
- joblib
- scikit-learn
- seaborn
- matplotlib (for visualization in notebooks)

All required packages are listed in `requirements.txt`.

## Model Parameters

- **Algorithm**: Logistic Regression
- **Prediction Threshold**: 0.11 (default probability threshold for classifying as default)
- **Preprocessing**: StandardScaler (numeric features), Label Encoders (categorical features)

## Output

The application provides:
- **Prediction**: YES (will default) or NO (will not default)
- **Probability**: Default probability ranging from 0 to 1

## Files Description

| File | Purpose |
|------|---------|
| `app.py` | Flask application with prediction API |
| `Project_Logistic_regression.ipynb` | Model training and evaluation notebook |
| `Loan_default.csv` | Training dataset |
| `requirements.txt` | Python dependencies |
| `index.html` | Web form interface |
| `log_regression.pkl` | Trained logistic regression model |
| `scaler.pkl` | Feature scaling transformer |
| `*_encoder.pkl` | Categorical feature encoders |

## Future Improvements

- Model performance optimization
- Feature importance analysis
- Model versioning and comparison
- API documentation
- Unit and integration tests
- Deployment to cloud platforms

## License

This project is available as-is for educational and development purposes.

## Author

Mohit Payasi
